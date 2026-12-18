"""``SessionManager``: owns at most one ``Session`` and bridges it to the API.

- Builds the source (microphone from the active profile, or a WAV file under the project root
  played at real-time speed), the chain (``build_chain``) and the speaker output, then starts the
  ``Session``.
- **Thread -> asyncio bridge.** The session calls ``on_event`` on its worker thread. That only
  schedules ``_publish`` on the API's event loop with ``loop.call_soon_threadsafe``; conversion to
  a WebSocket message and fan-out to clients happen on the loop, so the audio thread never waits
  for a network send.
- Remembers the target, the monitor settings, bypass and the chosen extraction method between
  sessions, and stops the session on app shutdown.
- **Warming (step 08).** ``start`` opens the microphone (a device problem is an HTTP error at
  once) and returns while the session is ``"warming"``: its worker waits for the models the
  server preloads (``residency``), builds the chain, warms it and only then lets audio flow.

- **Assistant sessions (step 09).** Mode ``assistant`` builds an ``AssistantSession`` next to the
  audio ``Session`` (its recorder ends the chain) and no speaker output: nothing is played while
  the user talks. The Sound Focus settings (target, monitor, bypass) are kept but not applied to
  it. ``residency`` holds one mode's models in memory at a time. Step 10: the session also gets
  the language model's client; without Ollama it starts without answers. Step 12: and the voice
  (``tts/speech.py``) with an output stream of its own; the choices about speech and transcripts
  are kept between sessions like the others.

Routes call these methods from FastAPI's thread pool, so a lock serialises start/stop.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import threading
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session as DbSession

from soundspy.api.db.models import Recording
from soundspy.api.schemas import SessionStartRequest, SourceRequest, event_message
from soundspy.api.services.index import sync_all
from soundspy.api.services.recordings import stored_path
from soundspy.api.ws import ConnectionManager
from soundspy.assistant.session import AssistantError, AssistantSession
from soundspy.config import AppConfig
from soundspy.core.events import EngineStatus, Event
from soundspy.core.labels import LabelSet
from soundspy.core.problems import device_reason
from soundspy.core.target import TargetSpec
from soundspy.engine.factory import ModeUnavailableError, build_chain, check_mode
from soundspy.engine.modes import Mode
from soundspy.engine.preload import ModelResidency
from soundspy.engine.session import Session, SessionError
from soundspy.io.base import AudioSink, AudioSource
from soundspy.io.devices import (
    AudioBackendUnavailable,
    DeviceResolutionError,
    refresh_devices,
    resolve_input,
    resolve_output,
)
from soundspy.io.file_source import FileSource
from soundspy.io.mic_source import MicSource
from soundspy.io.speaker_sink import SpeakerSink
from soundspy.tts.speech import Speaker, speech_output, voice_missing

logger = logging.getLogger("soundspy.api")


class ConflictError(RuntimeError):
    """The request conflicts with the current state (HTTP 409)."""


class BadRequestError(ValueError):
    """The request itself is invalid (HTTP 400)."""


class AudioOpenError(RuntimeError):
    """The audio device could not be opened even after re-scanning the devices (HTTP 503)."""


class SessionManager:
    def __init__(
        self,
        config: AppConfig,
        ws_manager: ConnectionManager,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self.config = config
        self.ws_manager = ws_manager
        self.loop = loop
        self.session: Session | None = None
        self.target: TargetSpec | None = None
        self.monitor = (False, config.output.default_gain_db, False)
        self.bypass = False
        self.method: str | None = None  # None = extraction.method from the configuration
        self.gate: bool | None = None  # None = the chosen method's own default (step 07c)
        self.residency = ModelResidency(config)  # one mode's models in memory (step 09)
        self.assistant: AssistantSession | None = None  # beside an assistant session
        self.enhancement: bool | None = None  # None = assistant.enhancement
        self.speech: dict[str, Any] = {} if config.tts is None else {
            "enabled": config.tts.speak, "voice": config.tts.voice, "speed": config.tts.speed}
        self.transcript = False  # transcript mode of the next assistant session
        self._lock = threading.RLock()

    @property
    def labels(self) -> LabelSet:
        return self.config.labels

    @property
    def running(self) -> bool:
        """A session is warming up or running (step 08: both block a second start, a method
        change and a device rescan)."""
        session = self.session
        return session is not None and session.active

    @property
    def focusing(self) -> bool:
        """A Sound Focus session is active: its settings (target, volume, bypass) apply."""
        return self.running and self.assistant is None

    @property
    def selected_method(self) -> str:
        """The extraction method sessions are started with."""
        return self.method or self.config.extraction.method

    @property
    def selected_gate(self) -> bool:
        """Whether sessions start with the method's gate on: the hybrid gate (hybrid) or the
        output gate (neural_tse); ``None`` chosen = that method's own default."""
        from soundspy.extraction.offline import default_gate

        return default_gate(self.config, self.selected_method) if self.gate is None else self.gate

    def _chosen(self, status: EngineStatus, **changes) -> EngineStatus:
        assistant = self.assistant
        if assistant is not None and self.running:
            changes["assistant"] = assistant.status()
        return dataclasses.replace(status, extraction_method=self.selected_method,
                                   extraction_gate=self.selected_gate, **changes)

    def status(self) -> EngineStatus:
        """The running session's status, or, when idle, the stored Listen/volume settings that
        the next session will start with (so the page shows what the user chose)."""
        session = self.session
        if session is not None and session.active:
            return self._chosen(session.status)
        enabled, gain_db, muted = self.monitor
        if session is not None:  # a stopped/failed session: keep its figures, show the settings
            return self._chosen(session.status, monitoring=enabled, gain_db=gain_db,
                                muted=muted, bypass=self.bypass)
        return self._chosen(EngineStatus(
            t=0.0,
            state="idle",
            message="no active session",
            monitoring=enabled,
            gain_db=gain_db,
            muted=muted,
            bypass=self.bypass,
        ))

    # --- building ------------------------------------------------------------------------------

    def _build_source(self, request: SourceRequest) -> AudioSource:
        if request.type == "mic":
            try:
                resolved = resolve_input(self.config.device_profile)
            except DeviceResolutionError as exc:
                raise BadRequestError(
                    f"the microphone of profile '{self.config.device_profile.name}' was not "
                    f"found ({exc}). Plug it in, press Rescan devices, then Start again.") from exc
            return MicSource(resolved, self.config.capture)
        if not request.path:
            raise BadRequestError("a file source needs 'path' (relative to the project root)")
        root = self.config.project_root.resolve()
        path = (root / request.path).resolve()
        if not path.is_relative_to(root):
            raise BadRequestError("file sources must be inside the project folder")
        if not path.is_file():
            raise BadRequestError(f"no such file: {request.path}")
        try:
            return FileSource(path, realtime=True, loop=request.loop)
        except Exception as exc:  # noqa: BLE001 - not a readable audio file
            raise BadRequestError(f"cannot read {request.path}: {exc}") from exc

    def _build_output(self) -> AudioSink | None:
        try:
            device = resolve_output(self.config.output.device)
        except (DeviceResolutionError, AudioBackendUnavailable) as exc:
            logger.warning("no output device for monitoring: %s", exc)
            return None
        return SpeakerSink(device, self.config.output)

    # --- session control -----------------------------------------------------------------------

    def _prepare_focus(self, progress, stopping) -> None:
        """A Sound Focus session's first warm-up step: its models (step 08: usually preloaded;
        step 09: after an assistant session they are loaded again)."""
        if self.config.api.preload_models or self.residency.mode is not None:
            self.residency.prepare(Mode.SEMANTIC, progress, stopping)

    def _prepare_assistant(self, assistant: AssistantSession):
        def prepare(progress, stopping) -> None:
            from soundspy.asr import whisper

            speaker = assistant.speaker
            if speaker is not None:
                speaker.start()  # loads the voice on its own thread, if it is wanted
            self.residency.prepare(Mode.ASSISTANT, progress, stopping)
            if stopping():
                return
            client, found = self._language_model(progress)
            if stopping():
                return
            assistant.open(whisper.load_transcriber(self.config), client,  # loaded, warm by now
                           llm_state=found.state if found else "off",
                           llm_message=found.message if found else "")
            if speaker is not None and speaker.enabled and speaker.available:
                progress("Preparing models: loading the voice")
                while not speaker.loaded.wait(0.1) and not stopping():
                    pass

        return prepare

    def _build_speaker(self, assistant: AssistantSession) -> Speaker | None:
        """The voice with its open output stream. Called where the microphone is opened: Windows
        lets only one thread use the sound system (``tts/speech.py``)."""
        if self.config.tts is None:
            return None
        sink, problem = None, voice_missing(self.config)
        if not problem:
            try:
                device = resolve_output(self.config.output.device)
                sink = SpeakerSink(device, speech_output(self.config.output))
                sink.open(int(device.default_samplerate), 1)
            except Exception as exc:  # noqa: BLE001 - answers can still be read
                logger.warning("answers cannot be spoken: %s", exc)
                sink = None
                problem = f"the output device cannot be used ({device_reason(exc)})"
        return Speaker(self.config, sink, assistant.on_speech, problem=problem, **self.speech)

    def _language_model(self, progress):
        """The client and how the model was found. Without Ollama the session starts all the
        same: questions are written down, and answered once Ollama runs (step 10)."""
        if self.config.llm is None:
            return None, None
        from soundspy.llm import models
        from soundspy.llm.base import LLMError

        found = models.status(self.config)
        if found.state == "ready" and found.loaded is None:
            # Ollama was started after the first try, or freed the model after a long pause
            progress("Preparing models: loading the language model")
            try:
                models.load_model(self.config)
            except LLMError as exc:
                found = models.LlmStatus(exc.code, str(exc))
        if found.state != "ready":
            logger.warning("the assistant cannot answer: %s", found.message)
        return models.make_client(self.config), found

    def _open_session(self, request: SessionStartRequest) -> Session:
        """Build the source and output, start a session (one attempt). The chain is built on
        the session's worker while it warms up (step 08)."""
        try:
            mode = check_mode(request.mode)
        except ModeUnavailableError as exc:
            raise BadRequestError(str(exc)) from exc
        if mode is Mode.ASSISTANT:
            return self._open_assistant(request)
        method = request.method or self.selected_method
        gate = self.selected_gate if request.gate is None else request.gate
        config, labels = self.config, self.labels

        def chain_factory():
            return build_chain(mode, config, labels, method=method, gate=gate)

        source = self._build_source(request.source)
        session = Session(
            source,
            None,
            chain_factory=chain_factory,
            prepare=self._prepare_focus,
            output=self._build_output(),
            on_event=self._on_event,
            config=self.config,
            mode=mode.value,
        )
        if self.target is not None:
            session.set_target(self.target)
        session.set_bypass(self.bypass)
        session.start()
        return session

    def _open_assistant(self, request: SessionStartRequest) -> Session:
        from soundspy.asr.whisper import asr_available

        reason = asr_available(self.config)
        if reason is not None:
            raise BadRequestError(reason)
        assistant = AssistantSession(self.config, self._on_event, enhancement=self.enhancement,
                                     transcript=self.transcript)
        speaker = self._build_speaker(assistant)
        if speaker is not None:
            assistant.attach_speaker(speaker)
        config, labels = self.config, self.labels
        session = Session(
            self._build_source(request.source),
            None,
            chain_factory=lambda: build_chain(Mode.ASSISTANT, config, labels,
                                              recorder=assistant.recorder),
            prepare=self._prepare_assistant(assistant),
            output=None,  # the audio chain plays nothing; answers have their own output
            on_event=self._on_event,
            config=self.config,
            mode=Mode.ASSISTANT.value,
        )
        try:
            session.start()
        except Exception:
            if speaker is not None:
                speaker.close()  # PortAudio is restarted before the next try
            raise
        self.assistant = assistant
        return session

    def _close_assistant(self) -> None:
        assistant, self.assistant = self.assistant, None
        if assistant is not None:
            assistant.close()

    def start(self, request: SessionStartRequest) -> EngineStatus:
        with self._lock:
            if self.running:
                raise ConflictError("a session is already running; stop it first")
            if self.session is not None:  # a finished/failed session: release it ...
                self.session.stop()
                self._close_assistant()
                self.session = None  # ... and its models: the next mode may need the memory
            # No stream is open now, so PortAudio can safely re-read the devices: headphones or
            # USB devices plugged in/out since the backend started would otherwise use stale
            # device handles.
            refresh_devices()
            try:
                session = self._open_session(request)
            except (BadRequestError, AudioBackendUnavailable):
                raise
            except Exception as first:  # noqa: BLE001 - PortAudio refusing to open a stream
                logger.warning("opening audio failed (%s); re-scanning devices, retrying", first)
                refresh_devices()
                try:
                    session = self._open_session(request)
                except (BadRequestError, AudioBackendUnavailable):
                    raise
                except Exception as exc:  # noqa: BLE001
                    raise AudioOpenError(
                        f"could not open the audio device: {device_reason(exc)}. If headphones "
                        "or a USB device were just plugged in or out, or another app is using the "
                        "microphone exclusively, wait a moment and press Start again."
                    ) from exc
            self.session = session
            if self.assistant is not None:
                return self.status()
            enabled, gain_db, muted = self.monitor
            enabled = enabled or request.monitor
            try:
                session.set_monitor(enabled, gain_db, muted)
            except SessionError as exc:
                logger.warning("monitoring not available: %s", exc)
            return session.status

    def stop(self, db: DbSession | None = None) -> EngineStatus:
        with self._lock:
            session = self.session
            if session is None:
                return self.status()
            session.stop()
            self._close_assistant()
            if session.last_recording is not None and db is not None:
                self._sync(db)
            return session.status

    def shutdown(self) -> None:
        with self._lock:
            if self.session is not None:
                self.session.stop()
            self._close_assistant()
            self.residency.close()

    def set_target(self, target: TargetSpec) -> None:
        self.target = target
        session = self.session
        if session is not None and self.focusing:
            session.set_target(target)

    def set_method(self, method: str) -> EngineStatus:
        """Choose the extraction method of the next session (not while one is running: the
        methods have different delays, and swapping mid-stream would make the sound jump)."""
        with self._lock:
            if self.running:
                raise ConflictError("stop the session to change the extraction method")
            if method != self.selected_method:
                self.gate = None  # each method starts with its own gate default (step 07c)
            self.method = method
            return self.status()

    def set_gate(self, enabled: bool) -> EngineStatus:
        """Switch the gate of the next session: the hybrid gate (Hybrid) or the output gate
        (Neural); like the method, not while one runs: a session keeps the processing it was
        started with."""
        with self._lock:
            if self.running:
                raise ConflictError("stop the session to switch the gate")
            self.gate = bool(enabled)
            return self.status()

    def set_bypass(self, enabled: bool) -> EngineStatus:
        """A/B listening: play the unprocessed (delay-matched) signal instead of the output."""
        self.bypass = bool(enabled)
        session = self.session
        if session is not None and self.focusing:
            session.set_bypass(self.bypass)
        return self.status()

    def set_monitor(self, enabled: bool, gain_db: float, muted: bool) -> EngineStatus:
        session = self.session
        if session is not None and self.focusing:
            try:
                session.set_monitor(enabled, gain_db, muted)
            except SessionError as exc:
                raise ConflictError(str(exc)) from exc
        self.monitor = (enabled, gain_db, muted)
        return self.status()

    # --- assistant (steps 09-12) ---------------------------------------------------------------

    def _assistant(self) -> AssistantSession:
        assistant = self.assistant
        if assistant is None or not self.running:
            raise ConflictError("start the assistant first")
        return assistant

    def ptt_start(self, web: str = "auto") -> None:
        self._assistant_call(lambda a: a.ptt_start(web))

    def ptt_stop(self, web: str | None = None) -> None:
        self._assistant_call(lambda a: a.ptt_stop(web))

    def ask(self, text: str, web: str = "auto") -> None:
        self._assistant_call(lambda a: a.ask(text, web))

    def cancel_answer(self) -> None:
        """The Stop button: no more text, no more speech."""
        def stop(assistant: AssistantSession) -> None:
            assistant.cancel_answer()
            assistant.stop_speech()

        self._assistant_call(stop)

    def stop_speech(self) -> None:
        self._assistant_call(lambda a: a.stop_speech())

    def speak(self, turn_id: str) -> None:
        self._assistant_call(lambda a: a.speak(turn_id))

    def speech_settings(self) -> dict[str, Any]:
        """The choices about spoken answers, with or without a session."""
        tts = self.config.tts
        speaker = self.assistant.speaker if self.assistant is not None else None
        problem = speaker.problem if speaker is not None else voice_missing(self.config)
        if tts is None:
            return {"available": False, "message": problem}
        return {"available": not problem, "message": problem, **self.speech,
                "voices": [{"key": v.key, "title": v.title} for v in tts.voices.values()],
                "speed_range": tts.speed_range}

    def set_speech(self, enabled: bool | None = None, voice: str | None = None,
                   speed: float | None = None) -> None:
        """Whether, with which voice and how fast answers are spoken; remembered for the following
        sessions."""
        tts = self.config.tts
        if tts is None:
            raise ConflictError(voice_missing(self.config))
        if voice is not None and voice not in tts.voices:
            raise ConflictError(f"voice must be one of {', '.join(tts.voices)}")
        low, high = tts.speed_range
        if speed is not None and not low <= speed <= high:
            raise ConflictError(f"speed must be between {low:g} and {high:g}")
        chosen = {k: v for k, v in (("enabled", enabled), ("voice", voice), ("speed", speed))
                  if v is not None}
        self.speech.update(chosen)
        if self.assistant is not None and self.assistant.speaker is not None:
            self.assistant.speaker.configure(**chosen)

    def set_transcript(self, enabled: bool, include_earlier: bool = True) -> None:
        self.transcript = bool(enabled)
        if self.assistant is not None:
            self.assistant.set_transcript(enabled, include_earlier)

    def new_conversation(self) -> None:
        self._assistant_call(lambda a: a.new_conversation())

    def _assistant_call(self, action) -> None:
        try:
            action(self._assistant())
        except AssistantError as exc:
            raise ConflictError(str(exc)) from exc

    def set_enhancement(self, enabled: bool) -> EngineStatus:
        """Recognise the enhanced (True) or the raw version of the next utterances; remembered
        for the following sessions."""
        self.enhancement = bool(enabled)
        if self.assistant is not None:
            self.assistant.set_enhancement(self.enhancement)
        return self.status()

    def record_start(self, label: str | None, notes: str) -> EngineStatus:
        session = self.session
        if session is None or not session.active:
            raise ConflictError("start a session before recording")
        try:
            session.start_recording(self.config.paths["raw"], label=label, notes=notes)
        except SessionError as exc:
            raise ConflictError(str(exc)) from exc
        return session.status

    def record_stop(self, db: DbSession) -> Recording:
        session = self.session
        if session is None:
            raise ConflictError("not recording")
        try:
            path = session.stop_recording()
        except SessionError as exc:
            raise ConflictError(str(exc)) from exc
        return self._row_for(db, path)

    def _sync(self, db: DbSession) -> None:
        sync_all(db, self.config)

    def _row_for(self, db: DbSession, path: Path) -> Recording:
        self._sync(db)
        stored = stored_path(path, self.config.project_root)
        row = db.scalars(select(Recording).where(Recording.path == stored)).one_or_none()
        if row is None:  # a recording outside data/raw would not be indexed
            raise ConflictError(f"recording saved to {path} but not indexed")
        return row

    # --- events: worker thread -> event loop ---------------------------------------------------

    def _on_event(self, event: Event) -> None:
        try:
            self.loop.call_soon_threadsafe(self._publish, event)
        except RuntimeError:  # the loop is closed (app shutting down)
            pass

    def _publish(self, event: Event) -> None:
        try:
            if isinstance(event, EngineStatus):  # the session does not know the choices
                event = self._chosen(event)
            self.ws_manager.publish(event_message(event))
        except Exception:  # noqa: BLE001
            logger.exception("could not publish %s", type(event).__name__)
