"""``AssistantSession``: push-to-talk, recognition and the stored conversation (step 09).

::

    button ─► ptt_start / ptt_stop
                     │
    microphone ─► reducer ─► enhancement ─► UtteranceRecorder      (audio thread)
                                                  │ utterance: enhanced + raw
                                                  ▼
                              AsrWorker ─► Transcriber ─► reject? ─► turn on disk ─► event
                                                                     (its own thread)

Both versions of every utterance are kept; ``enhancement`` decides which one is **recognised**.
It can be switched between two questions (a demo of what Tab 1's enhancement does for the
recogniser). A typed question (``ask``) becomes a turn the same way, without recognition.

The live audio belongs to ``engine.session.Session``; this object only supplies the recorder at
the end of its chain (``engine/factory.py``). Events (``PushToTalkEvent``, ``TranscriptEvent``)
go to ``on_event`` from whichever thread they happen on; the API hands them to its event loop.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from soundspy.asr.base import Transcriber, Transcript
from soundspy.asr.reject import reject_reason
from soundspy.assistant.store import SessionStore
from soundspy.assistant.utterance import Utterance, UtteranceRecorder
from soundspy.assistant.worker import AsrWorker
from soundspy.config import AppConfig
from soundspy.core.events import Event, PushToTalkEvent, TranscriptEvent

log = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 2000


class AssistantError(RuntimeError):
    """The request does not fit the session's state. Message for the user."""


class AssistantSession:
    def __init__(self, config: AppConfig, on_event: Callable[[Event], None], *,
                 root: Path | None = None, enhancement: bool | None = None) -> None:
        self.config = config
        self.settings = config.assistant
        self.enhancement = (self.settings.enhancement if enhancement is None
                            else bool(enhancement))
        self.transcriber: Transcriber | None = None
        self._on_event = on_event
        self._started = time.monotonic()
        self.store = SessionStore(
            root or config.paths["assistant"],
            info={"asr_model": config.asr.model, "attenuation_db": self.settings.attenuation_db,
                  "gate": self.settings.gate, "preroll_ms": self.settings.preroll_ms,
                  "postroll_ms": self.settings.postroll_ms})
        self.recorder = UtteranceRecorder(self.settings, self._on_utterance, self._too_long)
        self.worker = AsrWorker(self._handle, self._changed)
        self._state_lock = threading.Lock()
        self._last_state: tuple | None = None
        self._recording = 0  # utterances being recorded (held, or in the post-roll)
        self._closed = False

    # --- lifecycle -----------------------------------------------------------------------------

    @property
    def session_id(self) -> str:
        return self.store.session_id

    def open(self, transcriber: Transcriber) -> None:
        """Start the recognition thread (the model is loaded and warm)."""
        self.transcriber = transcriber
        self.worker.start()

    def close(self) -> None:
        """End of the session: an utterance being recorded and waiting ones are dropped."""
        if self._closed:
            return
        self._closed = True
        if self.transcriber is not None:
            self.worker.stop()
        self.transcriber = None  # its memory can be freed

    # --- push-to-talk (any thread) -------------------------------------------------------------

    def ptt_start(self) -> None:
        if self._closed or self.transcriber is None:
            raise AssistantError("the assistant is not ready yet")
        if self.recorder.press():
            with self._state_lock:
                self._recording += 1
            self._changed()

    def ptt_stop(self) -> None:
        if self.recorder.release():
            self._changed()

    def ask(self, text: str) -> None:
        """A typed question: the same path, without recognition."""
        text = " ".join(text.split())
        if not text:
            raise AssistantError("the question is empty")
        if len(text) > MAX_QUESTION_CHARS:
            raise AssistantError(f"the question is longer than {MAX_QUESTION_CHARS} characters")
        if self._closed or self.transcriber is None:
            raise AssistantError("the assistant is not ready yet")
        self.worker.submit(text)
        self._changed()

    def set_enhancement(self, enabled: bool) -> None:
        """Which version of the **next** utterances is recognised."""
        self.enhancement = bool(enabled)

    @property
    def state(self) -> str:
        """``listening`` (held), ``transcribing`` (the post-roll, waiting or running), ``idle``."""
        if self.recorder.held:
            return "listening"
        return "transcribing" if self._recording or self.worker.pending else "idle"

    def status(self) -> dict[str, Any]:
        t = self.transcriber
        return {"session_id": self.session_id, "state": self.state, "turns": self.store.turns,
                "enhancement": self.enhancement, "attenuation_db": self.settings.attenuation_db,
                "asr_model": t.name if t is not None else self.config.asr.model,
                "asr_device": t.device if t is not None else None}

    # --- events --------------------------------------------------------------------------------

    def _t(self) -> float:
        return round(time.monotonic() - self._started, 3)

    def _emit(self, event: Event) -> None:
        try:
            self._on_event(event)
        except Exception:  # noqa: BLE001 - a broken listener must not stop audio or recognition
            log.exception("on_event callback failed")

    def _changed(self, message: str = "") -> None:
        with self._state_lock:
            now = (self.state, self.worker.pending)
            if now == self._last_state and not message:
                return
            self._last_state = now
        self._emit(PushToTalkEvent(self._t(), state=now[0], pending=now[1], message=message))

    # --- audio thread --------------------------------------------------------------------------

    def _on_utterance(self, utterance: Utterance) -> None:
        self.worker.submit((utterance, self.enhancement))
        with self._state_lock:
            self._recording = max(0, self._recording - 1)
        if utterance.end != "max_length":
            self._changed()

    def _too_long(self) -> None:
        self._changed(f"Recording stopped after {self.settings.max_utterance_s:g} seconds "
                      "(the longest question).")

    # --- recognition thread --------------------------------------------------------------------

    def _handle(self, job: Any) -> None:
        turn_id, index = self.store.next_turn()
        turn: dict[str, Any] = {
            "id": turn_id, "session_id": self.session_id, "index": index,
            "created": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "input": "text", "text": "", "rejected": None, "error": None, "audio": None,
            "enhanced": None, "utterance": None, "asr": None}
        if isinstance(job, str):
            turn["text"] = job
        else:
            self._recognise(turn, *job)
        self.store.append(turn)
        self._emit(TranscriptEvent(self._t(), turn=turn))

    def _recognise(self, turn: dict[str, Any], utterance: Utterance, enhanced: bool) -> None:
        turn.update(input="speech", enhanced=enhanced, utterance={
            "duration_s": round(utterance.duration_s, 3),
            "preroll_s": round(utterance.preroll_s, 3), "end": utterance.end})
        waited = time.monotonic() - utterance.released_at
        try:
            result: Transcript = self.transcriber.transcribe(
                utterance.enhanced if enhanced else utterance.raw)
        except Exception as exc:  # noqa: BLE001 - the turn records the failure
            log.exception("speech recognition failed")
            turn["error"] = f"speech recognition failed: {type(exc).__name__}: {exc}"
        else:
            turn["text"] = result.text
            turn["rejected"] = reject_reason(result, self.config.asr.reject)
            turn["asr"] = {
                **{k: v for k, v in result.as_dict().items() if k != "text"},
                # from letting go of the button to the text: the post-roll, any earlier
                # utterance in the queue, the recognition
                "wait_s": round(waited, 3),
                "latency_s": round(time.monotonic() - utterance.released_at, 3)}
        if self.settings.keep_audio:  # a few ms; the page can play it as soon as it has the turn
            index = turn["index"]
            turn["audio"] = {
                "enhanced": self.store.save_audio(index, "enhanced", utterance.enhanced),
                "raw": self.store.save_audio(index, "raw", utterance.raw)}
