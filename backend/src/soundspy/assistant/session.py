"""``AssistantSession``: push-to-talk, recognition, answers and the stored conversation.

::

    button ─► ptt_start / ptt_stop
                     │
    microphone ─► reducer ─► enhancement ─► UtteranceRecorder      (audio thread)
                                                  │ utterance: enhanced + raw
                                                  ▼
                              recognition ─► reject? ─► turn on disk ─► TranscriptEvent
                                                  │                     (thread soundspy-asr)
                                                  ▼ question
                              Agent ─► language model ─► answer on disk ─► Answer...Event
                                                  │                     (thread soundspy-llm)
                                                  ▼ with "Speak answers"
                              Speaker ─► voice ─► loudspeakers ─► TtsEvent
                                                                        (thread soundspy-tts)

**Recognition (step 09).** Both versions of every utterance are kept; ``enhancement`` decides which
one is **recognised**. It can be switched between two questions (a demo of what Tab 1's enhancement
does for the recogniser). A typed question (``ask``) becomes a turn the same way, without
recognition.

**Answers (step 10).** Every accepted question goes to the language model, which sees the earlier
turns of the conversation. **The newest input wins:** pressing the button or sending another
question stops the answer being written (it is kept, marked "interrupted"), and a question that
was still being transcribed when the next one began is not answered. Without a working language
model (Ollama not running, model not installed) questions are still written down; each then gets
an error the user can act on, and the next question simply tries again.

**Tools (step 11).** The answer may need a look at this computer or a web search: ``tools/`` and
``router.py``. ``web`` goes with every question: auto (rules, then the model decide), on (always
search) or off (never). What is being done is sent as ``AnswerStepEvent``, with the sources.

**Speech (step 12).** With "Speak answers" the text of an answer also goes to the ``Speaker``
(``tts/speech.py``), piece by piece as it is written. New input silences it, like the Stop button;
so does ``stop_speech``, which leaves the writing alone. ``speak`` says any stored answer again.

**Transcript mode (step 12).** While it is on, ``transcript.md`` of the conversation is written anew
after every finished turn (``assistant/transcript.py``).

**Conversations.** ``new_conversation`` starts an empty one (new id, new folder, nothing
remembered) without interrupting the audio.

The live audio belongs to ``engine.session.Session``; this object only supplies the recorder at
the end of its chain (``engine/factory.py``). Events go to ``on_event`` from whichever thread they
happen on; the API hands them to its event loop.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from soundspy.asr.base import Transcriber, Transcript
from soundspy.asr.reject import reject_reason
from soundspy.assistant import transcript
from soundspy.assistant.agent import Agent, CancelToken
from soundspy.assistant.memory import Conversation
from soundspy.assistant.router import WEB_MODES, Router, WebMode
from soundspy.assistant.store import SessionStore, read_session, read_turn, read_turns
from soundspy.assistant.tools import Source, Step, ToolRegistry, build_tools, results_tokens
from soundspy.assistant.utterance import Utterance, UtteranceRecorder
from soundspy.assistant.worker import LLM_THREAD, JobWorker
from soundspy.config import AppConfig
from soundspy.core.events import (
    AnswerDeltaEvent,
    AnswerDoneEvent,
    AnswerErrorEvent,
    AnswerStartEvent,
    AnswerStepEvent,
    Event,
    PushToTalkEvent,
    TranscriptEvent,
    TtsEvent,
    WarningEvent,
)
from soundspy.core.problems import explain
from soundspy.engine import cpu
from soundspy.io import disk
from soundspy.llm import models
from soundspy.llm.base import LLMClient, LLMError
from soundspy.tts.speech import Speaker, Talk

log = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 2000
DELTA_S = 0.05  # pieces of an answer are sent at most this often (a page redraws each time)


class AssistantError(RuntimeError):
    """The request does not fit the session's state. Message for the user."""


@dataclass(eq=False)
class _Chat:
    """One conversation: its files and what the model remembers of it."""

    store: SessionStore
    memory: Conversation
    transcript_from: int | None = None  # number of the first turn in it; None: no transcript
    unstored: bool = False  # a part could not be written, and the user was told


@dataclass(frozen=True)
class _Question:
    chat: _Chat
    asked_at: float  # time.monotonic(): letting go of the button, or sending the text
    text: str = ""
    utterance: Utterance | None = None
    enhanced: bool = True
    web: WebMode = "auto"


@dataclass(eq=False)
class _AnswerJob:
    chat: _Chat
    turn: dict[str, Any]
    asked_at: float
    web: WebMode = "auto"
    cancel: CancelToken = field(default_factory=CancelToken)


class AssistantSession:
    def __init__(self, config: AppConfig, on_event: Callable[[Event], None], *,
                 root: Path | None = None, enhancement: bool | None = None,
                 tools: ToolRegistry | None = None, transcript: bool = False) -> None:
        self.config = config
        self._transcript = bool(transcript)  # of new conversations
        self.settings = config.assistant
        self.enhancement = (self.settings.enhancement if enhancement is None
                            else bool(enhancement))
        self.transcriber: Transcriber | None = None
        self.agent: Agent | None = None
        self.tools = build_tools(config, self.describe) if tools is None else tools
        self.web: WebMode = "auto"  # of the question being spoken
        self._on_event = on_event
        self._started = time.monotonic()
        self._root = root or config.paths["assistant"]
        self._chat = self._new_chat()
        self.recorder = UtteranceRecorder(self.settings, self._on_utterance, self._too_long)
        self.worker = JobWorker(self._handle, self._changed)
        self.answers = JobWorker(self._answer, name=LLM_THREAD)
        self._open_answers: list[_AnswerJob] = []
        self._llm_state, self._llm_message = ("off" if config.llm is None else "loading"), ""
        self._state_lock = threading.Lock()
        self._last_state: tuple | None = None
        self._recording = 0  # utterances being recorded (held, or in the post-roll)
        self.speaker: Speaker | None = None  # attach_speaker
        self._turn_lock = threading.Lock()  # the answer and how it was spoken end independently
        self._closed = False
        self._fine_timer = False

    def _new_chat(self) -> _Chat:
        llm = self.config.llm
        store = SessionStore(self._root, info={
            "asr_model": self.config.asr.model, "attenuation_db": self.settings.attenuation_db,
            "gate": self.settings.gate, "preroll_ms": self.settings.preroll_ms,
            "postroll_ms": self.settings.postroll_ms,
            "llm_model": None if llm is None else llm.models[llm.model].title})
        return _Chat(store, Conversation("" if llm is None else llm.system_prompt),
                     1 if self._transcript else None)

    # --- lifecycle -----------------------------------------------------------------------------

    @property
    def store(self) -> SessionStore:
        return self._chat.store

    @property
    def session_id(self) -> str:
        return self.store.session_id

    def attach_speaker(self, speaker: Speaker) -> None:
        """Before ``open``: the voice, with an open output."""
        self.speaker = speaker
        self.recorder.deaf = lambda: speaker.audible  # the microphone hears the loudspeakers

    def on_speech(self, state: str, turn_id: str | None, sentence: int, message: str) -> None:
        """The ``Speaker``'s ``on_change``."""
        self._emit(TtsEvent(self._t(), state, turn_id, sentence, message))

    def open(self, transcriber: Transcriber, client: LLMClient | None = None, *,
             llm_state: str = "ready", llm_message: str = "") -> None:
        """Start the two threads. The recogniser is loaded and warm; ``client`` is the language
        model (None: questions are only written down), ``llm_state`` how it was found."""
        self.transcriber = transcriber
        if client is not None and self.config.llm is not None:
            self.agent = Agent(client, self.config.llm, self.tools,
                               Router(self.config.tools.router) if self.config.tools else None,
                               results_tokens=results_tokens(self.config))
            self._llm_state, self._llm_message = llm_state, llm_message
            self.tools.prepare()
            self._fine_timer = len(self.tools) > 0 and cpu.fine_timer(True)  # reading web pages
        else:
            self._llm_state = "off"
        self.worker.start()
        self.answers.start()
        if low := disk.is_low(self._root, self.config.disk):
            self._emit(WarningEvent(t=self._t(), code="disk_low",
                                    message=f"The conversation is stored, but {low}."))

    def close(self) -> None:
        """End of the session: an utterance being recorded and waiting ones are dropped, an
        answer being written is stopped (and stored as far as it got)."""
        if self._closed:
            return
        self._closed = True
        if self._fine_timer:
            cpu.fine_timer(False)
        if self.speaker is not None:
            self.speaker.close()
        if self.transcriber is not None:
            self.worker.stop()
            self.cancel_answer()
            self.answers.stop()
        self.transcriber = None  # its memory can be freed
        self.agent = None

    def new_conversation(self) -> str:
        """Forget everything said so far and begin a new stored session; returns its id. What was
        asked but not yet transcribed or answered belongs to the old one and is dropped."""
        if self._closed or self.transcriber is None:
            raise AssistantError("the assistant is not ready yet")
        chat = self._new_chat()
        with self._state_lock:
            self._chat = chat
        self.cancel_answer()
        self.stop_speech()
        return self.session_id

    # --- push-to-talk (any thread) -------------------------------------------------------------

    def ptt_start(self, web: str = "auto") -> None:
        """``web``: whether the question being spoken may, must or must not use the internet."""
        self._set_web(web)
        if self._closed or self.transcriber is None:
            raise AssistantError("the assistant is not ready yet")
        self.stop_speech()  # first of all: the microphone hears it
        if self.recorder.press():
            with self._state_lock:
                self._recording += 1
            self.cancel_answer()  # the user has something new to say
            self.stop_speech()  # its first sentence may just have been finished
            self._changed()

    def ptt_stop(self, web: str | None = None) -> None:
        """``web``: when the choice was changed while speaking."""
        if web is not None:
            self._set_web(web)
        if self.recorder.release():
            self._changed()

    def _set_web(self, web: str) -> None:
        if web not in WEB_MODES:
            raise AssistantError(f"web must be one of {', '.join(WEB_MODES)}")
        self.web = web

    def ask(self, text: str, web: str = "auto") -> None:
        """A typed question: the same path, without recognition."""
        if web not in WEB_MODES:
            raise AssistantError(f"web must be one of {', '.join(WEB_MODES)}")
        text = " ".join(text.split())
        if not text:
            raise AssistantError("the question is empty")
        if len(text) > MAX_QUESTION_CHARS:
            raise AssistantError(f"the question is longer than {MAX_QUESTION_CHARS} characters")
        if self._closed or self.transcriber is None:
            raise AssistantError("the assistant is not ready yet")
        # before submitting: afterwards it could already be this question's own answer
        self.cancel_answer()
        self.stop_speech()
        self.worker.submit(_Question(self._chat, time.monotonic(), text=text, web=web))
        self._changed()

    def cancel_answer(self) -> None:
        """Stop the answer being written and any waiting one (the Stop button; new input)."""
        with self._state_lock:
            jobs = list(self._open_answers)
        for job in jobs:
            job.cancel.cancel()

    # --- speech (any thread) -------------------------------------------------------------------

    def stop_speech(self) -> None:
        """Silence at once; an answer being written goes on (as text)."""
        if self.speaker is not None:
            self.speaker.stop()

    def speak(self, turn_id: str) -> None:
        """Say a stored answer, of this or an earlier conversation ("Play")."""
        speaker = self.speaker
        if self._closed or self.transcriber is None:
            raise AssistantError("the assistant is not ready yet")
        if speaker is None or not speaker.available:
            raise AssistantError(speaker.problem if speaker else "there is no voice")
        if self.recorder.held or self._recording:
            raise AssistantError("not while you are speaking")
        turn = read_turn(self._root, turn_id)
        text = ((turn or {}).get("answer") or {}).get("text")
        if not text:
            raise AssistantError("this question has no stored answer")
        speaker.say(turn_id, text)

    # --- transcript mode (any thread) ----------------------------------------------------------

    def set_transcript(self, enabled: bool, include_earlier: bool = True) -> None:
        """``include_earlier``: whether the questions already asked in this conversation are part
        of it. Switched off, the file stays as it is."""
        self._transcript = bool(enabled)
        chat = self._chat
        chat.transcript_from = (None if not enabled else 1 if include_earlier
                                else chat.store.turns + 1)
        self._write_transcript(chat)

    def _write_transcript(self, chat: _Chat) -> None:
        first = chat.transcript_from
        if first is None:
            return
        with self._turn_lock:
            folder = chat.store.folder
            turns = read_turns(folder)
            if not any(transcript.is_part(t) and t["index"] >= first for t in turns):
                return  # nothing to write yet
            try:
                transcript.write(folder, transcript.render(read_session(folder), turns,
                                                           first=first))
            except OSError as exc:  # e.g. the file is open in a program that locks it
                log.warning("could not write the transcript: %s", exc)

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
        t, agent, memory = self.transcriber, self.agent, self._chat.memory
        llm = self.config.llm
        return {"session_id": self.session_id, "state": self.state, "turns": self.store.turns,
                "enhancement": self.enhancement, "attenuation_db": self.settings.attenuation_db,
                "asr_model": t.name if t is not None else self.config.asr.model,
                "asr_device": t.device if t is not None else None,
                "speech": None if self.speaker is None else self.speaker.status(),
                "transcript": {"enabled": self._chat.transcript_from is not None,
                               "first": self._chat.transcript_from or 1},
                "llm": {
                    "state": "generating" if self.answers.pending else self._llm_state,
                    "message": self._llm_message,
                    "web_search": agent is not None and "web_search" in self.tools,
                    "model": (agent.client.name if agent is not None
                              else None if llm is None else llm.models[llm.model].title),
                    "remembered": len(memory.turns) - memory.first, "dropped": memory.first}}

    def describe(self) -> dict[str, Any]:
        """What ``get_system_info`` tells about this program (label -> value)."""
        t, agent = self.transcriber, self.agent
        where = {"cuda": "on the graphics card", "cpu": "on the processor"}
        asr = f"Whisper {t.name if t is not None else self.config.asr.model}"
        if t is not None:
            asr += f" {where.get(t.device, '')}".rstrip()
        minutes = int((time.monotonic() - self._started) // 60)
        return {"Mode": "Assistant (the other mode, Sound Focus, is off)",
                "Speech recognition model": asr,
                "Language model": "none" if agent is None else f"{agent.client.name}, run by "
                                                               "Ollama on this computer",
                "Speech enhancement model": f"DeepFilterNet3, {self.settings.attenuation_db:g} dB "
                                            "noise reduction, "
                                            + ("on" if self.enhancement else "off"),
                "Web search": "available" if "web_search" in self.tools else "not set up",
                "Session": f"running for {minutes} minute{'' if minutes == 1 else 's'}, "
                           f"{self.store.turns} question{'' if self.store.turns == 1 else 's'} "
                           "in this conversation"}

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
        self.worker.submit(_Question(self._chat, utterance.released_at, utterance=utterance,
                                     enhanced=self.enhancement, web=self.web))
        with self._state_lock:
            self._recording = max(0, self._recording - 1)
        if utterance.end != "max_length":
            self._changed()

    def _too_long(self) -> None:
        self._changed(f"Recording stopped after {self.settings.max_utterance_s:g} seconds "
                      "(the longest question).")

    # --- recognition thread --------------------------------------------------------------------

    def _handle(self, question: _Question) -> None:
        if question.chat is not self._chat:
            return  # a new conversation began meanwhile
        store = question.chat.store
        turn_id, index = store.next_turn()
        turn: dict[str, Any] = {
            "id": turn_id, "session_id": store.session_id, "index": index,
            "created": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "input": "text", "text": question.text, "rejected": None, "error": None,
            "audio": None, "enhanced": None, "utterance": None, "asr": None, "answer": None,
            "spoken": False, "speech": None}
        if question.utterance is not None:
            self._recognise(store, turn, question.utterance, question.enhanced)
        self._store(lambda: store.append(turn))
        if question.chat is not self._chat:
            return
        self._emit(TranscriptEvent(self._t(), turn=turn))
        if self.agent is not None and turn["rejected"] is None and turn["error"] is None:
            self._submit_answer(_AnswerJob(question.chat, turn, question.asked_at,
                                           question.web))
        else:
            self._write_transcript(question.chat)

    def _recognise(self, store: SessionStore, turn: dict[str, Any], utterance: Utterance,
                   enhanced: bool) -> None:
        turn.update(input="speech", enhanced=enhanced, utterance={
            "duration_s": round(utterance.duration_s, 3),
            "preroll_s": round(utterance.preroll_s, 3), "end": utterance.end})
        waited = time.monotonic() - utterance.released_at
        try:
            result: Transcript = self.transcriber.transcribe(
                utterance.enhanced if enhanced else utterance.raw)
        except Exception as exc:  # noqa: BLE001 - the turn records the failure
            log.exception("speech recognition failed")
            turn["error"] = f"The question could not be recognised. {explain(exc)}"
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

            def keep() -> None:
                if full := disk.is_full(self._root, self.config.disk):
                    raise OSError(full)
                turn["audio"] = {
                    "enhanced": store.save_audio(index, "enhanced", utterance.enhanced),
                    "raw": store.save_audio(index, "raw", utterance.raw)}

            self._store(keep)

    def _store(self, write: Callable[[], None]) -> None:
        """Run ``write``. A full drive must not cost the user the answer: they are told once per
        conversation, and it goes on without being stored."""
        try:
            write()
        except (OSError, RuntimeError) as exc:  # soundfile's errors are RuntimeErrors
            log.warning("could not store a part of the conversation: %s", exc)
            chat = self._chat
            if not chat.unstored:
                chat.unstored = True
                self._emit(WarningEvent(
                    t=self._t(), code="not_stored",
                    message=f"The conversation goes on, but is not stored completely: {exc}."))

    def _submit_answer(self, job: _AnswerJob) -> None:
        with self._state_lock:
            if job.chat is not self._chat:
                return  # a new conversation began just now
            earlier = list(self._open_answers)
            self._open_answers.append(job)
            # the next question is already being spoken or transcribed (this one still counts)
            newer = self.recorder.held or self._recording > 0 or self.worker.pending > 1
        for other in [*earlier, *([job] if newer else [])]:
            other.cancel.cancel()
        if not self.answers.submit(job):
            with self._state_lock:
                self._open_answers.remove(job)

    # --- answer thread -------------------------------------------------------------------------

    def _answer(self, job: _AnswerJob) -> None:
        turn, agent = job.turn, self.agent
        ids = {"turn_id": turn["id"], "session_id": turn["session_id"]}
        try:
            if agent is None:
                return
            self._emit(AnswerStartEvent(self._t(), **ids, model=agent.client.name))
            pieces = _Pieces(lambda offset, text: self._emit(
                AnswerDeltaEvent(self._t(), turn["id"], offset, text)))
            talk = self._begin_speech(job)

            def write(text: str) -> None:
                pieces.add(text)
                if talk is not None:
                    talk.add(text)

            waited = time.monotonic() - job.asked_at

            def step(step: Step, sources: tuple[Source, ...]) -> None:
                pieces.flush()
                self._emit(AnswerStepEvent(
                    self._t(), turn["id"], step.as_dict(),
                    [{k: v for k, v in s.as_dict().items() if k != "text"} for s in sources]))

            answer = agent.answer(job.chat.memory, turn["text"], write, job.cancel,
                                  web=job.web, on_step=step)
            pieces.flush()
            if talk is not None:
                talk.finish()
            record = answer.record()
            first, total = answer.first_token_s, answer.total_s
            # what the user experiences: from letting go of the button (or pressing Ask)
            record["timings"].update(
                question_to_first_token_s=None if first is None else round(waited + first, 3),
                question_to_done_s=round(waited + total, 3))
            with self._turn_lock:
                turn["answer"] = record
                self._store(lambda: job.chat.store.append(turn))
            self._write_transcript(job.chat)
            if answer.state == "error":
                self._llm_state = answer.error_code or "failed"
                self._llm_message = answer.error or ""
            elif answer.text:
                self._llm_state, self._llm_message = "ready", ""
        finally:
            with self._state_lock:
                self._open_answers.remove(job)
        if answer.state == "error":
            self._emit(AnswerErrorEvent(self._t(), **ids, message=answer.error or "",
                                        answer=record))
        else:
            self._emit(AnswerDoneEvent(self._t(), **ids, answer=record))
            self._limit_memory()

    def _limit_memory(self) -> None:
        """Ollama remembers old questions in the computer's memory (step 13). Too much of it is
        freed here, while the user reads the answer: a question asked now waits for it."""
        if self._closed or self.answers.pending > 1 or self._recording:
            return
        try:
            models.load_again(self.config, wanted=lambda: not self._closed)
        except LLMError as exc:  # the next question says it, too
            self._llm_state, self._llm_message = exc.code, str(exc)

    def _begin_speech(self, job: _AnswerJob) -> Talk | None:
        """The voice for an answer, if it is to be spoken."""
        speaker, turn = self.speaker, job.turn
        if speaker is None or not speaker.enabled or not speaker.available:
            return None

        def spoken(record: dict[str, Any]) -> None:
            with self._turn_lock:
                turn.update(spoken=True, speech=record)
                if turn["answer"] is not None:  # else it is stored with the answer
                    self._store(lambda: job.chat.store.append(turn))

        talk = speaker.begin(turn["id"], asked_at=job.asked_at, on_done=spoken)
        if job.cancel.cancelled:  # the button was pressed just now
            talk.stop()
        return talk


class _Pieces:
    """Collects the model's words (30-100 per second) into at most 20 messages per second; the
    first word goes out at once."""

    def __init__(self, send: Callable[[int, str], None]) -> None:
        self._send = send
        self._sent = 0
        self._waiting = ""
        self._last = float("-inf")

    def add(self, text: str) -> None:
        self._waiting += text
        if time.monotonic() - self._last >= DELTA_S:
            self.flush()

    def flush(self) -> None:
        if self._waiting:
            self._send(self._sent, self._waiting)
            self._sent += len(self._waiting)
            self._waiting = ""
            self._last = time.monotonic()
