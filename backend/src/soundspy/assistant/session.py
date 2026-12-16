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
                                                                        (thread soundspy-llm)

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
from soundspy.assistant.agent import Agent, CancelToken
from soundspy.assistant.memory import Conversation
from soundspy.assistant.store import SessionStore
from soundspy.assistant.tools import ToolRegistry
from soundspy.assistant.utterance import Utterance, UtteranceRecorder
from soundspy.assistant.worker import LLM_THREAD, JobWorker
from soundspy.config import AppConfig
from soundspy.core.events import (
    AnswerDeltaEvent,
    AnswerDoneEvent,
    AnswerErrorEvent,
    AnswerStartEvent,
    Event,
    PushToTalkEvent,
    TranscriptEvent,
)
from soundspy.llm.base import LLMClient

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


@dataclass(frozen=True)
class _Question:
    chat: _Chat
    asked_at: float  # time.monotonic(): letting go of the button, or sending the text
    text: str = ""
    utterance: Utterance | None = None
    enhanced: bool = True


@dataclass(eq=False)
class _AnswerJob:
    chat: _Chat
    turn: dict[str, Any]
    asked_at: float
    cancel: CancelToken = field(default_factory=CancelToken)


class AssistantSession:
    def __init__(self, config: AppConfig, on_event: Callable[[Event], None], *,
                 root: Path | None = None, enhancement: bool | None = None,
                 tools: ToolRegistry | None = None) -> None:
        self.config = config
        self.settings = config.assistant
        self.enhancement = (self.settings.enhancement if enhancement is None
                            else bool(enhancement))
        self.transcriber: Transcriber | None = None
        self.agent: Agent | None = None
        self._tools = tools  # none in the app until step 11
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
        self._closed = False

    def _new_chat(self) -> _Chat:
        llm = self.config.llm
        store = SessionStore(self._root, info={
            "asr_model": self.config.asr.model, "attenuation_db": self.settings.attenuation_db,
            "gate": self.settings.gate, "preroll_ms": self.settings.preroll_ms,
            "postroll_ms": self.settings.postroll_ms,
            "llm_model": None if llm is None else llm.models[llm.model].title})
        return _Chat(store, Conversation("" if llm is None else llm.system_prompt))

    # --- lifecycle -----------------------------------------------------------------------------

    @property
    def store(self) -> SessionStore:
        return self._chat.store

    @property
    def session_id(self) -> str:
        return self.store.session_id

    def open(self, transcriber: Transcriber, client: LLMClient | None = None, *,
             llm_state: str = "ready", llm_message: str = "") -> None:
        """Start the two threads. The recogniser is loaded and warm; ``client`` is the language
        model (None: questions are only written down), ``llm_state`` how it was found."""
        self.transcriber = transcriber
        if client is not None and self.config.llm is not None:
            self.agent = Agent(client, self.config.llm, self._tools)
            self._llm_state, self._llm_message = llm_state, llm_message
        else:
            self._llm_state = "off"
        self.worker.start()
        self.answers.start()

    def close(self) -> None:
        """End of the session: an utterance being recorded and waiting ones are dropped, an
        answer being written is stopped (and stored as far as it got)."""
        if self._closed:
            return
        self._closed = True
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
        return self.session_id

    # --- push-to-talk (any thread) -------------------------------------------------------------

    def ptt_start(self) -> None:
        if self._closed or self.transcriber is None:
            raise AssistantError("the assistant is not ready yet")
        if self.recorder.press():
            with self._state_lock:
                self._recording += 1
            self.cancel_answer()  # the user has something new to say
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
        self.cancel_answer()  # before: afterwards it could already be this question's own answer
        self.worker.submit(_Question(self._chat, time.monotonic(), text=text))
        self._changed()

    def cancel_answer(self) -> None:
        """Stop the answer being written and any waiting one (the Stop button; new input)."""
        with self._state_lock:
            jobs = list(self._open_answers)
        for job in jobs:
            job.cancel.cancel()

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
                "llm": {
                    "state": "generating" if self.answers.pending else self._llm_state,
                    "message": self._llm_message,
                    "model": (agent.client.name if agent is not None
                              else None if llm is None else llm.models[llm.model].title),
                    "remembered": len(memory.turns) - memory.first, "dropped": memory.first}}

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
                                     enhanced=self.enhancement))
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
            "audio": None, "enhanced": None, "utterance": None, "asr": None, "answer": None}
        if question.utterance is not None:
            self._recognise(store, turn, question.utterance, question.enhanced)
        store.append(turn)
        if question.chat is not self._chat:
            return
        self._emit(TranscriptEvent(self._t(), turn=turn))
        if self.agent is not None and turn["rejected"] is None and turn["error"] is None:
            self._submit_answer(_AnswerJob(question.chat, turn, question.asked_at))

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
                "enhanced": store.save_audio(index, "enhanced", utterance.enhanced),
                "raw": store.save_audio(index, "raw", utterance.raw)}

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
            waited = time.monotonic() - job.asked_at
            answer = agent.answer(job.chat.memory, turn["text"], pieces.add, job.cancel)
            pieces.flush()
            record = answer.record()
            first, total = answer.first_token_s, answer.total_s
            # what the user experiences: from letting go of the button (or pressing Ask)
            record["timings"].update(
                question_to_first_token_s=None if first is None else round(waited + first, 3),
                question_to_done_s=round(waited + total, 3))
            job.chat.store.append({**turn, "answer": record})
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
