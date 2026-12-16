"""``Agent``: from a question to an answer (step 10).

::

    instructions + remembered turns + question
              │
              ▼
        language model ──► text ──► on_text (piece by piece: the page)
              │
              └─ asks for tools? ──► ToolRegistry ──► results ──► language model again
                                     (at most ``max_tool_rounds`` times, then without tools)

The agent knows nothing about threads, sessions or the web page. ``answer`` blocks until the answer
is complete, failed or stopped by :class:`CancelToken` (from any thread) and always returns an
:class:`Answer`, whose ``record()`` is what a turn stores.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from soundspy.assistant.memory import Conversation, estimate_tokens
from soundspy.assistant.tools import ToolRegistry, ToolResult
from soundspy.config import LlmConfig
from soundspy.llm.base import (
    FAILED,
    ChatDone,
    ChatStats,
    ChatStream,
    LLMClient,
    LLMError,
    Message,
    TextDelta,
)


class CancelToken:
    """Stops an answer: the reply being streamed now, and any later one."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stream: ChatStream | None = None
        self.cancelled = False

    def cancel(self) -> None:
        with self._lock:
            self.cancelled = True
            stream = self._stream
        if stream is not None:
            stream.cancel()

    def attach(self, stream: ChatStream) -> None:
        with self._lock:
            self._stream = stream
            cancelled = self.cancelled
        if cancelled:
            stream.cancel()


@dataclass
class Answer:
    model: str
    text: str = ""
    state: str = "done"  # done | interrupted | error
    error: str | None = None  # for the user
    error_code: str | None = None
    first_token_s: float | None = None  # from handing over the question to the first word
    total_s: float = 0.0
    stats: list[ChatStats] = field(default_factory=list)  # one per reply (tools: several)
    tools: list[ToolResult] = field(default_factory=list)
    remembered: int = 0
    dropped: int = 0

    @property
    def interrupted(self) -> bool:
        return self.state == "interrupted"

    def record(self) -> dict[str, Any]:
        tokens = sum(s.answer_tokens for s in self.stats)
        seconds = sum(s.answer_s for s in self.stats)
        return {
            "text": self.text, "model": self.model, "state": self.state,
            "interrupted": self.interrupted, "error": self.error,
            "timings": {
                "first_token_s": _round(self.first_token_s), "total_s": _round(self.total_s),
                "tokens_per_s": round(tokens / seconds, 1) if seconds > 0 else None,
                "load_s": _round(sum(s.load_s for s in self.stats))},
            "tokens": {"prompt": self.stats[-1].prompt_tokens if self.stats else None,
                       "answer": tokens if self.stats else None},
            "cut_off": any(s.done_reason == "length" for s in self.stats),
            "tool_calls": [t.record() for t in self.tools],
            "memory": {"remembered": self.remembered, "dropped": self.dropped}}


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


class Agent:
    def __init__(self, client: LLMClient, config: LlmConfig,
                 tools: ToolRegistry | None = None) -> None:
        self.client = client
        self.config = config
        self.tools = tools or ToolRegistry()
        described = self.tools.described()
        self._described = described or None
        # room in the model's context for the answer and, with tools, for their descriptions
        self._reserve = config.max_answer_tokens + (
            estimate_tokens(str(described)) if described else 0)

    def answer(self, conversation: Conversation, question: str,
               on_text: Callable[[str], None] = lambda piece: None,
               cancel: CancelToken | None = None) -> Answer:
        """Answer one question; a finished or stopped answer is added to the conversation."""
        cancel = cancel or CancelToken()
        started = time.perf_counter()
        prompt = conversation.prompt(question, num_ctx=self.config.num_ctx,
                                     reserve=self._reserve)
        out = Answer(self.client.name, remembered=prompt.remembered, dropped=prompt.dropped)

        def say(piece: str) -> None:
            if not out.text:
                piece = piece.lstrip()
                if not piece:
                    return
                out.first_token_s = time.perf_counter() - started
            out.text += piece
            on_text(piece)

        try:
            self._loop(prompt.messages, out, say, cancel)
        except LLMError as exc:
            if not cancel.cancelled:
                out.state, out.error, out.error_code = "error", str(exc), exc.code
        if cancel.cancelled and out.state != "error":
            out.state = "interrupted"
        out.text = out.text.rstrip()
        if out.state == "done" and not out.text:
            out.state, out.error_code = "error", FAILED
            out.error = "The language model gave an empty answer. Ask again in other words."
        out.total_s = time.perf_counter() - started
        if out.state != "error":
            conversation.add(question, out.text)
        return out

    def _loop(self, messages: list[Message], out: Answer, say: Callable[[str], None],
              cancel: CancelToken) -> None:
        for round_ in range(self.config.max_tool_rounds + 1):
            # the last round offers no tools: the model has to answer with what it has
            offered = self._described if round_ < self.config.max_tool_rounds else None
            done = self._reply(messages, offered, say, cancel, new_paragraph=bool(out.text))
            if done is None:
                return  # stopped
            out.stats.append(done.stats)
            if not done.tool_calls or offered is None:
                return
            messages.append(Message("assistant", done.text, tool_calls=done.tool_calls))
            for call in done.tool_calls:
                if cancel.cancelled:
                    return
                result = self.tools.execute(call)
                out.tools.append(result)
                messages.append(Message("tool", result.text, tool_name=call.name))

    def _reply(self, messages: list[Message], tools: list[dict[str, Any]] | None,
               say: Callable[[str], None], cancel: CancelToken, *, new_paragraph: bool
               ) -> ChatDone | None:
        if cancel.cancelled:
            return None
        stream = self.client.chat(messages, tools)
        cancel.attach(stream)
        for event in stream:
            if isinstance(event, TextDelta):
                if new_paragraph:  # text before a tool call stays; the answer starts below it
                    say("\n\n")
                    new_paragraph = False
                say(event.text)
            elif isinstance(event, ChatDone):
                return event
        return None
