"""What the assistant needs from a language model (step 10), independent of who serves it.

A chat is a list of :class:`Message`. ``LLMClient.chat`` returns a :class:`ChatStream`: an
iterator of events that another thread may ``cancel()``::

    TextDelta("A GPU is") ... TextDelta(" a chip")   the answer, piece by piece
    ToolCall("web_search", {"query": ...})           the model asks for a tool
    ChatDone(text, tool_calls, stats)                always the last one, unless cancelled
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]

# why no answer came; the page shows the message, the code is for the program
NOT_RUNNING, MISSING, TIMEOUT, FAILED = "not_running", "missing", "timeout", "failed"


class LLMError(RuntimeError):
    """No (complete) answer. The message is written for the user."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Message:
    role: Role
    content: str
    tool_calls: tuple[ToolCall, ...] = ()  # assistant: what it asked for
    tool_name: str | None = None  # tool: whose result this is


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ChatStats:
    """The server's own measurements of one reply."""

    prompt_tokens: int = 0  # everything the model was given, remembered parts included
    answer_tokens: int = 0
    load_s: float = 0.0
    prompt_s: float = 0.0
    answer_s: float = 0.0
    done_reason: str = "stop"  # "length" = cut off at the maximum number of tokens

    @property
    def tokens_per_s(self) -> float | None:
        return self.answer_tokens / self.answer_s if self.answer_s > 0 else None


@dataclass(frozen=True)
class ChatDone:
    text: str
    tool_calls: tuple[ToolCall, ...]
    stats: ChatStats


ChatEvent = TextDelta | ToolCall | ChatDone


class ChatStream(Iterator[ChatEvent], ABC):
    """One reply being written. Iterating blocks; ``cancel`` may be called from any thread and
    ends the iteration at once (without a ``ChatDone``) and the computation behind it."""

    @property
    @abstractmethod
    def cancelled(self) -> bool: ...

    @abstractmethod
    def cancel(self) -> None: ...


class LLMClient(ABC):
    """Any language model the assistant can use."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The model, as shown to the user."""

    @abstractmethod
    def chat(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None = None,
             *, options: dict[str, Any] | None = None) -> ChatStream:
        """Start a reply. ``tools``: JSON descriptions (``assistant/tools.py``); ``options``
        override the configured sampling settings. Raises :class:`LLMError` here or while
        iterating."""
