"""What the model remembers of a conversation (step 10).

A language model has no memory of its own: with every question it is given the whole conversation
again. It can read only ``num_ctx`` tokens at once, so a long conversation has to lose its
beginning::

    num_ctx = | instructions | remembered turns ... | question | room for the answer |

* Only answered turns are remembered. A stopped answer counts with the part that was written.
* When the next question would not fit, the **oldest** turns are dropped, the instructions never.
* An answer that came from this computer is marked (``local``): when a later question is answered
  from web pages, the model does not see it again, or it would offer the installed version of a
  driver as the newest one.
* Then a few more are dropped than necessary (down to ``LOW_WATER``). Ollama keeps what the model
  has already read as long as the beginning stays the same, and only reads what is new. Dropping one
  turn per question would change the beginning every time, and the model would have to read
  everything again before every answer.

Lengths are estimated from the number of characters (``CHARS_PER_TOKEN``, deliberately low, so that
the estimate is rather too long): counting exactly would need each model's own word list.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from soundspy.assistant.tools.privacy import PrivateData
from soundspy.llm.base import Message

CHARS_PER_TOKEN = 4.0  # measured: 4.4-5.1 in the evaluated models' English answers; code less
PER_MESSAGE = 8  # the marks around a message
LOW_WATER = 0.6


def estimate_tokens(text: str) -> int:
    return PER_MESSAGE + int(len(text) / CHARS_PER_TOKEN) + 1


@dataclass(frozen=True)
class Prompt:
    messages: list[Message]
    remembered: int  # earlier turns the model sees
    dropped: int  # earlier turns that no longer fit
    local: frozenset[int] = frozenset()  # the messages that tell something about this computer


@dataclass
class Conversation:
    """One conversation; used by one thread at a time (the answer worker)."""

    system_prompt: str
    turns: list[tuple[str, str]] = field(default_factory=list)
    first: int = 0  # the oldest turn still remembered
    private: PrivateData = field(default_factory=PrivateData)  # not to be sent to a search service
    local: set[int] = field(default_factory=set)  # turns that tell something about this computer

    def add(self, question: str, answer: str, *, local: bool = False) -> None:
        if answer.strip():
            if local:
                self.local.add(len(self.turns))
            self.turns.append((question, answer))

    def prompt(self, question: str, *, num_ctx: int, reserve: int) -> Prompt:
        """The messages for the next question; ``reserve``: tokens for the answer (and tools)."""
        fixed = estimate_tokens(self.system_prompt) + estimate_tokens(question) + reserve
        room = max(0, num_ctx - fixed)
        costs = [estimate_tokens(q) + estimate_tokens(a) for q, a in self.turns]
        used = sum(costs[self.first:])
        if used > room:
            while self.first < len(costs) and used > LOW_WATER * room:
                used -= costs[self.first]
                self.first += 1
        messages, local = [Message("system", self.system_prompt)], []
        for i, (q, a) in enumerate(self.turns[self.first:], self.first):
            if i in self.local:
                local += [len(messages), len(messages) + 1]
            messages += [Message("user", q), Message("assistant", a)]
        messages.append(Message("user", question))
        return Prompt(messages, len(self.turns) - self.first, self.first, frozenset(local))
