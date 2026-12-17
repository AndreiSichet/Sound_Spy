"""``Router``: which way should a question take? (step 11)

Small language models are unreliable at choosing tools (step 10: 70-80 % right, and all of them
search the web for things they know). Most questions that need a tool are easy to recognise by
their words, though. So the decision is shared:

1. **The user** may force it: "Search the web" = always search, "Don't search" = never.
2. **Rules** (``configs/assistant/router.yaml``, nothing here in the code) recognise questions about
   this computer and questions about current things. The program then calls the tool itself, as if
   the model had asked for it, and the model only words the answer.
3. **Everything else** is decided by the model, with both tools offered.

A :class:`Decision` is kept in the stored turn (who decided, which rule).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from soundspy.config import RouterConfig

WebMode = Literal["auto", "on", "off"]
WEB_MODES: tuple[WebMode, ...] = ("auto", "on", "off")


@dataclass(frozen=True)
class Decision:
    by: str  # user | rule | model
    category: str | None = None  # read this from the computer first
    search: bool = False  # then search the web
    rule: str | None = None
    encyclopedia: bool = False  # ask Wikipedia first
    web: WebMode = "auto"

    @property
    def may_search(self) -> bool:
        return self.web != "off"

    def record(self) -> dict[str, Any]:
        """For the stored turn."""
        return {"by": self.by, "rule": self.rule, "web": self.web,
                "planned": [*(["system"] if self.category else []),
                            *(["search"] if self.search else [])]}


class Router:
    def __init__(self, config: RouterConfig) -> None:
        self.config = config

    def decide(self, question: str, web: WebMode = "auto") -> Decision:
        text = re.sub(r"[‘’]", "'", " ".join(question.split()))
        encyclopedia = any(p.search(text) for p in self.config.encyclopedia)
        system = next((r for r in self.config.system if r.matches(text)), None)
        if web == "on":  # what this computer is still matters for "can my laptop run ...?"
            both = system if system is not None and system.then_search else None
            return Decision("user", both.category if both else None, True, "search is on",
                            encyclopedia, web)
        if system is not None:
            return Decision("rule", system.category, system.then_search and web != "off",
                            system.id, encyclopedia, web)
        search = next((r for r in self.config.search if r.matches(text)), None)
        if search is not None and web != "off":
            return Decision("rule", None, True, search.id, encyclopedia, web)
        return Decision("user" if web == "off" and search is not None else "model",
                        encyclopedia=encyclopedia, web=web)
