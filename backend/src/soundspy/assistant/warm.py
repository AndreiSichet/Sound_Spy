"""Asking the demonstration's questions once, so that their searches are stored (step 12).

A live demonstration should not depend on a search service's daily limit or on slow pages.
``soundspy assistant warm-cache`` asks every question of ``configs/assistant/demo_questions.txt``
exactly as the assistant would. What the search found and the text of the pages go into the web
cache (``tools/cache.py``, one day), and so do the search words the model wrote: asked again, also
in the middle of another conversation, the question gets the same words and therefore the stored
results. The answer itself is not stored; the model writes it anew.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from soundspy.assistant.agent import SEARCH, Agent, Answer
from soundspy.assistant.memory import Conversation
from soundspy.assistant.router import Router
from soundspy.assistant.tools import ToolRegistry, build_tools, results_tokens
from soundspy.config import AppConfig, ConfigError
from soundspy.llm.base import LLMClient


@dataclass(frozen=True)
class Warmed:
    question: str
    answer: Answer
    query: str | None  # None: needs no web search
    service: str | None
    limited: bool  # the preferred service's limit is reached

    @property
    def ok(self) -> bool:
        search = [t for t in self.answer.tools if t.call and t.call.name == SEARCH]
        return self.answer.state == "done" and all(t.ok for t in search)


def read_questions(path: Path) -> list[str]:
    """One question per line; empty lines and lines that begin with ``#`` are skipped."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ConfigError(f"{path}: {exc.strerror or 'cannot be read'}") from exc
    questions = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    if not questions:
        raise ConfigError(f"{path} contains no questions")
    return questions


def warm_cache(config: AppConfig, questions: Sequence[str], client: LLMClient, *,
               tools: ToolRegistry | None = None, pause_s: float | None = None,
               on_result: Callable[[Warmed], None] = lambda warmed: None) -> list[Warmed]:
    """Ask every question in a conversation of its own. ``pause_s`` (default:
    ``evaluation.search_pause_s``) is waited between two real searches."""
    if config.tools is None or config.llm is None:
        raise ConfigError("the assistant has no tools or no language model")
    pause_s = config.tools.evaluation.search_pause_s if pause_s is None else pause_s
    if tools is None:  # the pauses take the place of the app's limit per minute
        web = dataclasses.replace(config.tools.web, max_per_minute=1000)
        tools = build_tools(dataclasses.replace(
            config, tools=dataclasses.replace(config.tools, web=web)))
        tools.prepare()
    out: list[Warmed] = []
    searched_at: float | None = None
    for question in questions:
        if searched_at is not None:
            time.sleep(max(0.0, searched_at + pause_s - time.monotonic()))
            searched_at = None
        agent = Agent(client, config.llm, tools, Router(config.tools.router),
                      results_tokens=results_tokens(config))
        started = time.monotonic()
        answer = agent.answer(Conversation(config.llm.system_prompt), question)
        search = next((t for t in answer.tools if t.call and t.call.name == SEARCH), None)
        details = search.details if search is not None else {}
        warmed = Warmed(question, answer, details.get("query"), details.get("provider"),
                        bool(details.get("limit_reached")))
        if warmed.query and warmed.ok:
            tools.get(SEARCH).remember_query(question, warmed.query)
        if search is not None and not details.get("stored"):
            searched_at = started
        out.append(warmed)
        on_result(warmed)
    return out
