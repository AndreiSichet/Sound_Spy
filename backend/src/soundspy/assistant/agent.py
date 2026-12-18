"""``Agent``: from a question to an answer (step 10), with tools and a router (step 11).

::

    question ─► Router ──rule: this computer──► get_system_info ─┐
                  │ └────rule / user: web──► query ─► web_search ─┤ results
                  │ no rule                                       ▼
                  └──────────► language model ◄── instructions + remembered turns + question
                                  │      │
                                  │      └─ asks for a tool? ─► ToolRegistry ─► results ─► again
                                  ▼
                 text ─► figures checked (web answers) ─► on_text, piece by piece ─► source numbers

* A rule calls the tool as if the model had asked for it: the model sees the same conversation in
  both cases and only words the answer.
* **After a web page has been read, the program runs no tool any more** for this answer. The page's
  text was written by strangers; whatever it says, it cannot make the assistant read this computer
  and search for what it found there. (Reading the computer first and searching then is possible;
  what such a query may contain is limited by ``tools/privacy.py``.) The tools stay in the prompt,
  because the runner would otherwise have to read the whole conversation again; a model that asks
  for one anyway is asked again without them.
* Only question and answer are remembered, not the tools' results.
* **An answer from the web is made from the web pages only** (step 12). Earlier turns about this
  computer are taken out of the conversation the model sees, unless this very question also needed a
  look at the computer. Figures that no page states are replaced before anybody sees them
  (``citations.py``), and when the pages are about something else the program says so itself.

The agent knows nothing about threads, sessions or the web page. ``answer`` blocks until the answer
is complete, failed or stopped by :class:`CancelToken` (from any thread) and always returns an
:class:`Answer`, whose ``record()`` is what a turn stores.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from soundspy.assistant import citations
from soundspy.assistant.memory import Conversation, estimate_tokens
from soundspy.assistant.router import Decision, Router, WebMode
from soundspy.assistant.tools import Source, Step, ToolContext, ToolRegistry, ToolResult
from soundspy.assistant.tools.fetch import OFFLINE
from soundspy.assistant.tools.privacy import PrivateData
from soundspy.assistant.tools.web import NOT_COVERED_TEXT, without_guesses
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
    ToolCall,
)

log = logging.getLogger(__name__)

SYSTEM, SEARCH = "get_system_info", "web_search"
# said by the program before anything else: a small model remembers wrongly with full confidence
FROM_MEMORY = "so this is from memory and may be wrong."
OFFLINE_TEXT = f"I can't reach the internet right now, {FROM_MEMORY}"
SEARCH_FAILED_TEXT = f"The web search isn't working right now, {FROM_MEMORY}"
# problems of the call, not of the search: the model is told and can try again
NO_FAILURE = ("bad_arguments", "unknown_tool", "empty_query", "not_found", "stopped", "closed")
QUERY_TOKENS = 40
QUERY_PROMPT = ("{question}\n\n(Today is {today}. Do not answer yet. Write only the words to type "
                "into a web search engine to answer this question: a few important words, no "
                "quotation marks, with the names that earlier questions refer to.)")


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
    decision: Decision | None = None
    query_s: float | None = None  # writing the search query
    sources: tuple[Source, ...] = ()
    cited: citations.Cited | None = None

    @property
    def interrupted(self) -> bool:
        return self.state == "interrupted"

    def record(self) -> dict[str, Any]:
        tokens = sum(s.answer_tokens for s in self.stats)
        seconds = sum(s.answer_s for s in self.stats)
        used = self.cited.numbers if self.cited else ()
        search = next((t.details for t in self.tools if "query" in t.details), {})
        local = [t.elapsed_s for t in self.tools if "category" in t.details]
        done = [name for name, tool in (("system", SYSTEM), ("search", SEARCH))
                if any(t.call and t.call.name == tool for t in self.tools)]
        return {
            "text": self.text, "model": self.model, "state": self.state,
            "interrupted": self.interrupted, "error": self.error,
            "timings": {
                "first_token_s": _round(self.first_token_s), "total_s": _round(self.total_s),
                "tokens_per_s": round(tokens / seconds, 1) if seconds > 0 else None,
                "load_s": _round(sum(s.load_s for s in self.stats)),
                "stages": {"system_s": _round(sum(local)) if local else None,
                           "query_s": _round(self.query_s), "search_s": search.get("search_s"),
                           "read_s": search.get("read_s")}},
            "tokens": {"prompt": self.stats[-1].prompt_tokens if self.stats else None,
                       "answer": tokens if self.stats else None},
            "cut_off": any(s.done_reason == "length" for s in self.stats),
            "route": {**(self.decision.record() if self.decision else
                         {"by": "model", "rule": None, "web": "auto", "planned": []}),
                      "used": done},
            "search_query": search.get("query"),
            "sources": [{**{k: v for k, v in s.as_dict().items() if k != "text"},
                         "cited": s.number in used} for s in self.sources],
            "citations": self.cited.how if self.cited else None,
            "citation_added": self.cited is not None and self.cited.added,
            "coverage": search.get("coverage"),
            "covered": search.get("covered"),
            "unfounded": list(self.cited.unfounded) if self.cited else [],
            "tool_calls": [t.record() for t in self.tools],
            "memory": {"remembered": self.remembered, "dropped": self.dropped}}


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


class Agent:
    def __init__(self, client: LLMClient, config: LlmConfig, tools: ToolRegistry | None = None,
                 router: Router | None = None, *, results_tokens: int = 0) -> None:
        """``router``: None = the model decides alone (step 10). ``results_tokens``: room kept
        free in the model's context for what the tools return."""
        self.client = client
        self.config = config
        self.tools = tools or ToolRegistry()
        self.router = router
        described = self.tools.described()
        # room in the model's context for the answer and, with tools, for their descriptions
        self._reserve = config.max_answer_tokens + (
            estimate_tokens(str(described)) + results_tokens if described else 0)

    def answer(self, conversation: Conversation, question: str,
               on_text: Callable[[str], None] = lambda piece: None,
               cancel: CancelToken | None = None, *, web: WebMode = "auto",
               on_step: Callable[[Step, tuple[Source, ...]], None] = lambda step, sources: None
               ) -> Answer:
        """Answer one question; a finished or stopped answer is added to the conversation.
        ``on_step``: what is being done, with the sources as soon as they are known."""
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

        conversation.private.add_question(question)
        run = _Run(self, out, say, cancel, on_step, question, web, conversation.private,
                   prompt.local)
        try:
            run.loop(prompt.messages)
        except LLMError as exc:
            if not cancel.cancelled:
                out.state, out.error, out.error_code = "error", str(exc), exc.code
        run.flush()
        if cancel.cancelled and out.state != "error":
            out.state = "interrupted"
        out.text = out.text.rstrip()
        if out.state == "done" and not out.text:
            out.state, out.error_code = "error", FAILED
            out.error = "The language model gave an empty answer. Ask again in other words."
        if run.checker is not None:
            out.cited = run.checker.finish(out.text)
            out.text = out.cited.text
        out.total_s = time.perf_counter() - started
        if out.state != "error":
            conversation.add(question, citations.remembered(out.cited) if out.cited else out.text,
                             local=bool(run.local_results))
        return out


class _Run:
    """One answer being made."""

    def __init__(self, agent: Agent, out: Answer, say: Callable[[str], None],
                 cancel: CancelToken, on_step: Callable[[Step, tuple[Source, ...]], None],
                 question: str, web: WebMode, private: PrivateData,
                 earlier_local: frozenset[int] = frozenset()) -> None:
        """``earlier_local``: the messages of earlier turns about this computer."""
        self.agent, self.out, self.say, self.cancel = agent, out, say, cancel
        self.earlier_local = earlier_local
        self.local_results: list[str] = []  # what this computer said for this question
        self.checker: citations.Checker | None = None  # from the search on
        self.checked: citations.CheckedText | None = None
        self.on_step, self.question, self.private = on_step, question, private
        self.tools = agent.tools
        self.decision = None
        if agent.router is not None and len(self.tools):
            self.decision = out.decision = agent.router.decide(question, web)
            if not self.decision.may_search:
                self.tools = self.tools.without(SEARCH)
        self.offered = self.tools.described() or None
        self.closed = False  # no tool is run any more: see the module's description
        self.context = ToolContext(
            question=question, on_step=lambda step: on_step(step, ()),
            cancelled=lambda: cancel.cancelled, private=private,
            encyclopedia=bool(self.decision and self.decision.encyclopedia))

    def loop(self, messages: list[Message]) -> None:
        self._planned(messages)
        offered, rounds = self.offered, self.agent.config.max_tool_rounds
        for round_ in range(rounds + 1):
            if self.cancel.cancelled:
                return
            if round_ == rounds:  # the last one: the model has to answer with what it has
                offered = None
            done = self._reply(messages, offered)
            if done is None or not done.tool_calls or offered is None:
                return  # stopped, or answered
            if self.closed:
                log.info("the model asked for %s after a web search: refused",
                         [c.name for c in done.tool_calls])
                offered = None
            else:
                self._use(messages, done.text, done.tool_calls)

    def _text(self, piece: str) -> None:
        """Words of the model."""
        if self.checked is not None:
            self.checked.add(piece)
        else:
            self.say(piece)

    def flush(self) -> None:
        if self.checked is not None:
            self.checked.flush()

    # --- tools ----------------------------------------------------------------------------------

    def _planned(self, messages: list[Message]) -> None:
        """What the router decided, done before the model is asked."""
        plan = self.decision
        if plan is None:
            return
        if plan.category is not None and SYSTEM in self.tools:
            self._use(messages, "", (ToolCall(SYSTEM, {"category": plan.category}),))
        if plan.search and SEARCH in self.tools and not self.cancel.cancelled:
            query = self._query(messages)
            if not self.cancel.cancelled:
                self._use(messages, "", (ToolCall(SEARCH, {"query": query}),))

    def _use(self, messages: list[Message], text: str, calls: tuple[ToolCall, ...]) -> None:
        messages.append(Message("assistant", text, tool_calls=calls))
        for call in calls:
            if self.cancel.cancelled:
                return
            if call.name == SEARCH and (query := str(call.arguments.get("query") or "")):
                seen = " ".join(m.content for m in messages if m.role != "system")
                call = replace(call, arguments={**call.arguments, "query": without_guesses(
                    query, self.question, seen)})
            if self.closed:  # by an earlier call of the same reply
                result = ToolResult("Error: no more tools after a web search.", error="closed",
                                    call=call)
            else:
                result = self.tools.execute(call, self.context)
            self._note(result)
            messages.append(Message("tool", result.content, tool_name=call.name))
        if self.checker is not None and self.earlier_local and not self.local_results:
            # what earlier answers said about this computer has no place in an answer from the web
            messages[:] = [m for i, m in enumerate(messages) if i not in self.earlier_local]
            self.earlier_local = frozenset()

    def _note(self, result: ToolResult) -> None:
        out = self.out
        out.tools.append(result)
        if result.call.name == SEARCH:
            if result.sources:
                out.sources = result.sources
                self.on_step(Step("sources", "sources", "", "done"), result.sources)
            elif not result.ok and result.error not in NO_FAILURE:
                # the user hears it from the program, not from the model
                self.closed = True
                self.say((OFFLINE_TEXT if result.error == OFFLINE else SEARCH_FAILED_TEXT) + " ")
        elif result.sources and not out.sources:
            out.sources = result.sources
            self.on_step(Step("sources", "sources", "", "done"), result.sources)
        if result.ok and not result.untrusted:
            self.local_results.append(result.content)
        if result.untrusted:
            self.checker = citations.Checker(tuple(s for s in out.sources if s.url), self.question,
                                             "\n".join(self.local_results))
            self.checked = citations.CheckedText(self.checker, self.say)
            if result.details.get("covered") is False:
                self.say(NOT_COVERED_TEXT + " ")
        self.private.add_local(result.content if not result.untrusted else "", result.shareable,
                               result.devices)
        if result.untrusted:
            self.closed = True

    # --- the language model ---------------------------------------------------------------------

    def _query(self, messages: list[Message]) -> str:
        """The search words for the question: written by the model, which knows what "it" refers
        to and repairs recognition mistakes; the question itself if that gives nothing usable."""
        started = time.perf_counter()
        planned = getattr(self.tools.get(SEARCH), "planned_query", lambda question: None)
        if (query := planned(self.question)) is not None:  # a demo question, asked before today
            return query
        now = time.localtime()
        today = f"{now.tm_mday} {time.strftime('%B %Y', now)}"
        asked = Message("user", QUERY_PROMPT.format(question=self.question, today=today))
        if messages[-1].role == "user":
            prompt = [*messages[:-1], asked]
        else:  # after a look at this computer
            prompt = [*messages, asked]
        self.on_step(Step("search", "search", "Searching the web…"), ())
        stream = self.agent.client.chat(prompt, self.offered, options={
            "num_predict": QUERY_TOKENS, "temperature": 0.0})
        self.cancel.attach(stream)
        text, call = "", None
        for event in stream:
            if isinstance(event, TextDelta):
                text += event.text
            elif isinstance(event, ToolCall) and event.name == SEARCH:
                call = str(event.arguments.get("query", ""))
            elif isinstance(event, ChatDone):
                self.out.stats.append(event.stats)
        self.out.query_s = time.perf_counter() - started
        line = call or next((t for t in text.splitlines() if t.strip()), "")
        line = re.sub(r"^\W*(search )?(query|words)\W*:\s*", "", line, flags=re.IGNORECASE)
        line = re.sub(r"[\"“”*`]+", "", line).strip(" .")
        return line if 1 <= len(line.split()) <= 24 else self.question

    def _reply(self, messages: list[Message], tools: list[dict[str, Any]] | None
               ) -> ChatDone | None:
        new_paragraph = bool(self.out.text) and not self.out.text.endswith(" ")
        stream = self.agent.client.chat(messages, tools)
        self.cancel.attach(stream)
        for event in stream:
            if isinstance(event, TextDelta):
                if new_paragraph:  # text before a tool call stays; the answer starts below it
                    self._text("\n\n")
                    new_paragraph = False
                self._text(event.text)
            elif isinstance(event, ChatDone):
                self.out.stats.append(event.stats)
                return event
        return None
