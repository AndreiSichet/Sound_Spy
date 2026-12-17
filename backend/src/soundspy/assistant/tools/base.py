"""What a tool is, and the registry through which the language model uses them (steps 10, 11).

The model never runs anything itself. It can only write "call ``get_system_info`` with
``{"category": "gpu"}``"; the program looks the name up in a :class:`ToolRegistry`, checks the
arguments against the tool's description, runs the tool and gives the result back as text. A name
that is not registered, a wrong argument, a failing or a slow tool is also answered with a text, so
that the model can correct itself or say that it did not work.

**Read-only (rule 21).** A tool must say ``read_only = True``, otherwise the registry refuses it.
That is a promise; ``tests/assistant/test_tools_guard.py`` checks the code behind it: nothing in
this package may start a program or write a file, except ``cache.py`` its own cache.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import queue
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, ClassVar

from soundspy.llm.base import ToolCall

log = logging.getLogger(__name__)

TYPES: dict[str, Any] = {"string": str, "integer": int, "number": (int, float),
                         "boolean": bool, "array": list, "object": dict}
TOOL_THREAD = "soundspy-tool"


@dataclass(frozen=True)
class Source:
    """Where a fact comes from. ``number`` is its label in the answer: [1], [2] ..."""

    number: int
    title: str
    url: str  # empty: this computer
    domain: str
    date: str | None = None
    text: str = ""  # what the model was given of it

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class Step:
    """One line of "what is it doing", shown under the question while an answer is prepared.
    The same ``id`` again replaces the line."""

    id: str
    kind: str  # system | query | search | read
    text: str
    state: str = "running"  # running | done | failed
    elapsed_s: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class ToolContext:
    """What a tool may know about the question it is used for."""

    question: str = ""
    on_step: Callable[[Step], None] = lambda step: None
    cancelled: Callable[[], bool] = lambda: False
    private: Any = None  # tools/privacy.py PrivateData: what must not leave the computer
    encyclopedia: bool = False  # the question is one for an encyclopedia


@dataclass(frozen=True)
class ToolResult:
    content: str  # what the model gets to read
    display: str = ""  # one short line for the page
    sources: tuple[Source, ...] = ()
    elapsed_s: float = 0.0
    error: str | None = None  # a short code or sentence; the model reads ``content``
    details: dict[str, Any] = field(default_factory=dict)  # for the stored turn (query, times)
    shareable: tuple[str, ...] = ()  # parts of ``content`` a web search may mention
    devices: tuple[str, ...] = ()  # names of devices in it: never in a web search
    untrusted: bool = False  # ``content`` was written by strangers (web pages)
    call: ToolCall | None = None  # set by the registry

    @property
    def ok(self) -> bool:
        return self.error is None

    def record(self) -> dict[str, Any]:
        """For the stored turn."""
        call = self.call or ToolCall("")
        return {"name": call.name, "arguments": call.arguments, "ok": self.ok,
                "result": self.content, "seconds": round(self.elapsed_s, 3),
                "display": self.display, "error": self.error, "details": self.details}


class Tool(ABC):
    name: ClassVar[str] | str
    description: ClassVar[str] | str  # for the model: what it gives and when to use it
    parameters: ClassVar[dict[str, Any]] | dict[str, Any]  # JSON Schema of an object
    read_only: ClassVar[bool] | bool = False  # every tool has to say it: the registry insists
    timeout_s: ClassVar[float] | float = 5.0

    @abstractmethod
    def run(self, args: dict[str, Any], context: ToolContext) -> ToolResult:
        """``args`` were checked against ``parameters``."""

    def prepare(self) -> None:  # noqa: B027 - most tools have nothing to prepare
        """What makes the first use slow (loading packages); done while the session starts."""

    def described(self) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters}}


class FunctionTool(Tool):
    """A tool made from a function of the arguments that returns text or JSON data (stand-ins
    in the evaluations and tests)."""

    def __init__(self, name: str, description: str, parameters: dict[str, Any],
                 function: Callable[..., Any], *, read_only: bool = True,
                 timeout_s: float = 5.0) -> None:
        self.name, self.description, self.parameters = name, description, parameters
        self.read_only, self.timeout_s = read_only, timeout_s
        self._function = function

    def run(self, args: dict[str, Any], context: ToolContext) -> ToolResult:
        result = self._function(**args)
        if isinstance(result, ToolResult):
            return result
        return ToolResult(result if isinstance(result, str)
                          else json.dumps(result, ensure_ascii=False))


def argument_error(tool: Tool, arguments: dict[str, Any]) -> str | None:
    """What is wrong with the arguments (the parts of JSON Schema the tools use), or None."""
    properties = tool.parameters.get("properties", {})
    for name in tool.parameters.get("required", ()):
        if name not in arguments:
            return f"the argument {name!r} is missing"
    for name, value in arguments.items():
        if name not in properties:
            return f"there is no argument {name!r} (arguments: {', '.join(properties) or 'none'})"
        rule = properties[name]
        kind = TYPES.get(rule.get("type", ""))
        if kind is not None and (not isinstance(value, kind)
                                 or (isinstance(value, bool) and kind is not bool)):
            return f"{name!r} must be of type {rule['type']}"
        if "enum" in rule and value not in rule["enum"]:
            return f"{name!r} must be one of: {', '.join(map(str, rule['enum']))}"
    return None


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if getattr(tool, "read_only", False) is not True:
                raise ValueError(f"the tool {tool.name!r} does not declare read_only = True: "
                                 "the assistant only has tools that change nothing (rule 21)")
            self._tools[tool.name] = tool

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def without(self, *names: str) -> ToolRegistry:
        return ToolRegistry(t for n, t in self._tools.items() if n not in names)

    def prepare(self) -> None:
        for tool in self._tools.values():
            try:
                tool.prepare()
            except Exception:  # noqa: BLE001 - the first use will say what is wrong
                log.exception("preparing the tool %s failed", tool.name)

    def described(self) -> list[dict[str, Any]]:
        return [tool.described() for tool in self._tools.values()]

    def execute(self, call: ToolCall, context: ToolContext | None = None) -> ToolResult:
        """Never raises and never takes longer than the tool's ``timeout_s``: a problem becomes
        the text the model reads. The tool runs on its own thread, so that stopping the answer
        also ends the waiting for a slow web page (the thread ends with its own timeout)."""
        context = context or ToolContext()
        started = time.perf_counter()
        tool = self._tools.get(call.name)
        if tool is None:
            result = _problem(f"there is no tool {call.name!r}. Tools: "
                              f"{', '.join(self._tools) or 'none'}", "unknown_tool")
        elif (problem := argument_error(tool, call.arguments)) is not None:
            result = _problem(problem, "bad_arguments")
        else:
            result = self._run(tool, call, context)
        return dataclasses.replace(result, call=call, elapsed_s=time.perf_counter() - started)

    @staticmethod
    def _run(tool: Tool, call: ToolCall, context: ToolContext) -> ToolResult:
        box: queue.SimpleQueue[ToolResult] = queue.SimpleQueue()

        def work() -> None:
            try:
                box.put(tool.run(dict(call.arguments), context))
            except Exception as exc:  # noqa: BLE001 - the model is told, the answer goes on
                log.exception("the tool %s failed", tool.name)
                box.put(_problem(f"the tool failed ({type(exc).__name__}: {exc})", "failed"))

        threading.Thread(target=work, name=TOOL_THREAD, daemon=True).start()
        deadline = time.monotonic() + tool.timeout_s
        while True:
            try:
                return box.get(timeout=0.05)
            except queue.Empty:
                if context.cancelled():
                    return _problem("stopped by the user", "stopped")
                if time.monotonic() > deadline:
                    return _problem(f"the tool did not finish within {tool.timeout_s:g} seconds",
                                    "timeout")


def _problem(text: str, code: str) -> ToolResult:
    return ToolResult(f"Error: {text}.", error=code)
