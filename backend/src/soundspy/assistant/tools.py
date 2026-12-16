"""Tools the language model may ask for (step 10: the mechanism; step 11: the tools).

The model never runs anything itself. It can only write "call ``get_system_info`` with
``{"item": "gpu"}``"; the program looks the name up in a :class:`ToolRegistry`, checks the
arguments against the tool's description, calls the function and gives the result back as text.
A name that is not registered, a wrong argument or a failing tool is also answered with a text, so
that the model can correct itself or say that it did not work.

In the app the registry is empty until step 11; ``soundspy evaluate llm`` and the tests use
stand-in tools. Rule 21: tools only read.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from soundspy.llm.base import ToolCall

log = logging.getLogger(__name__)

TYPES: dict[str, Any] = {"string": str, "integer": int, "number": (int, float),
                         "boolean": bool, "array": list, "object": dict}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str  # for the model: when to use it
    parameters: dict[str, Any]  # JSON Schema of an object
    run: Callable[..., Any]  # called with the arguments by name; returns text or JSON data

    def described(self) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters}}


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


@dataclass(frozen=True)
class ToolResult:
    call: ToolCall
    text: str  # what the model gets to read
    ok: bool
    seconds: float

    def record(self) -> dict[str, Any]:
        """For the stored turn."""
        return {"name": self.call.name, "arguments": self.call.arguments, "ok": self.ok,
                "result": self.text, "seconds": round(self.seconds, 3)}


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def __len__(self) -> int:
        return len(self._tools)

    def described(self) -> list[dict[str, Any]]:
        return [tool.described() for tool in self._tools.values()]

    def execute(self, call: ToolCall) -> ToolResult:
        """Never raises: a problem becomes the text the model reads."""
        started = time.perf_counter()
        tool = self._tools.get(call.name)
        ok = False
        if tool is None:
            text = (f"Error: there is no tool {call.name!r}. Tools: "
                    f"{', '.join(self._tools) or 'none'}.")
        elif (problem := argument_error(tool, call.arguments)) is not None:
            text = f"Error: {problem}."
        else:
            try:
                result = tool.run(**call.arguments)
                text = result if isinstance(result, str) else json.dumps(result,
                                                                         ensure_ascii=False)
                ok = True
            except Exception as exc:  # noqa: BLE001 - the model is told, the answer goes on
                log.exception("tool %s failed", call.name)
                text = f"Error: the tool failed ({type(exc).__name__}: {exc})."
        return ToolResult(call, text, ok, time.perf_counter() - started)
