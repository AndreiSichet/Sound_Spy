"""The assistant's read-only tools (step 11): what this computer can say about itself
(``system_info.py``) and the web search with sources (``web.py``)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from soundspy.assistant.tools.base import (
    FunctionTool,
    Source,
    Step,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    argument_error,
)
from soundspy.config import AppConfig

__all__ = ["FunctionTool", "Source", "Step", "Tool", "ToolContext", "ToolRegistry", "ToolResult",
           "argument_error", "build_tools", "results_tokens"]

OVERHEAD_TOKENS = 500  # labels of the sources, instructions, a look at this computer before


def results_tokens(config: AppConfig) -> int:
    """Room the tools' results need in the language model's context."""
    if config.tools is None:
        return 0
    return OVERHEAD_TOKENS + (config.tools.web.max_context_tokens
                              if config.tools.web.providers else 0)


def build_tools(config: AppConfig, app_state: Callable[[], dict[str, Any]] = dict) -> ToolRegistry:
    """The assistant's tools (none when ``config.tools`` is None). ``app_state``: see
    :class:`~soundspy.assistant.tools.system_info.SystemInfo`."""
    if config.tools is None:
        return ToolRegistry()
    from soundspy.assistant.tools.system_info import SystemInfo
    from soundspy.assistant.tools.web import WebSearch

    tools: list[Tool] = [SystemInfo(config, app_state)]
    if config.tools.web.providers:
        tools.append(WebSearch(config))
    return ToolRegistry(tools)
