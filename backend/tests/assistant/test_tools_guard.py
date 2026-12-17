"""Rule 21: the assistant's tools only read. A tool declares it (the registry insists), and this
test reads the source code behind the promise: nothing in ``assistant/tools`` may start a program,
write or delete a file, change a setting or a running process. The only file that may write is
``cache.py``, and it may do nothing else.

It cannot prove the absence of every trick. It makes sure that nobody adds such a thing by
accident."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import soundspy.assistant.tools as package
from soundspy.assistant.tools import FunctionTool, ToolRegistry, build_tools

FOLDER = Path(package.__file__).parent
FILES = sorted(FOLDER.glob("**/*.py"))
WRITES = {"cache.py"}

MODULES = {"subprocess", "ctypes", "multiprocessing", "shutil", "pty", "runpy", "cffi", "win32api",
           "win32com", "wmi", "tempfile", "pickle", "marshal", "code", "pip", "sqlite3"}
NAMES = {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint"}
# of os and friends: starting something, or changing files, rights, the environment
CALLS = {"system", "popen", "startfile", "kill", "killpg", "abort", "fork", "putenv", "unsetenv",
         "chmod", "chown", "link", "symlink", "truncate", "import_module", "terminate", "suspend",
         "resume", "send_signal", "rlimit", "ionice", "cpu_affinity", "CDLL", "WinDLL"}
WRITING = {"write", "writelines", "write_text", "write_bytes", "mkdir", "makedirs", "unlink",
           "remove", "rmdir", "removedirs", "rename", "renames", "replace", "touch", "open",
           "utime"}
# whole prefixes of the libraries that could also change something
ONLY = {"pynvml": ("nvmlInit", "nvmlShutdown", "nvmlSystemGet", "nvmlDeviceGet", "NVML"),
        "winreg": ("OpenKey", "QueryValueEx", "HKEY_LOCAL_MACHINE", "KEY_READ"),
        "psutil": ("cpu_count", "cpu_freq", "cpu_percent", "virtual_memory", "disk_partitions",
                   "disk_usage", "boot_time", "sensors_battery", "net_if_stats")}


def problems(source: str, name: str = "module.py") -> list[str]:
    """What in a piece of code breaks the rule."""
    found = []
    for node in ast.walk(ast.parse(source)):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            found += [f"{line}: import {a.name}" for a in node.names
                      if a.name.split(".")[0] in MODULES]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in MODULES:
                found.append(f"{line}: from {node.module} import")
            elif node.module in ("os", *ONLY):
                found.append(f"{line}: from {node.module} import (use {node.module}.name)")
        elif isinstance(node, ast.Call):
            called = node.func
            if isinstance(called, ast.Name) and called.id in NAMES:
                found.append(f"{line}: {called.id}()")
            elif isinstance(called, ast.Attribute):
                attribute = called.attr
                if ast.unparse(called) == "platform.system":  # the name of the system
                    continue
                if attribute in CALLS or attribute.startswith(("spawn", "exec")):
                    found.append(f"{line}: .{attribute}()")
                # str.replace(old, new) is not a file operation, os.replace and Path.replace are
                text = attribute == "replace" and len(node.args) == 2 and not (
                    isinstance(called.value, ast.Name) and called.value.id in ("os", "shutil"))
                text = text or (isinstance(called.value, ast.Name)
                                and called.value.id == "dataclasses")
                if attribute in WRITING and not text and name not in WRITES:
                    found.append(f"{line}: .{attribute}()")
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                and node.value.id in ONLY and not node.attr.startswith(ONLY[node.value.id]) \
                and node.attr not in ("Error",):
            found.append(f"{line}: {node.value.id}.{node.attr}")
    return found


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_the_tools_cannot_change_anything(path: Path) -> None:
    assert problems(path.read_text(encoding="utf-8"), path.name) == []


def test_the_guard_sees_the_package() -> None:
    assert {"base.py", "system_info.py", "web.py", "fetch.py",
            "cache.py"} <= {p.name for p in FILES}


@pytest.mark.parametrize("bad", [
    "import subprocess", "from subprocess import run", "import ctypes", "import ctypes.wintypes",
    "from os import system", "import os\nos.system('dir')", "import os\nos.popen('dir')",
    "import os\nos.startfile('x')", "import os\nos.execv('x', [])", "import os\nos.spawnl(0, 'x')",
    "open('x', 'w')", "path.write_text('x')", "path.open('w')", "import os\nos.replace(a, b)",
    "path.replace(other)", "path.unlink()", "import os\nos.remove(x)", "path.mkdir()",
    "eval(text)", "exec(text)", "__import__('os')", "import importlib\nimportlib.import_module(x)",
    "import winreg\nwinreg.SetValueEx(k, 'a', 0, 1, 'b')", "process.terminate()",
    "import pynvml\npynvml.nvmlDeviceSetPowerManagementLimit(h, 1)",
    "import psutil\npsutil.process_iter()", "import psutil\npsutil.net_if_addrs()"])
def test_the_guard_finds_what_is_forbidden(bad: str) -> None:
    assert problems(bad)


def test_only_the_cache_may_write() -> None:
    code = "folder.mkdir()\npart.write_text('x')\nimport os\nos.replace(a, b)"
    assert problems(code, "cache.py") == [] and len(problems(code, "web.py")) == 3
    assert problems("import os\nos.system('dir')", "cache.py")  # but not start a program


def test_a_tool_has_to_say_that_it_only_reads() -> None:
    def tool(**kw) -> FunctionTool:
        return FunctionTool("x", "X.", {"type": "object", "properties": {}}, lambda: "", **kw)

    assert "x" in ToolRegistry([tool()])
    for value in (False, None, "yes", 1):
        with pytest.raises(ValueError, match="read_only"):
            ToolRegistry([tool(read_only=value)])


def test_the_assistants_tools(config, tools_config) -> None:
    import dataclasses

    assert len(build_tools(config)) == 0  # tools = None: none
    registry = build_tools(tools_config)
    assert [t["function"]["name"] for t in registry.described()] == ["get_system_info",
                                                                     "web_search"]
    offline = dataclasses.replace(tools_config.tools, web=dataclasses.replace(
        tools_config.tools.web, providers=()))
    assert "web_search" not in build_tools(dataclasses.replace(tools_config, tools=offline))
