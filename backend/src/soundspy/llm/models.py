"""Installing, loading and freeing the configured language model (step 10).

**Text only.** Several small models in Ollama's library also understand pictures. Their image part
is a second file that Ollama loads with the model: 0.7-0.9 GB of a 4 GB card, for something the
assistant never does. For models marked ``text_only`` in ``configs/llm/default.yaml``,
``soundspy llm pull`` therefore registers a second name in Ollama that consists of the **same**
weight file (nothing is copied) without the image part.

**Where.** Ollama decides where models are stored (environment variable ``OLLAMA_MODELS``), not
Sound Spy. They belong on D: (rule 18); :func:`status` compares the real place with
``paths.ollama`` and :func:`advice` gives the commands.

**Memory.** ``load`` is the last step when the assistant's models are prepared, ``unload`` the first
when Sound Focus's are (``engine/preload.py``). Ollama's model server keeps the questions it has
answered in the computer's normal memory, up to 8 GB (step 13: measured, 0.3 GB per long question;
on a computer with 16 GB that is all that is free). Its setting ``LLAMA_ARG_CACHE_RAM=0`` switches
that off without any loss of speed; it belongs to the user's environment like ``OLLAMA_MODELS``, so
``soundspy doctor`` asks for it (:func:`keeps_old_questions`). Without it :func:`load_again` frees
the memory when it exceeds ``max_ram_gb``.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from soundspy.config import AppConfig, LlmModel
from soundspy.engine.resources import ollama_memory_mb
from soundspy.llm.base import FAILED, MISSING, LLMError, Message
from soundspy.llm.ollama import OllamaClient

log = logging.getLogger(__name__)

CACHE_SETTING = "LLAMA_ARG_CACHE_RAM"  # read by the llama-server inside Ollama
RESTART = "quit Ollama (its icon next to the clock > Quit) and start it from the Start menu"
FULL = 0.999  # below this share on the graphics card the processor has to help


def make_client(config: AppConfig, model: str | None = None) -> OllamaClient:
    return OllamaClient(config.llm, model)


# --- installing ---------------------------------------------------------------------------------


def _digests(client: OllamaClient, name: str) -> dict[str, Path]:
    return {re.search(r"([0-9a-f]{64})$", str(p)).group(1): p for p in client.files(name)}


def ensure_model(config: AppConfig, model: str | None = None, *,
                 progress: Callable[[str, float | None], None] = lambda what, share: None
                 ) -> LlmModel:
    """Download the model if it is missing, check that its weights are the evaluated ones, and
    register the text-only name."""
    client = make_client(config, model)
    spec = client.spec
    if client.is_installed(spec.name) and spec.weights in _digests(client, spec.name):
        return spec
    if not client.is_installed(spec.source):
        client.pull(spec.source, progress)
    files = _digests(client, spec.source)
    if spec.weights not in files:
        raise LLMError(FAILED, f"{spec.source} in Ollama's library is not the version this "
                               f"project was evaluated with (expected weights "
                               f"{spec.weights[:12]}..., found "
                               f"{', '.join(f[:12] for f in files) or 'none'}).")
    if spec.text_only:
        progress("registering the text-only version", None)
        shown = client.show(spec.source)
        keep = {k: shown[k] for k in ("renderer", "parser", "template", "license") if shown.get(k)}
        client.create(spec.name, {"files": {"model.gguf": f"sha256:{spec.weights}"}, **keep})
    return spec


# --- memory -------------------------------------------------------------------------------------


def load_model(config: AppConfig) -> dict[str, Any]:
    """Load the model and let it read the system prompt once: the first question then only costs
    its own words. Raises :class:`LLMError`."""
    client = make_client(config)
    client.load()
    for _ in client.chat([Message("system", config.llm.system_prompt), Message("user", "Hi")],
                         options={"num_predict": 1}):
        pass
    info = client.loaded() or {}
    share = gpu_share(info)
    if share is not None and share < FULL:
        log.warning("the language model %s is only %.0f %% on the graphics card: answers will "
                    "be slow", client.name, 100 * share)
    return info


def unload_model(config: AppConfig) -> bool:
    return make_client(config).unload()


def load_again(config: AppConfig, wanted: Callable[[], bool] = lambda: True) -> bool:
    """Free everything Ollama remembers of old questions, if that is more than ``max_ram_gb``.
    ``wanted``: is the model still needed after it was freed? False: nothing was done."""
    used = ollama_memory_mb()
    if used <= 1024 * config.llm.max_ram_gb or not unload_model(config):
        return False
    log.info("Ollama used %.1f GB of memory: the language model is loaded again", used / 1024)
    if wanted():
        load_model(config)
    return True


def gpu_share(info: dict[str, Any] | None) -> float | None:
    """Which part of a loaded model is on the graphics card (``ollama ps``: 100% GPU = 1.0)."""
    if not info or not info.get("size"):
        return None
    return float(info.get("size_vram", 0)) / float(info["size"])


# --- what is the matter? ------------------------------------------------------------------------


@dataclass(frozen=True)
class LlmStatus:
    state: str  # ready | not_running | missing | timeout | failed
    message: str  # for the user; empty when ready
    version: str | None = None
    files: tuple[Path, ...] = ()
    loaded: dict[str, Any] | None = None


def status(config: AppConfig) -> LlmStatus:
    """Is Ollama running, is the model there (both answered within a few milliseconds)?"""
    client = make_client(config)
    version = None
    try:
        version = client.version()
        if not client.is_installed():
            return LlmStatus(MISSING, str(client._error(404, b"")), version)
        return LlmStatus("ready", "", version, tuple(client.files()), client.loaded())
    except LLMError as exc:
        return LlmStatus(exc.code, str(exc), version)


def on_configured_drive(config: AppConfig, files: tuple[Path, ...]) -> bool:
    folder = Path(config.paths["ollama"])
    return all(Path(f).is_relative_to(folder) for f in files)


def user_setting(name: str) -> str | None:
    """An environment variable of the user as Windows stores it now (a console opened before it was
    set does not know it yet); elsewhere this process's environment."""
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                return str(winreg.QueryValueEx(key, name)[0]) or None
        except OSError:
            return os.environ.get(name) or None
    return os.environ.get(name) or None


def folder_setting() -> str | None:
    return user_setting("OLLAMA_MODELS")


def keeps_old_questions() -> bool:
    """Is Ollama's memory for old questions left at its 8 GB?"""
    try:
        return not 0 <= int(user_setting(CACHE_SETTING) or -1) <= 1024  # in MB; -1: no limit
    except ValueError:
        return True


def cache_commands() -> list[str]:
    return [f"  [Environment]::SetEnvironmentVariable('{CACHE_SETTING}', '0', 'User')",
            f"  then {RESTART}"]


def folder_commands(config: AppConfig) -> list[str]:
    """How to make Ollama keep its models in ``paths.ollama``."""
    wanted = Path(config.paths["ollama"])
    now = folder_setting()
    if now is not None and Path(now) == wanted:
        return [f"  OLLAMA_MODELS is already set to {wanted}. If Ollama was running before "
                f"that: {RESTART}"]
    folder = str(wanted).replace("/", "\\")
    return [f"  [Environment]::SetEnvironmentVariable('OLLAMA_MODELS', '{folder}', 'User')",
            f"  then {RESTART}"]


def command(arguments: str) -> str:
    """``soundspy <arguments>`` as it works in the user's PowerShell: started by ``start.ps1``, the
    program is not on the search path."""
    if shutil.which("soundspy"):
        return f"soundspy {arguments}"
    return f'& "{Path(sys.executable).with_name("soundspy.exe")}" {arguments}'


def advice(config: AppConfig, found: LlmStatus) -> list[str]:
    """What to do, as lines with the exact PowerShell commands (nothing: all is well)."""
    if found.state == "ready":
        if on_configured_drive(config, found.files):
            return []
        return [f"Ollama keeps the language model in {found.files[0].parent}, not in "
                f"{Path(config.paths['ollama'])}. To change that:",
                *folder_commands(config), f"  then: {command('llm pull')}"]
    if found.state == MISSING:
        title = config.llm.models[config.llm.model].title
        return [f"Ollama does not find the language model ({title}). In PowerShell:",
                *folder_commands(config),
                f"  then: {command('llm pull')}   (downloads it only if it is not there)"]
    return [found.message.replace(", then ask again", ""),
            "  (until then the assistant writes questions down but cannot answer them)"]
