"""``get_system_info``: facts about this computer and Sound Spy, read at the moment of the question
(step 11). It only asks; nothing here can change anything (rule 21).

| category | reported | source |
|---|---|---|
| gpu | name, memory, driver, newest CUDA version it supports, load, temperature | NVML |
| cpu | name, cores, threads, clock, load | registry, psutil |
| memory / disks | total, used, free | psutil |
| os | Windows edition, version, build; running since; date and time | registry, clock |
| battery | percent, plugged in, time left | psutil |
| network | connected or not, adapters with their link speed | psutil |
| audio | microphone in use (device profile), microphones, speakers | ``io/devices.py`` |
| soundspy | version, mode, models in use, session | the running session |
| software | Python, PyTorch and its CUDA, Ollama, faster-whisper | package data, Ollama |

**Never reported:** IP and MAC addresses, the name of the wireless network, of the computer, of the
account, of drives (volume labels), serial numbers. They are not needed for the questions, the
conversation is stored, and what the tool does not say cannot reach a web search either.

Sizes are in GB as Windows shows them (1 GB = 1024 x 1024 x 1024 bytes), so that the answer is the
same as in the Explorer. A category that cannot be read says so; the others still work.
"""

from __future__ import annotations

import importlib.metadata
import logging
import math
import platform
import re
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

from soundspy import __version__
from soundspy.assistant.tools.base import Source, Step, Tool, ToolContext, ToolResult
from soundspy.assistant.tools.privacy import hide_addresses, hide_names
from soundspy.config import AppConfig

log = logging.getLogger(__name__)

CATEGORIES = ("gpu", "cpu", "memory", "disks", "os", "battery", "network", "audio", "soundspy",
              "software")
TITLES = {"gpu": "graphics card", "cpu": "processor", "memory": "memory", "disks": "drives",
          "os": "Windows", "battery": "battery", "network": "network", "audio": "audio devices",
          "soundspy": "Sound Spy", "software": "installed software", "all": "summary"}
GIB = 2**30
# adapters that other programs create; they say nothing about the connection
VIRTUAL = re.compile(r"loopback|^vethernet|virtual|vmware|hyper-v|wsl|docker|"
                     r"^local area connection\*|^lo$|^veth|^br-", re.IGNORECASE)

Facts = tuple[str, tuple[str, ...], tuple[str, ...]]  # text, shareable parts, device names


def gb(size: float) -> str:
    return f"{size / GIB:.1f} GB" if size < 100 * GIB else f"{size / GIB:.0f} GB"


def duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    days, hours, minutes = minutes // 1440, minutes // 60 % 24, minutes % 60
    parts = [f"{n} {name}{'' if n == 1 else 's'}" for n, name in
             ((days, "day"), (hours, "hour"), (minutes, "minute")) if n]
    return " ".join(parts[:2]) or "less than a minute"


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _registry(path: str, *names: str) -> dict[str, Any]:
    """Values below HKEY_LOCAL_MACHINE, opened for reading only; missing ones are left out."""
    if sys.platform != "win32":
        return {}
    import winreg

    out: dict[str, Any] = {}
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path, 0, winreg.KEY_READ) as key:
            for name in names:
                try:
                    out[name] = winreg.QueryValueEx(key, name)[0]
                except OSError:
                    continue
    except OSError:
        return {}
    return out


# --- one function per category ------------------------------------------------------------------


def gpu() -> Facts:
    import pynvml

    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return "No NVIDIA graphics card was found, or its driver does not answer.", (), ()
    try:
        driver = str(pynvml.nvmlSystemGetDriverVersion())
        cuda = int(pynvml.nvmlSystemGetCudaDriverVersion_v2())
        lines, names = [], []
        for index in range(pynvml.nvmlDeviceGetCount()):
            card = pynvml.nvmlDeviceGetHandleByIndex(index)
            name, memory = str(pynvml.nvmlDeviceGetName(card)), pynvml.nvmlDeviceGetMemoryInfo(card)
            names += [name, gb(memory.total)]
            lines += [f"Graphics card (GPU): {name}",
                      f"Graphics memory (VRAM): {gb(memory.total)} total, {gb(memory.used)} used, "
                      f"{gb(memory.free)} free"]
            state = []
            try:
                state.append(f"load {pynvml.nvmlDeviceGetUtilizationRates(card).gpu} %")
                state.append(f"temperature "
                             f"{pynvml.nvmlDeviceGetTemperature(card, pynvml.NVML_TEMPERATURE_GPU)}"
                             " °C")
            except pynvml.NVMLError:
                pass  # not every card reports them
            if state:
                lines.append("Now: " + ", ".join(state))
        lines.append(f"Driver version: {driver} (supports CUDA up to {cuda // 1000}."
                     f"{cuda % 1000 // 10})")
        return "\n".join(lines), (*names, driver), ()
    finally:
        pynvml.nvmlShutdown()


def cpu() -> Facts:
    import psutil

    name = _registry(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                     "ProcessorNameString").get("ProcessorNameString") or platform.processor()
    name = " ".join(re.sub(r"\((?:R|TM)\)", "", str(name)).split())
    lines = [f"Processor (CPU): {name}",
             f"Cores: {psutil.cpu_count(logical=False)}, threads: {psutil.cpu_count()}"]
    frequency = psutil.cpu_freq()
    if frequency is not None:
        text = f"Clock now: {frequency.current / 1000:.1f} GHz"
        if frequency.max:
            text += f" (base clock {frequency.max / 1000:.1f} GHz)"
        lines.append(text)
    lines.append(f"Load: {psutil.cpu_percent(interval=0.2):.0f} %")
    return "\n".join(lines), (name,), ()


def memory() -> Facts:
    import psutil

    m = psutil.virtual_memory()
    # a small part belongs to the hardware and is not counted: 15.7 of 16 GB
    installed = 2 * math.ceil(m.total / GIB / 2)
    size = (f"{installed} GB installed, {gb(m.total)} usable"
            if 0 < installed - m.total / GIB < 1 else f"{gb(m.total)} in total")
    return (f"Memory (RAM): {size}\nUsed: {gb(m.total - m.available)} "
            f"({m.percent:.0f} %), available: {gb(m.available)}", (f"{installed} GB",), ())


def disks() -> Facts:
    import psutil

    lines, free = [], 0
    for part in psutil.disk_partitions(all=False):
        if "cdrom" in part.opts or not part.fstype:
            continue
        try:
            usage = psutil.disk_usage(part.mountpoint)
        except OSError:
            continue  # an empty card reader
        kind = "removable drive" if "removable" in part.opts else "drive"
        letter = part.mountpoint.rstrip(chr(92) + "/") or "/"  # "C:", on Linux "/"
        lines.append(f"{kind.capitalize()} {letter.rstrip(':')}: {gb(usage.free)} free "
                     f"of {gb(usage.total)} ({usage.percent:.0f} % used)")
        free += usage.free
    if len(lines) > 1:
        lines.append(f"Free on all drives together: {gb(free)}")
    return "\n".join(lines) or "No drives could be read.", (), ()


def operating_system(now: datetime | None = None) -> Facts:
    import psutil

    now = now or datetime.now()
    v = _registry(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion", "DisplayVersion",
                  "CurrentBuildNumber", "UBR", "EditionID")
    if v.get("CurrentBuildNumber"):
        build = int(v["CurrentBuildNumber"])
        # the registry still calls Windows 11 "Windows 10"; the build number tells them apart
        edition = {"Professional": "Pro", "Core": "Home"}.get(str(v.get("EditionID")),
                                                              str(v.get("EditionID") or ""))
        name = f"Windows {11 if build >= 22000 else 10} {edition}".strip()
        version = str(v.get("DisplayVersion") or "")
        line = f"Operating system: {name}, version {version or 'unknown'}, build {build}"
        line += f".{v['UBR']}" if v.get("UBR") else ""
        shareable = (name, version, str(build))
    else:
        name = f"{platform.system()} {platform.release()}"
        line, shareable = f"Operating system: {name}", (name,)
    up = now.timestamp() - psutil.boot_time()
    today = f"{now:%A}, {now.day} {now:%B %Y}"
    return (f"{line}\nRunning since: {duration(up)} ago\n"
            f"Local date and time: {today}, {now:%H:%M}", (*shareable, today), ())


def battery() -> Facts:
    import psutil

    b = psutil.sensors_battery()
    if b is None:
        return "This computer has no battery.", (), ()
    lines = [f"Battery: {b.percent:.0f} %",
             "Power: plugged in" if b.power_plugged else "Power: running on battery"]
    if not b.power_plugged and b.secsleft and b.secsleft > 0:
        lines.append(f"Time left: about {duration(b.secsleft)}")
    return "\n".join(lines), (), ()


def network() -> Facts:
    import psutil

    adapters = {n: s for n, s in psutil.net_if_stats().items() if not VIRTUAL.search(n)}
    lines = []
    for name, stats in adapters.items():
        speed = f", link speed {stats.speed} Mbit/s" if stats.isup and stats.speed else ""
        state = "connected" + speed if stats.isup else "not connected"
        lines.append(f"{hide_names(name)}: {state}")
    connected = any(s.isup for s in adapters.values())
    return "\n".join([f"Connected to a network: {'yes' if connected else 'no'}", *lines]), (), ()


def audio(config: AppConfig) -> Facts:
    from soundspy.io.devices import (
        DeviceResolutionError,
        list_input_devices,
        list_output_devices,
        resolve_input,
    )

    def names(devices: list[Any]) -> list[str]:
        # Windows lists every device once per audio system; one of them is enough
        best = [d for d in devices if "wasapi" in d.hostapi.casefold()] or devices
        return list(dict.fromkeys(hide_names(d.name) for d in best))

    profile = config.device_profile
    try:
        used = hide_names(resolve_input(profile).device.name)
        first = f"Microphone in use: {used} (device profile {profile.name!r})"
    except DeviceResolutionError:
        used, first = "", f"The microphone of the device profile {profile.name!r} was not found"
    inputs, outputs = names(list_input_devices()), names(list_output_devices())
    return (f"{first}\nMicrophones: {'; '.join(inputs) or 'none'}\n"
            f"Speakers and headphones: {'; '.join(outputs) or 'none'}", (),
            tuple(d for d in (*inputs, *outputs) if d))


def software(config: AppConfig) -> Facts:
    lines = [f"Python {platform.python_version()}"]
    torch = _version("torch")
    if torch:
        version, _, build = torch.partition("+")
        cuda = re.fullmatch(r"cu(\d+)(\d)", build)
        lines.append(f"PyTorch {version}" + (f" with CUDA {cuda[1]}.{cuda[2]}" if cuda else ""))
    if config.llm is not None:
        from soundspy.llm.base import LLMError
        from soundspy.llm.models import make_client

        try:
            lines.append(f"Ollama {make_client(config).version()}")
        except LLMError:
            lines.append("Ollama: not running")
    for title, package in (("faster-whisper", "faster-whisper"), ("CTranslate2", "ctranslate2"),
                           ("ONNX Runtime", "onnxruntime")):
        if version := _version(package):
            lines.append(f"{title} {version}")
    return "\n".join(lines), tuple(lines), ()


# --- the tool -----------------------------------------------------------------------------------


class SystemInfo(Tool):
    name = "get_system_info"
    description = (
        "Read a fact about this laptop or about Sound Spy as it is right now. Use it for every "
        "question about this computer's hardware, free space, battery, Windows, date and time, "
        "network, microphone, or the models Sound Spy is using.")
    parameters = {"type": "object", "required": ["category"], "properties": {"category": {
        "type": "string", "enum": [*CATEGORIES, "all"],
        "description": "gpu: graphics card and its memory; cpu: processor; memory: RAM; disks: "
                       "drives and free space; os: Windows version, uptime, date and time; "
                       "battery; network: connection; audio: microphones and speakers; soundspy: "
                       "this program and its AI models; software: versions of Python, PyTorch, "
                       "Ollama; all: a summary"}}}
    read_only = True

    def __init__(self, config: AppConfig,
                 app_state: Callable[[], dict[str, Any]] = dict) -> None:
        """``app_state``: what the running session knows about itself (label -> value)."""
        self._config, self._app_state = config, app_state
        self.timeout_s = config.tools.system.timeout_s
        self._cache: dict[str, tuple[float, Facts]] = {}
        self._lock = threading.Lock()

    def prepare(self) -> None:
        self.read("gpu")  # the first contact with the graphics driver takes about a second

    def _soundspy(self) -> Facts:
        lines = [f"Sound Spy version {__version__}"]
        lines += [f"{label}: {value}" for label, value in self._app_state().items()]
        return "\n".join(lines), tuple(lines), ()

    def read(self, category: str) -> Facts:
        """One category; read again after ``system.cache_s`` seconds."""
        now = time.monotonic()
        with self._lock:
            stored = self._cache.get(category)
        if stored is not None and now - stored[0] < self._config.tools.system.cache_s:
            return stored[1]
        readers: dict[str, Callable[[], Facts]] = {
            "gpu": gpu, "cpu": cpu, "memory": memory, "disks": disks, "os": operating_system,
            "battery": battery, "network": network, "audio": lambda: audio(self._config),
            "soundspy": self._soundspy, "software": lambda: software(self._config)}
        try:
            text, shareable, devices = readers[category]()
        except Exception as exc:  # noqa: BLE001 - one unreadable sensor must not hide the others
            log.warning("reading %s failed: %s", category, exc)
            return f"The {TITLES[category]} could not be read.", (), ()
        facts = (hide_addresses(text), shareable, devices)
        with self._lock:
            self._cache[category] = (now, facts)
        return facts

    def run(self, args: dict[str, Any], context: ToolContext) -> ToolResult:
        category = args["category"]
        title = TITLES[category]
        started = time.perf_counter()
        text = f"Checking system info ({title if category != 'gpu' else 'GPU'})"
        context.on_step(Step("system", "system", f"{text}…"))
        parts = [self.read(c) for c in (CATEGORIES if category == "all" else (category,))]
        content = "\n".join(p[0] for p in parts)
        context.on_step(Step("system", "system", text, "done",
                             round(time.perf_counter() - started, 3)))
        return ToolResult(content, f"Read from this computer: {title}",
                          (Source(1, "This computer", "", "", text=content),),
                          shareable=tuple(s for p in parts for s in p[1]),
                          devices=tuple(d for p in parts for d in p[2]),
                          details={"category": category})
