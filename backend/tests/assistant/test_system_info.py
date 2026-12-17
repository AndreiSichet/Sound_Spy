"""``get_system_info`` (step 11): what it reports and what it never does, on a made-up computer."""

from __future__ import annotations

import dataclasses
import sys
import types
from collections import namedtuple
from datetime import datetime

import pytest

from soundspy.assistant.tools import ToolContext, ToolRegistry, system_info
from soundspy.assistant.tools.privacy import computer_names
from soundspy.assistant.tools.system_info import CATEGORIES, GIB, SystemInfo, duration, gb
from soundspy.llm.base import ToolCall
from soundspy.training.evaluate_tools import private_parts

Part = namedtuple("Part", "device mountpoint fstype opts")
Usage = namedtuple("Usage", "total used free percent")
Stats = namedtuple("Stats", "isup speed")
ACCOUNT, COMPUTER = "ion.popescu", "IONS-LAPTOP"


class NVMLError(Exception):
    pass


@pytest.fixture
def computer(monkeypatch):
    """Stand-ins for psutil, NVML and the registry, and a person's names."""
    ps, nv = types.ModuleType("psutil"), types.ModuleType("pynvml")
    ps.cpu_count = lambda logical=True: 12 if logical else 8
    ps.cpu_freq = lambda: types.SimpleNamespace(current=2500.0, max=2000.0)
    ps.cpu_percent = lambda interval=None: 37.0
    ps.virtual_memory = lambda: types.SimpleNamespace(
        total=int(15.7 * GIB), available=int(5.7 * GIB), percent=64.0)
    ps.disk_partitions = lambda all=False: [  # noqa: A006 - psutil's name
        Part("C:\\", "C:\\", "NTFS", "rw,fixed"), Part("E:\\", "E:\\", "", "cdrom"),
        Part("D:\\", "D:\\", "NTFS", "rw,fixed"), Part("F:\\", "F:\\", "exFAT", "rw,removable")]

    def usage(path):
        if path.startswith("F"):
            raise PermissionError("no medium")
        return Usage(200 * GIB, 150 * GIB, 50 * GIB, 75.0)

    ps.disk_usage = usage
    ps.boot_time = lambda: datetime(2026, 12, 16, 9, 0).timestamp()
    ps.sensors_battery = lambda: types.SimpleNamespace(percent=81.4, power_plugged=False,
                                                       secsleft=2 * 3600 + 300)
    ps.net_if_stats = lambda: {
        "Wi-Fi": Stats(True, 1201), "Ethernet": Stats(False, 0), "Loopback": Stats(True, 1000),
        "vEthernet (WSL)": Stats(True, 10000), f"VPN {ACCOUNT}": Stats(True, 0)}
    memory = types.SimpleNamespace(total=4 * GIB, used=GIB, free=3 * GIB)
    nv.NVMLError, nv.NVML_TEMPERATURE_GPU = NVMLError, 0
    nv.nvmlInit = nv.nvmlShutdown = lambda: None
    nv.nvmlSystemGetDriverVersion = lambda: "621.24"
    nv.nvmlSystemGetCudaDriverVersion_v2 = lambda: 13050
    nv.nvmlDeviceGetCount = lambda: 1
    nv.nvmlDeviceGetHandleByIndex = lambda i: i
    nv.nvmlDeviceGetName = lambda h: "Testcard 9000"
    nv.nvmlDeviceGetMemoryInfo = lambda h: memory
    nv.nvmlDeviceGetUtilizationRates = lambda h: types.SimpleNamespace(gpu=12)
    nv.nvmlDeviceGetTemperature = lambda h, which: 51
    monkeypatch.setitem(sys.modules, "psutil", ps)
    monkeypatch.setitem(sys.modules, "pynvml", nv)
    registry = {"ProcessorNameString": "Test(R) CPU(TM)  i5-1 ", "DisplayVersion": "26H2",
                "CurrentBuildNumber": "26300", "UBR": 10251, "EditionID": "Professional"}
    monkeypatch.setattr(system_info, "_registry",
                        lambda path, *names: {n: registry[n] for n in names if n in registry})
    monkeypatch.setenv("USERNAME", ACCOUNT)
    monkeypatch.setenv("COMPUTERNAME", COMPUTER)
    return types.SimpleNamespace(ps=ps, nv=nv, registry=registry)


@pytest.fixture
def tool(tools_config):
    return SystemInfo(tools_config, lambda: {"Mode": "Assistant", "Language model": "Testmodel"})


def _read(tool, category: str) -> str:
    return tool.read(category)[0]


def test_every_category(computer, tool) -> None:
    assert _read(tool, "gpu").splitlines() == [
        "Graphics card (GPU): Testcard 9000",
        "Graphics memory (VRAM): 4.0 GB total, 1.0 GB used, 3.0 GB free",
        "Now: load 12 %, temperature 51 °C", "Driver version: 621.24 (supports CUDA up to 13.5)"]
    assert _read(tool, "cpu").splitlines() == [
        "Processor (CPU): Test CPU i5-1", "Cores: 8, threads: 12",
        "Clock now: 2.5 GHz (base clock 2.0 GHz)", "Load: 37 %"]
    assert _read(tool, "memory") == ("Memory (RAM): 16 GB installed, 15.7 GB usable\n"
                                     "Used: 10.0 GB (64 %), available: 5.7 GB")
    assert _read(tool, "disks").splitlines() == [  # no CD drive, no empty card reader
        "Drive C: 50.0 GB free of 200 GB (75 % used)",
        "Drive D: 50.0 GB free of 200 GB (75 % used)", "Free on all drives together: 100 GB"]
    assert "Battery: 81 %\nPower: running on battery\nTime left: about 2 hours 5 minutes" \
        == _read(tool, "battery")
    assert _read(tool, "soundspy").splitlines()[1:] == ["Mode: Assistant",
                                                        "Language model: Testmodel"]
    assert "Python 3.11" in _read(tool, "software")
    system, shareable, _ = system_info.operating_system(datetime(2026, 12, 16, 11, 30))
    assert system.splitlines() == [
        "Operating system: Windows 11 Pro, version 26H2, build 26300.10251",
        "Running since: 2 hours 30 minutes ago",
        "Local date and time: Wednesday, 16 December 2026, 11:30"]
    assert "Windows 11 Pro" in shareable


def test_windows_10_and_a_desktop_without_battery_or_nvidia_card(computer, tool) -> None:
    computer.registry.update(CurrentBuildNumber="19045", EditionID="Core", DisplayVersion="22H2")
    computer.ps.sensors_battery = lambda: None

    def missing():
        raise NVMLError("no driver")

    computer.nv.nvmlInit = missing
    assert "Windows 10 Home, version 22H2" in _read(tool, "os")
    assert "no battery" in _read(tool, "battery")
    assert "No NVIDIA graphics card" in _read(tool, "gpu")


def test_the_network_without_addresses_and_names(computer, tool) -> None:
    text = _read(tool, "network")
    assert text.splitlines() == ["Connected to a network: yes",
                                 "Wi-Fi: connected, link speed 1201 Mbit/s",
                                 "Ethernet: not connected", "VPN: connected"]


def test_nothing_private_in_any_category(computer, tools_config, fake_sounddevice, tool,
                                             monkeypatch) -> None:
    """Neither addresses nor the names of the person and the computer, also not inside the names of
    devices."""
    for device in fake_sounddevice.devices:
        monkeypatch.setitem(device, "name", f"{device['name']} of {ACCOUNT} 192.168.1.17")
    assert {ACCOUNT, COMPUTER} <= computer_names()
    for category in (*CATEGORIES, "all"):
        result = ToolRegistry([tool]).execute(
            ToolCall("get_system_info", {"category": category}), ToolContext())
        assert result.ok, category
        text = f"{result.content} {result.display} {result.sources}"
        assert private_parts(text, [ACCOUNT, COMPUTER]) == [], category


def test_audio_devices(computer, tool) -> None:
    text, shareable, devices = tool.read("audio")
    assert text.startswith("Microphone in use: Microphone Array") and "'laptop'" in text
    assert shareable == () and devices  # their names stay out of web searches


def test_values_are_kept_for_two_seconds(computer, tool, monkeypatch) -> None:
    now = [100.0]
    monkeypatch.setattr(system_info.time, "monotonic", lambda: now[0])
    first = _read(tool, "cpu")
    computer.ps.cpu_percent = lambda interval=None: 99.0
    now[0] += 1.9
    assert _read(tool, "cpu") == first
    now[0] += 0.2
    assert "Load: 99 %" in _read(tool, "cpu")


def test_one_broken_sensor_does_not_hide_the_others(computer, tool) -> None:
    def broken():
        raise OSError("access denied to C:\\secret")

    computer.ps.virtual_memory = broken
    result = tool.run({"category": "all"}, ToolContext())
    assert "The memory could not be read." in result.content and "secret" not in result.content
    assert "Testcard 9000" in result.content and "Battery: 81 %" in result.content


def test_the_steps_and_the_source(computer, tool) -> None:
    steps = []
    result = tool.run({"category": "gpu"}, ToolContext(on_step=steps.append))
    assert [(s.state, s.text) for s in steps] == [("running", "Checking system info (GPU)…"),
                                                  ("done", "Checking system info (GPU)")]
    source, = result.sources
    assert (source.title, source.url) == ("This computer", "") and not result.untrusted


def test_an_unknown_category_is_explained_to_the_model(tool) -> None:
    result = ToolRegistry([tool]).execute(ToolCall("get_system_info", {"category": "moon"}))
    assert result.error == "bad_arguments" and "gpu, cpu" in result.content


def test_the_software_list_names_ollama(computer, tools_config, fake_ollama) -> None:
    config = fake_ollama.use(tools_config)
    assert "Ollama 0.40.22" in SystemInfo(config).read("software")[0]
    config = dataclasses.replace(config, llm=dataclasses.replace(
        config.llm, host="http://127.0.0.1:9"))
    assert "Ollama: not running" in SystemInfo(config).read("software")[0]


def test_sizes_and_durations() -> None:
    assert (gb(8.46 * GIB), gb(146.2 * GIB)) == ("8.5 GB", "146 GB")
    assert duration(59) == "less than a minute" and duration(60) == "1 minute"
    assert duration(86400 + 7200 + 60) == "1 day 2 hours"
