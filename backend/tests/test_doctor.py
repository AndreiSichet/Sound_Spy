"""The health check and the About data (step 13). No hardware, Ollama, models or internet."""

from __future__ import annotations

import dataclasses
import json
import re
import tomllib
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from soundspy import doctor
from soundspy.about import about, third_party
from soundspy.api.app import create_app
from soundspy.cli.doctor_cmd import report
from soundspy.config import ConfigError, load_config
from soundspy.doctor import ERROR, OK, WARNING, Check

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def nvidia(monkeypatch):
    """A 4 GB card; ``card.used_mb`` can be changed, ``card.missing`` = no driver."""
    import pynvml

    card = types.SimpleNamespace(used_mb=300, total_mb=4096, missing=False)

    def init() -> None:
        if card.missing:
            raise pynvml.NVMLError(pynvml.NVML_ERROR_LIBRARY_NOT_FOUND)

    monkeypatch.setattr(pynvml, "nvmlInit", init)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByIndex", lambda i: i)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetName", lambda h: "NVIDIA Test Card")
    monkeypatch.setattr(pynvml, "nvmlSystemGetDriverVersion", lambda: "600.00")
    monkeypatch.setattr(pynvml, "nvmlDeviceGetMemoryInfo", lambda h: types.SimpleNamespace(
        total=card.total_mb * 2**20, used=card.used_mb * 2**20))
    return card


def _by_id(checks) -> dict[str, Check]:
    return {c.id: c for c in checks}


# --- the checks ---------------------------------------------------------------------------------


def test_the_devices(config, fake_sounddevice) -> None:
    found = doctor.microphone(config)
    assert found.state == OK and "Microphone Array" in found.text
    lost = dataclasses.replace(config, device_profile=dataclasses.replace(
        config.device_profile, device="No Such Microphone"))
    gone = doctor.microphone(lost)
    assert gone.state == ERROR and any("laptop.yaml" in step for step in gone.fix)
    assert doctor.output(config).state == OK
    lost = dataclasses.replace(config, output=dataclasses.replace(config.output, device="None"))
    assert doctor.output(lost).state == WARNING  # Sound Spy still listens


@pytest.mark.parametrize(("off", "state", "fixes"), [(True, OK, 0), (False, WARNING, 2),
                                                     (None, OK, 2)])
def test_windows_enhancements(config, fake_sounddevice, monkeypatch, off, state, fixes) -> None:
    monkeypatch.setattr(doctor, "enhancements_off", lambda name: off)
    found = doctor.enhancements(config)
    assert found.state == state and len(found.fix) == fixes


def test_the_graphics_card(config, nvidia) -> None:
    assert doctor.card(config).state == OK
    nvidia.used_mb = 1500  # a game
    found = doctor.card(config)
    assert found.state == WARNING and "the Assistant needs" in found.text
    nvidia.used_mb = 3600  # Sound Spy itself
    assert doctor.card(config, ours_mb=3550).state == OK
    nvidia.total_mb = 2048
    assert "4 GB" in doctor.card(config).text
    nvidia.missing = True
    assert doctor.card(config).state == WARNING


def test_ollama_and_the_language_model(config, fake_ollama, monkeypatch) -> None:
    from soundspy.llm import models

    setting: list[str | None] = [None]
    monkeypatch.setattr(models, "user_setting", lambda name: setting[0])
    ready = fake_ollama.use(config)
    found = _by_id(doctor.language_model(ready))
    assert found["ollama"].state == OK
    for value, state in ((None, WARNING), ("-1", WARNING), ("8192", WARNING), ("x", WARNING),
                         ("0", OK), ("512", OK)):
        setting[0] = value
        memory = _by_id(doctor.language_model(ready))["ollama_memory"]
        assert memory.state == state, value
        assert state == OK or "LLAMA_ARG_CACHE_RAM" in memory.fix[0]
    fake_ollama.installed.clear()
    missing = _by_id(doctor.language_model(ready))["language_model"]
    assert missing.state == ERROR and any("llm pull" in step for step in missing.fix)
    off = dataclasses.replace(ready, llm=dataclasses.replace(ready.llm,
                                                             host="http://127.0.0.1:9"))
    (stopped,) = doctor.language_model(off)
    assert stopped.id == "ollama" and stopped.state == ERROR and stopped.fix


def test_model_files_are_compared(tmp_path) -> None:
    import hashlib

    (tmp_path / "a.bin").write_bytes(b"weights")
    good = hashlib.sha256(b"weights").hexdigest()

    def check(files, checksums=True) -> Check:
        return doctor._files("x", "X", tmp_path, files, "found", ("get it",), checksums=checksums)

    assert check({"a.bin": good}).state == OK
    damaged = check({"a.bin": "0" * 64})
    assert damaged.state == ERROR and damaged.fix[-1] == "get it" and "Delete" in damaged.fix[0]
    assert check({"a.bin": "0" * 64}, checksums=False).state == OK
    assert "b.bin is missing" in check({"a.bin": good, "b.bin": good}).text
    (tmp_path / "a.bin").write_bytes(b"other weights")  # the remembered sum is not used
    assert check({"a.bin": good}).state == ERROR


def test_an_empty_models_folder_names_every_command(config, tmp_path) -> None:
    real = load_config()
    detection = dataclasses.replace(real.detection, checkpoint=tmp_path / "best.pt")
    empty = dataclasses.replace(real, detection=detection,
                                paths={**real.paths, "model_cache": tmp_path})
    found = _by_id(doctor.model_files(empty, checksums=True))
    for id, what in (("deepfilternet", "data download deepfilternet"),
                     ("whisper", "data download whisper"), ("voice", "data download tts"),
                     ("detection", "train detection")):
        assert found[id].state == (WARNING if id == "voice" else ERROR), id
        assert any(what in step for step in found[id].fix), id
    (tmp_path / "best.pt").write_bytes(b"another model")
    other = _by_id(doctor.model_files(empty, checksums=True))["detection"]
    assert other.state == WARNING and "health.yaml" in other.fix[0]


def test_free_space(config, monkeypatch, tmp_path) -> None:
    free = {"bytes": 50e9}
    monkeypatch.setattr(doctor.disk, "free_bytes", lambda path: free["bytes"])
    assert all(c.state == OK for c in doctor.disks(config))
    free["bytes"] = 3e9
    assert all(c.state == WARNING and c.fix for c in doctor.disks(config))
    free["bytes"] = 0.2e9
    assert all(c.state == ERROR for c in doctor.disks(config))


def test_memory(config, monkeypatch) -> None:
    import psutil

    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(
        available=1 * 2**30, total=16 * 2**30))
    assert doctor.memory(config).state == WARNING
    assert doctor.memory(config, loaded=True).state == OK


def test_one_broken_check_does_not_hide_the_others(config, nvidia, fake_sounddevice, monkeypatch
                                                   ) -> None:
    def broken(config):
        raise RuntimeError("surprise")

    monkeypatch.setattr(doctor, "microphone", broken)
    found = _by_id(doctor.run_checks(config, network=False, checksums=False))
    assert found["microphone"].state == WARNING and "surprise" in found["microphone"].text
    assert {"output", "card", "memory", "disk_1", "page"} <= set(found)
    assert "internet" not in found  # the test configuration has no web search


def test_the_internet(config, monkeypatch) -> None:
    from soundspy.assistant.tools import system_info
    from soundspy.assistant.tools.fetch import LIMIT, OFFLINE, WebError
    from soundspy.assistant.tools.providers import SearchProvider
    from soundspy.assistant.tools.web import WebSearch

    full = dataclasses.replace(config, tools=load_config().tools)
    asked: list[str] = []
    gone: set[str] = set()

    def reachable(self, timeout_s) -> None:
        asked.append(self.title)
        if self.title in gone:
            raise WebError(OFFLINE, "no address")

    known = {"value": None}
    monkeypatch.setattr(SearchProvider, "reachable", reachable)
    monkeypatch.setattr(WebSearch, "last_known", lambda self, title: known["value"])
    monkeypatch.setattr(system_info, "network", lambda: ("Connected to a network: no", (), ()))
    (found,) = doctor.internet(full, network=False)
    assert found.state == WARNING and asked == []  # nothing was sent
    assert [c.state for c in doctor.internet(full)] == [OK, OK] and len(asked) == 2
    known["value"] = {"state": LIMIT, "text": "its free searches were used up"}
    search = _by_id(doctor.internet(full))["search"]
    assert search.state == WARNING and "used up" in search.text and "Wikipedia" in search.fix[0]
    gone |= {"Firecrawl", "Wikipedia"}
    (found,) = doctor.internet(full)
    assert found.state == WARNING and "not reachable" in found.text


def test_wrong_settings_are_found(tmp_path) -> None:
    (tmp_path / "health.yaml").write_text("card: {min_total_mb: 0}", encoding="utf-8")
    with pytest.raises(ConfigError, match="health.yaml"):
        doctor.load_settings(dataclasses.replace(load_config(), configs_dir=tmp_path))


def test_own_card_memory(config) -> None:
    assert doctor.own_card_memory(config, None, 900) == 0  # no language model configured
    assert doctor.own_card_memory(config, "semantic", 2000) == 400
    assert doctor.own_card_memory(config, "assistant", 3600) == 3600


# --- what is printed and served -----------------------------------------------------------------


def test_the_report(capsys) -> None:
    checks = [Check("a", "Microphone", OK, "there", ("not shown",)),
              Check("b", "Ollama", ERROR, "not running", ("start it",)),
              Check("c", "Memory", WARNING, "1 GB")]
    text = report(checks)
    assert "not shown" not in text and "-> start it" in text
    assert text.splitlines()[-1] == "1 error, 1 warning; 1 of 3 checks are OK"
    brief = report(checks, brief=True)
    assert "Microphone" not in brief and "ERROR" in brief
    assert report(checks[:1], brief=True) == "All checks passed."
    assert doctor.worst(checks) == ERROR and doctor.worst(checks[:1]) == OK


def test_the_app_says_first_what_is_missing(app_config, nvidia, fake_sounddevice, monkeypatch,
                                            tmp_path, capsys) -> None:
    """``soundspy app``, and so ``start.ps1``: checked before the server starts, which it does."""
    import uvicorn

    from soundspy.cli.main import main

    monkeypatch.setattr("soundspy.config.load_config", lambda *a, **k: app_config)
    monkeypatch.setattr("soundspy.api.static.frontend_dir", lambda root: tmp_path)
    (tmp_path / "index.html").write_text("page", encoding="utf-8")
    started = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: started.append(capsys.readouterr().out))
    nvidia.used_mb = 2000
    assert main(["app", "--no-browser"]) == 0
    (before,) = started
    assert "WARNING  Graphics card" in before and "Microphone" not in before
    assert before.index("Graphics card") < before.index("http://127.0.0.1:8765/")


def test_the_routes(app_config, nvidia, fake_sounddevice) -> None:
    with TestClient(create_app(app_config)) as client:
        body = client.get("/api/system/check").json()
        assert body["state"] in (OK, WARNING, ERROR) and body["files_verified"] is False
        ids = [c["id"] for c in body["checks"]]
        assert ids[:4] == ["microphone", "enhancements", "output", "card"]
        about_ = client.get("/api/about").json()
        assert about_["version"] == client.get("/api/health").json()["version"]
        assert {"name", "purpose", "license", "version", "url"} == set(about_["python"][0])


# --- licences -----------------------------------------------------------------------------------


def test_every_package_is_listed_with_its_licence() -> None:
    """In the About panel and in chapter 33 of project_insights.md."""
    config = load_config()
    listed = third_party(config)
    project = tomllib.loads((ROOT / "backend" / "pyproject.toml").read_text("utf-8"))["project"]
    extras = project["optional-dependencies"]
    wanted = {re.match(r"[\w.-]+", r)[0].lower() for r in (
        *project["dependencies"], *(r for name, rs in extras.items() if name != "dev"
                                    for r in rs))}
    assert {p["name"] for p in listed["python"]} == wanted
    page = json.loads((ROOT / "frontend" / "package.json").read_text("utf-8"))["dependencies"]
    assert {p["name"] for p in listed["page"]} == set(page)
    text = (ROOT / "project_insights.md").read_text("utf-8")
    chapter = text[text.index("## 33. Third-party code"):text.index("## 34. Quick reference")]
    for group in listed.values():
        for item in group:
            assert item["license"] and item["for"]
            if "{" not in item["name"]:
                assert item["name"].lower() in chapter.lower(), item["name"]


def test_about_names_the_models_in_use(config) -> None:
    full = about(load_config())
    names = [m["name"] for m in full["models"]]
    assert "Whisper small.en" in names and "Qwen3.5 4B" in names and len(names) == 6
    assert all("{" not in m["license"] for m in full["models"])
    few = [m["key"] for m in about(dataclasses.replace(config, llm=None, tts=None))["models"]]
    assert "llm" not in few and "tts" not in few
