"""The language model client and its installation (step 10), against ``tests/fake_ollama.py``:
streaming, stopping, time limits, every way Ollama can be absent or fail, the configuration."""

from __future__ import annotations

import dataclasses
import threading
import time
from pathlib import Path

import pytest
import yaml

from soundspy.config import BACKEND_DIR, ConfigError, load_config, load_llm_config, override
from soundspy.llm import models
from soundspy.llm.base import (
    FAILED,
    MISSING,
    NOT_RUNNING,
    TIMEOUT,
    ChatDone,
    LLMError,
    Message,
    TextDelta,
    ToolCall,
)
from soundspy.llm.ollama import OllamaClient

QUESTION = [Message("system", "Be brief."), Message("user", "What is a GPU?")]


@pytest.fixture
def server(fake_ollama):
    return fake_ollama


@pytest.fixture
def cfg(config, server):
    return server.use(config)


# --- chat ---------------------------------------------------------------------------------------


def test_an_answer_arrives_piece_by_piece(cfg, server) -> None:
    server.replies = [server.Reply("A GPU is a chip.", gap_s=0.05)]
    arrived, events = [], []
    for event in OllamaClient(cfg.llm).chat(QUESTION):
        events.append(event)
        arrived.append(time.perf_counter())
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "A GPU is a chip."
    done = events[-1]
    assert isinstance(done, ChatDone) and done.text == "A GPU is a chip."
    assert done.stats.prompt_tokens == 123 and done.stats.answer_tokens == 5
    assert done.stats.tokens_per_s == pytest.approx(50)
    assert arrived[-1] - arrived[0] > 0.15  # not all at the end

    (body,) = server.chats
    spec = cfg.llm.models[cfg.llm.model]
    assert body["model"] == spec.name and body["stream"] is True and "tools" not in body
    assert body["messages"][1] == {"role": "user", "content": "What is a GPU?"}
    options = body["options"]
    assert options["num_ctx"] == cfg.llm.num_ctx and options["num_gpu"] == cfg.llm.num_gpu
    assert options["num_predict"] == cfg.llm.max_answer_tokens
    assert all(options[k] == v for k, v in spec.options.items())


def test_the_hidden_reasoning_is_off_where_a_model_has_it(config, server) -> None:
    thinking = {m.thinking for m in load_config().llm.models.values()}
    assert thinking == {True, False}
    for key, spec in load_config().llm.models.items():
        cfg = server.use(config, model=key)
        list(OllamaClient(cfg.llm).chat(QUESTION))
        assert server.chats[-1].get("think") == (False if spec.thinking else None)


def test_tools_are_offered_and_calls_come_back(cfg, server) -> None:
    server.replies = [server.Reply(calls=[("get_x", {"item": "gpu"}), ("get_y", {})])]
    described = [{"type": "function", "function": {"name": "get_x"}}]
    events = list(OllamaClient(cfg.llm).chat(QUESTION, described))
    assert events[:2] == [ToolCall("get_x", {"item": "gpu"}), ToolCall("get_y", {})]
    assert events[-1].tool_calls == tuple(events[:2]) and events[-1].text == ""
    assert server.chats[0]["tools"] == described
    list(OllamaClient(cfg.llm).chat([*QUESTION, Message("assistant", "", (events[0],)),
                                     Message("tool", "RTX", tool_name="get_x")]))
    assert server.chats[1]["messages"][2:] == [
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "get_x", "arguments": {"item": "gpu"}}}]},
        {"role": "tool", "content": "RTX", "tool_name": "get_x"}]


@pytest.mark.parametrize("while_", ["reading", "writing"])
def test_stopping_from_another_thread_is_immediate(cfg, server, while_) -> None:
    server.default = (server.Reply("a b c", first_s=2.0) if while_ == "reading"
                      else server.Reply("word " * 200, gap_s=0.05))
    stream = OllamaClient(cfg.llm).chat(QUESTION)
    threading.Timer(0.3, stream.cancel).start()
    started = time.perf_counter()
    events = list(stream)
    assert time.perf_counter() - started < 1.0 and stream.cancelled
    assert not any(isinstance(e, ChatDone) for e in events)
    assert server.cut_off.wait(5)  # the server notices and stops computing
    stream.cancel()  # again: harmless


def test_stopped_before_it_began(cfg, server) -> None:
    stream = OllamaClient(cfg.llm).chat(QUESTION)
    stream.cancel()
    assert list(stream) == [] and server.chats == []


def _error(cfg, **changes) -> LLMError:
    llm = dataclasses.replace(cfg.llm, **changes)
    with pytest.raises(LLMError) as info:
        list(OllamaClient(llm).chat(QUESTION))
    return info.value


def test_every_failure_says_what_to_do(cfg, server) -> None:
    server.default = server.Reply("late", first_s=1.0)
    error = _error(cfg, load_timeout_s=0.2)
    assert error.code == TIMEOUT and "did not answer" in str(error)

    server.default = server.Reply("one two three", gap_s=1.0)
    assert _error(cfg, request_timeout_s=0.2).code == TIMEOUT  # a pause within the answer

    server.default = server.Reply("half an answer", breaks=True)
    assert _error(cfg).code == FAILED

    server.default = server.Reply(error="CUDA out of memory", status=500)
    assert "CUDA out of memory" in str(_error(cfg))
    server.default = server.Reply("so far", error="the runner stopped")
    assert "the runner stopped" in str(_error(cfg))

    server.installed.clear()
    error = _error(cfg)
    assert error.code == MISSING and "soundspy llm pull" in str(error)

    error = _error(cfg, host="http://127.0.0.1:9")  # nobody listens there
    assert error.code == NOT_RUNNING
    assert str(error).startswith("Ollama isn't running. Start it from the Start menu")


# --- loading and freeing ------------------------------------------------------------------------


def test_loading_also_reads_the_instructions_and_unloading_waits(cfg, server) -> None:
    client = OllamaClient(cfg.llm)
    assert client.running() and client.version() == server.version
    assert client.loaded() is None and not client.unload()  # nothing to free
    info = models.load_model(cfg)
    name = cfg.llm.models[cfg.llm.model].name
    assert server.log == [f"load {name}", "warm-up"]
    assert models.gpu_share(info) == 1.0 and client.loaded()["name"] == name
    assert models.unload_model(cfg) and server.loaded is None
    assert models.gpu_share(None) is None


def test_a_model_partly_on_the_processor_is_reported(cfg, server, caplog) -> None:
    server.gpu_share = 0.67
    assert models.gpu_share(models.load_model(cfg)) == pytest.approx(0.67, abs=0.01)
    assert "only 67 % on the graphics card" in caplog.text


def test_freeing_without_ollama_is_no_error(cfg) -> None:
    off = override(cfg, "llm.host", "http://127.0.0.1:9")
    assert models.unload_model(off) is False


# --- installing ---------------------------------------------------------------------------------


def _library(server, spec, sha: str) -> None:
    server.library[spec.source] = {
        "modelfile": f"FROM D:/models/blobs/sha256-{sha}\nFROM D:/models/blobs/sha256-{'b' * 64}\n",
        "template": "{{ .Prompt }}", "parser": "qwen3.5", "license": "Apache"}


@pytest.mark.parametrize("key", ["qwen3.5-4b", "granite4.1-3b"])  # with / without an image part
def test_pull_installs_the_pinned_weights_once(config, server, key) -> None:
    cfg = server.use(config, model=key)
    server.installed.clear()
    spec = cfg.llm.models[key]
    _library(server, spec, spec.weights)
    seen = []
    assert models.ensure_model(cfg, progress=lambda what, share: seen.append(share)) is spec
    assert 0.5 in seen and 1.0 in seen
    expected = [f"pull {spec.source}"] + ([f"create {spec.name}"] if spec.text_only else [])
    assert server.log == expected
    assert [f.name for f in OllamaClient(cfg.llm).files()][0] == f"sha256-{spec.weights}"
    models.ensure_model(cfg)
    assert server.log == expected  # nothing is downloaded twice


def test_other_weights_and_unknown_models_are_refused(config, server) -> None:
    cfg = server.use(config)
    server.installed.clear()
    spec = cfg.llm.models[cfg.llm.model]
    with pytest.raises(LLMError, match="file does not exist"):
        models.ensure_model(cfg)
    _library(server, spec, "c" * 64)
    with pytest.raises(LLMError, match="not the version this project was evaluated with"):
        models.ensure_model(cfg)


# --- what is the matter? ------------------------------------------------------------------------


@pytest.fixture
def setting(monkeypatch):
    """The user's OLLAMA_MODELS, without looking at the real one."""
    value: list[str | None] = [None]
    monkeypatch.setattr(models, "folder_setting", lambda: value[0])
    return value


def test_status_and_advice(cfg, server, setting, monkeypatch) -> None:
    monkeypatch.setattr(models.shutil, "which", lambda name: None)  # as `start.ps1` runs it
    folder = Path(cfg.paths["ollama"])
    spec = cfg.llm.models[cfg.llm.model]
    server.install(spec.name, spec.weights, folder=folder.as_posix())
    found = models.status(cfg)
    assert found.state == "ready" and found.version == server.version
    assert models.advice(cfg, found) == []

    server.install(spec.name, spec.weights, folder="C:/Users/x/.ollama/models")  # wrong drive
    lines = models.advice(cfg, models.status(cfg))
    command = ("[Environment]::SetEnvironmentVariable('OLLAMA_MODELS', "
               "'D:\\SoundSpyData\\ollama\\models', 'User')")
    assert "not in" in lines[0] and command in "\n".join(lines)

    server.installed.clear()
    found = models.status(cfg)
    assert found.state == MISSING
    assert command in "\n".join(models.advice(cfg, found))
    setting[0] = "D:\\SoundSpyData\\ollama\\models"
    text = "\n".join(models.advice(cfg, found))
    assert "already set" in text and command not in text
    assert "soundspy.exe\" llm pull" in text and "& \"" in text  # not on the search path

    found = models.status(override(cfg, "llm.host", "http://127.0.0.1:9"))
    assert found.state == NOT_RUNNING and found.version is None
    assert "Start it from the Start menu" in models.advice(cfg, found)[0]


def test_the_command_line(cfg, server, setting, monkeypatch, capsys) -> None:
    from soundspy.cli.app_cmd import language_model_notes
    from soundspy.cli.main import main

    spec = cfg.llm.models[cfg.llm.model]
    server.install(spec.name, spec.weights, folder=Path(cfg.paths["ollama"]).as_posix())
    monkeypatch.setattr("soundspy.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(models.shutil, "which", lambda name: name)  # the venv is active
    assert main(["llm", "status"]) == 0
    assert "ready" in capsys.readouterr().out
    server.default = "A chip that draws pictures."
    assert main(["llm", "ask", "What is a GPU?"]) == 0
    assert "A chip that draws pictures." in capsys.readouterr().out
    assert main(["llm", "pull", "--model", "nonsense"]) == 1
    assert "unknown model" in capsys.readouterr().err
    assert language_model_notes(cfg) == []
    server.installed.clear()
    assert main(["llm", "status"]) == 1
    assert "soundspy llm pull" in capsys.readouterr().out
    assert any("soundspy llm pull" in line for line in language_model_notes(cfg))
    assert language_model_notes(dataclasses.replace(cfg, llm=None)) == []


# --- configuration ------------------------------------------------------------------------------


def test_the_project_configuration_is_local_and_on_d() -> None:
    config = load_config()
    assert config.llm.host == "http://127.0.0.1:11434"
    assert Path(config.paths["ollama"]).as_posix() == "D:/SoundSpyData/ollama/models"
    assert "Sound Spy" in config.llm.system_prompt
    assert config.llm.num_ctx >= 4096 and config.llm.evaluation.questions.is_file()
    assert len(config.llm.models) >= 3


@pytest.mark.parametrize(("change", "message"), [
    ({"host": "http://example.com:11434"}, "local only"),
    ({"host": "https://127.0.0.1:11434"}, "local only"),
    ({"model": "nonsense"}, "model"),
    ({"max_answer_tokens": 3000}, "half of num_ctx"),
    ({"system_prompt": "missing.md"}, "system_prompt"),
    ({"unknown_key": 1}, "unknown_key"),
    ({"models": {"m": {"title": "M", "name": "m:cloud", "source": "m:cloud", "weights": "a" * 64,
                       "text_only": False, "thinking": False, "license": "x", "options": {}}},
      "model": "m"}, "cloud"),
])
def test_bad_settings_are_refused(tmp_path, change, message) -> None:
    folder = BACKEND_DIR / "configs" / "llm"
    data = yaml.safe_load((folder / "default.yaml").read_text(encoding="utf-8"))
    (tmp_path / "system_prompt.md").write_text("Be brief.", encoding="utf-8")
    path = tmp_path / "default.yaml"
    path.write_text(yaml.safe_dump(data | change), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_llm_config(path)
