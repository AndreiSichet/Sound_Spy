"""The voice's settings and files (step 12): pinned, checked, outside the repository, and a clear
message when they are missing. Nothing is downloaded."""

from __future__ import annotations

import dataclasses
import zipfile

import numpy as np
import pytest
import yaml

from soundspy.config import ConfigError, load_config, load_tts_config
from soundspy.tts import models, speech
from soundspy.tts.base import TtsUnavailable
from soundspy.tts.kokoro import load_synthesizer as REAL_LOAD  # the fixture replaces it


def test_the_settings_of_the_project(configs_dir) -> None:
    tts = load_config().tts
    assert tts.speak is False  # the owner's rule: text unless switched on
    assert 2 <= len(tts.voices) <= 3 and tts.voice in tts.voices
    assert tts.guard_ms == 200 and tts.speed_range[0] < 1 < tts.speed_range[1]
    assert all(len(sha) == 64 for sha in (*tts.files.values(), tts.tagger_sha256,
                                          *(v.sha256 for v in tts.voices.values())))
    assert len(tts.revision) == 40  # a fixed commit, not "main"


@pytest.mark.parametrize("change, message", [
    ({"voice": "nobody"}, "voice"),
    ({"speed_range": [2.0, 1.0]}, "speed_range"),
    ({"guard_ms": -1}, "guard_ms"),
    ({"pronunciation": {}}, "pronunciation"),
])
def test_wrong_settings_are_refused(configs_dir, tmp_path, change, message) -> None:
    data = yaml.safe_load((configs_dir / "tts" / "default.yaml").read_text("utf-8"))
    path = tmp_path / "default.yaml"
    path.write_text(yaml.safe_dump({**data, **change}), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_tts_config(path)


def test_missing_files_name_the_command(config, stub_voice, tmp_path) -> None:
    cfg = stub_voice.use(dataclasses.replace(
        config, paths={**config.paths, "model_cache": tmp_path}))
    with pytest.raises(TtsUnavailable, match="soundspy data download tts"):
        models.model_folder(cfg)
    assert "soundspy data download tts" in speech.voice_missing(cfg) or \
        "not installed" in speech.voice_missing(cfg)
    assert "configs/tts" in speech.voice_missing(config)


def test_download_checks_every_file_and_unpacks_only_what_is_needed(config, stub_voice, tmp_path,
                                                                    monkeypatch) -> None:
    from soundspy.data import download

    packages = tmp_path / "packages"
    packages.mkdir()
    for name, inside in (("tagger.whl", "en_core_web_sm/en_core_web_sm-3.8.0/config.cfg"),
                         ("spelling.whl", "g2p_en/checkpoint20.npz")):
        with zipfile.ZipFile(packages / name, "w") as archive:
            archive.writestr(inside, "content")
            archive.writestr("setup.py", "raise SystemExit('must never run')")
    asked = []

    def fake(session, remote, folder, **kwargs):
        asked.append((remote.url, remote.sha256))
        package = next((p for p, word in (("tagger.whl", "en_core_web_sm"), ("spelling.whl", "g2p"))
                        if word in remote.url.lower()), None)
        (folder / remote.name).write_bytes((packages / package).read_bytes() if package
                                           else b"weights")

    monkeypatch.setattr(download, "download_file", fake)
    cfg = stub_voice.use(dataclasses.replace(
        config, paths={**config.paths, "model_cache": tmp_path / "cache"}))
    folder = models.ensure_voice(cfg, progress=False)
    assert models.missing_files(cfg) == [] and folder == tmp_path / "cache" / "tts"
    assert all(url.startswith("https://") and sha for url, sha in asked)
    assert cfg.tts.revision in asked[0][0]
    assert not list(folder.rglob("setup.py")) and not list(folder.rglob("*.whl"))


def test_the_voice_files_are_not_in_the_repository(project_root) -> None:
    folder = models.tts_dir(load_config()).resolve()
    assert project_root.resolve() not in folder.parents


def test_the_download_command(monkeypatch, capsys, tmp_path) -> None:
    from soundspy.cli.main import main

    asked = []
    monkeypatch.setattr(models, "ensure_voice",
                        lambda config, progress=True: asked.append(progress) or tmp_path)
    assert main(["data", "download", "tts", "--no-progress"]) == 0
    assert asked == [False] and str(tmp_path) in capsys.readouterr().out

    def broken(config, progress=True):
        raise TtsUnavailable("the checksum is wrong")

    monkeypatch.setattr(models, "ensure_voice", broken)
    assert main(["data", "download", "tts"]) != 0
    assert "the checksum is wrong" in capsys.readouterr().out


@pytest.fixture
def fake_onnx(config, stub_voice, tmp_path, monkeypatch):
    """The real ``KokoroSynthesizer`` around a network that is none."""
    import sys
    import types

    from soundspy.engine import cpu
    from soundspy.tts import kokoro

    class Options:
        def __init__(self) -> None:
            self.entries = {}

        def add_session_config_entry(self, key, value) -> None:
            self.entries[key] = value

    made, throttled = [], []

    def session(path, options, providers):
        made.append((path, options, providers))
        wave = np.zeros((1, 24000), np.float32)
        wave[0, 8000:16000] = 0.5
        return types.SimpleNamespace(run=lambda out, feed, run: [wave * feed["speed"][0]])

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(
        SessionOptions=Options, InferenceSession=session,
        RunOptions=lambda: types.SimpleNamespace(terminate=False)))
    monkeypatch.setattr(kokoro, "Phonemizer", lambda folder, words: lambda text, british: "abc")
    monkeypatch.setattr(cpu, "full_speed", lambda on: throttled.append(not on) or True)
    monkeypatch.setattr(kokoro, "_LOADED", {})
    tts = load_config().tts
    folder = tmp_path / "voice"
    (folder / "voices").mkdir(parents=True)
    (folder / "tokenizer.json").write_text('{"model": {"vocab": {"a": 1, "b": 2, "c": 3}}}')
    for voice in tts.voices.values():
        np.zeros(510 * 256, np.float32).tofile(folder / voice.file)
    monkeypatch.setattr(models, "model_folder", lambda config: folder)
    return dataclasses.replace(config, tts=tts), made, throttled, kokoro


def test_the_network_keeps_its_memory_and_is_not_slowed_down(fake_onnx) -> None:
    """Every sentence has a new length: without the memory pool a third of the time went into asking
    Windows for memory, which a benchmark with repeated sentences did not show."""
    config, made, throttled, kokoro = fake_onnx
    voice = REAL_LOAD(config)
    assert REAL_LOAD(config) is voice and len(made) == 1  # loaded once
    _, options, providers = made[0]
    assert providers == ["CPUExecutionProvider"]  # the graphics card is full
    assert options.enable_cpu_mem_arena is True and options.enable_mem_pattern is False
    assert options.intra_op_num_threads == config.tts.threads <= 6
    assert options.entries["session.intra_op.allow_spinning"] == "0"
    assert throttled == [False]
    audio = voice.synthesize("Hello.")
    assert audio.sample_rate == 24000 and audio.samples.shape[1] == 1
    assert 0.3 < audio.samples.shape[0] / 24000 < 0.5  # the silence around it is cut off
    assert kokoro.unload_synthesizer() and throttled == [False, True]
    assert not kokoro.unload_synthesizer() and throttled == [False, True]


def test_a_voice_that_computes_nonsense_is_an_error(fake_onnx) -> None:
    config, *_ = fake_onnx
    voice = REAL_LOAD(config)
    with pytest.raises(RuntimeError, match="no sound"):
        voice.synthesize("Hello.", speed=float("nan"))


def test_asking_windows_for_full_speed_never_fails() -> None:
    from soundspy.engine import cpu

    assert cpu.full_speed(True) in (True, False)
    assert cpu.full_speed(False) in (True, False)
