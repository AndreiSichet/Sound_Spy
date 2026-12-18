"""``soundspy evaluate voice`` (step 13) with a voice and a recogniser that are not models."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from soundspy.config import override
from soundspy.training import evaluate_asr
from soundspy.training import evaluate_voice as ev


def test_silence_around_the_speech_does_not_count() -> None:
    x = np.concatenate([np.zeros(2400), 0.3 * np.ones(4800), np.zeros(9600)]).astype(np.float32)
    assert ev.said_s(x, 24_000) == pytest.approx(0.2, abs=0.01)
    assert ev.said_s(np.zeros(1000, np.float32), 24_000) == 0.0


def test_speed_and_names(config, stub_voice, tmp_path, monkeypatch) -> None:
    config = override(stub_voice.use(config), "paths",
                      {**config.paths, "experiments": tmp_path})
    (tmp_path / "dates.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)
    heard = iter([])

    def load(changed):
        """Without names "clues" is written for "Cluj"; with them it is right."""
        nonlocal heard
        texts = [text for _ in config.tts.voices for _, text in ev.NAMES for _ in ev.NOISES]
        heard = iter(t if changed.asr.hotwords else t.replace("Cluj", "clues") for t in texts)
        return SimpleNamespace(transcribe=lambda audio: SimpleNamespace(text=next(heard)))

    monkeypatch.setattr(evaluate_asr, "load_model", load)
    result = ev.run_evaluation(config, progress=lambda m: None)
    assert result["speed"]["sentences"] == len(ev.SENTENCES) - 1
    assert len(set(stub_voice.texts[:len(ev.SENTENCES)])) == len(ev.SENTENCES)  # none is repeated
    voices = len(config.tts.voices)
    clean = result["names"]["summary"]["clean"]
    named = sum(name is not None for name, _ in ev.NAMES)
    assert clean["named"] == voices * named
    assert clean["ordinary"] == voices * (len(ev.NAMES) - named)
    # "Cluj", "Cluj", "Cluj-Napoca" were missed, and "U T C N" is never spelled like the name here
    assert clean["right_with"] - clean["right_without"] == voices * 3
    assert "names |" in ev.format_result(result)
    assert json.loads((tmp_path / "asr" / "names.json").read_text("utf-8"))["summary"]
    # the day is written down for the report
    assert set(json.loads((tmp_path / "dates.json").read_text("utf-8"))) == {
        "asr/names.json", "tts/speed.json"}
