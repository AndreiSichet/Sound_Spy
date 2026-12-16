"""The speech recognition evaluation (step 09) on tiny fixtures: building the noisy utterances,
scores, the rules for the choices, the real-room recorder and its scoring. No model, no data."""

from __future__ import annotations

import dataclasses
import json
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from soundspy.asr.wer import word_errors
from soundspy.training import evaluate_asr as ea
from soundspy.training import real_asr as ra
from soundspy.training.real_benchmark import active_power

SR = ea.SR


def _db(power: float) -> float:
    return 10 * np.log10(power)


@pytest.fixture
def librispeech(tmp_path: Path) -> Path:
    """Two speakers' chapters in LibriSpeech's layout (16 kHz FLAC + ``*.trans.txt``)."""
    rng = np.random.default_rng(0)
    for speaker, lengths in (("84", (3.0, 1.0, 5.0)), ("174", (4.0, 20.0))):
        folder = tmp_path / "LibriSpeech" / "dev-clean" / speaker / "1"
        folder.mkdir(parents=True)
        lines = []
        for i, seconds in enumerate(lengths):
            name = f"{speaker}-1-{i:04d}"
            x = 0.1 * rng.standard_normal(round(seconds * 16000))
            x[: 1600] = 0.0  # a short silence first, like real utterances
            sf.write(str(folder / f"{name}.flac"), x.astype(np.float32), 16000)
            lines.append(f"{name} UTTERANCE NUMBER {i} OF {speaker}")
        (folder / f"{speaker}-1.trans.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path / "LibriSpeech"


class FakeLibrary:
    """Clips of constant-level noise; the active part of every clip is its 1st to 3rd second."""

    def __init__(self) -> None:
        info = lambda role, split, s: types.SimpleNamespace(  # noqa: E731
            role=role, split=split, duration_s=s)
        self.clips = {"m1": info("fg:music", "val", 6), "m2": info("fg:music", "test", 6),
                      "b1": info("bg", "val", 6), "b2": info("bg", "val", 2),
                      "s1": info("fg:speech", "val", 6)}

    def regions(self, clip_id: str):
        return [(0.0, 0.5), (1.0, 3.0)]

    def load_segment(self, clip_id: str, offset_s: float, dur_s: float, sample_rate: int):
        assert (offset_s, dur_s) == (1.0, 2.0)
        n = round(dur_s * sample_rate)
        return (0.3 * np.random.default_rng(1).standard_normal(n)).astype(np.float32)


def test_utterances_come_with_their_text_and_in_range(librispeech) -> None:
    clips = ea.read_utterances(librispeech, "dev-clean", (2.0, 12.0))
    assert sorted(c.id for c in clips) == ["174-1-0000", "84-1-0000", "84-1-0002"]
    assert next(c.text for c in clips if c.id == "84-1-0002") == "UTTERANCE NUMBER 2 OF 84"
    assert ea.choose(clips, 2, 9) == ea.choose(clips, 3, 9)[:2]  # a larger n only adds
    with pytest.raises(ea.AsrEvaluationError, match="download librispeech"):
        ea.read_utterances(librispeech, "test-clean", (2.0, 12.0))


def test_every_system_gets_the_same_cases(librispeech) -> None:
    clips = ea.read_utterances(librispeech, "dev-clean", (2.0, 12.0))
    library = FakeLibrary()
    specs = ea.make_specs(library, clips, "val", (0, 10), 9)
    assert len(specs) == 3 * (1 + 2 * (2 + 1))  # clean + (2 ratios + noise alone) x 2 kinds
    assert {s.noise for s in specs if s.kind == "music"} == {"m1"}  # this split's music only
    assert {s.noise for s in specs if s.kind == "background"} == {"b1"}  # long enough, no speech
    assert {s.condition for s in specs} == {
        "clean", "music +0 dB", "music +10 dB", "background +0 dB", "background +10 dB",
        "silence_music", "silence_background"}
    assert ea.make_specs(library, clips, "val", (0, 10), 9) == specs


@pytest.mark.parametrize("snr_db", [-5.0, 0.0, 10.0])
def test_levels_and_the_cut_of_a_mixture(snr_db) -> None:
    speech = 0.1 * np.random.default_rng(0).standard_normal(3 * SR).astype(np.float32)
    noise = ea.noise_bed(FakeLibrary(), "m1", 6.0)
    assert noise.size == 6 * SR and np.abs(noise).max() > 0
    kwargs = dict(level_dbfs=-42.0, lead_s=2.0, preroll_s=0.3, postroll_s=0.3)
    case = ea.mix_case(speech, noise, snr_db, **kwargs)
    alone = ea.mix_case(speech, noise, snr_db, with_speech=False, **kwargs)
    voice = case.mixture - alone.mixture
    assert _db(active_power(voice[2 * SR:5 * SR], SR)) == pytest.approx(-42.0, abs=0.1)
    assert _db(float(np.mean(alone.mixture ** 2))) == pytest.approx(-42.0 - snr_db, abs=0.1)
    assert case.start == round(1.7 * SR) and case.stop == round(5.3 * SR)
    assert np.all(voice[: 2 * SR] == 0) and case.mixture.size >= case.stop
    clean = ea.mix_case(speech, None, None, **kwargs)
    assert np.allclose(clean.mixture, voice, atol=1e-6)


def test_prepare_case_end_to_end(config, librispeech) -> None:
    clip = next(c for c in ea.read_utterances(librispeech, "dev-clean", (2.0, 12.0))
                if c.id == "84-1-0000")
    seen = []

    def systems(case):
        seen.append(case)
        return {"raw": ea.to_asr(case.mixture[case.start:case.stop])}

    spec = ea.CaseSpec(clip, "music", 5.0, "m1")
    audio = ea.prepare_case(spec, config, FakeLibrary(), systems)["raw"]
    a = config.assistant
    assert audio.size / ea.ASR_SR == pytest.approx(3.0 + (a.preroll_ms + a.postroll_ms) / 1000)


def test_enhancement_names() -> None:
    assert ea.enhancement_name(10.0, False) == "enh_10" and ea.system_name("enh_10") == \
        "enhanced 10 dB"
    assert ea.parse_enhancement("enh_7.5_gate") == (7.5, True)
    assert ea.system_name("enh_20_gate") == "enhanced 20 dB + gate"
    assert ea.ordered_systems(["enh_10_gate", "enh_10", "enh_3", "baseline", "raw"]) == [
        "raw", "baseline", "enh_3", "enh_10", "enh_10_gate"]


def test_enhancement_systems(config, speech_kit, tmp_path, monkeypatch) -> None:
    from soundspy.training import evaluate_hybrid

    monkeypatch.setattr(evaluate_hybrid, "speech_gate_positions",  # a gate that never opens
                        lambda est, mixture, *args, **kwargs: np.zeros(est.size, np.float32))
    cfg = speech_kit.make(config, tmp_path)
    systems = ea.Systems(cfg, ("enh_10", "enh_10_gate", "enh_30_gate"), baseline=False)
    x = (0.01 * np.random.default_rng(0).standard_normal(SR)).astype(np.float32)
    out = systems(ea.Mixed(x, 4800, 4800 + SR // 2))
    assert set(out) == {"raw", "enh_10", "enh_10_gate", "enh_30_gate"}
    assert all(v.size == ea.ASR_SR // 2 for v in out.values())
    free, weak, strong, raw = (float(np.mean(out[k] ** 2))
                               for k in ("enh_10", "enh_10_gate", "enh_30_gate", "raw"))
    assert strong < weak < free < raw
    assert 10 * np.log10(weak / free) == pytest.approx(-10.0, abs=0.01)  # only the gate differs


def _row(utterance: str, condition: str, system: str, ref: str, hyp: str, rejected=None
         ) -> ea.Row:
    kind = condition.split(" ")[0]
    return ea.Row(utterance, condition, kind, None, system, ref, hyp,
                  word_errors(ref, hyp, normalized=True), 0.2, 3.0, rejected, 0.0, -0.1)


def test_summary_and_paired_interval() -> None:
    rows = []
    for i in range(20):
        rows += [_row(f"u{i}", "music +0 dB", "raw", "a b c d", "a x c d"),
                 _row(f"u{i}", "music +0 dB", "enh_20", "a b c d", "a b c d"),
                 _row(f"u{i}", "silence_music", "raw", "", "thank you",
                      "noise_phrase" if i % 2 else None)]
    s = ea.summarise(rows)
    assert s["music +0 dB"]["raw"]["wer"] == 0.25 and s["music +0 dB"]["enh_20"]["wer"] == 0
    assert s["silence_music"]["raw"]["accepted"] == 0.5
    assert ea.noisy(s) == ["music +0 dB"]
    d = ea.bootstrap_difference(rows, "music +0 dB", "enh_20", "raw")
    assert (d["difference"], d["low"], d["high"], d["n"]) == (-0.25, -0.25, -0.25, 20)


def test_the_rules_for_the_choices() -> None:
    model = lambda wer, s, mb: {"pooled_wer": wer, "cuda_s": s, "vram_mb": mb}  # noqa: E731
    assert ea.choose_model({"a": model(.10, .2, 300), "b": model(.08, .4, 400)}) == "b"
    assert ea.choose_model({"a": model(.082, .2, 300), "b": model(.08, .4, 400)}) == "a"  # a tie
    assert ea.choose_model({"a": model(.10, .2, 300), "b": model(.08, .4, 1600)}) == "a"
    assert ea.choose_model({"a": model(.10, .2, 300), "b": model(.08, 1.4, 400)}) == "a"
    with pytest.raises(ea.AsrEvaluationError):
        ea.choose_model({"a": model(.10, 2.0, 300)})
    table = {"enh_10": {"pooled_wer": .12, "clean_wer": .03},
             "enh_30": {"pooled_wer": .10, "clean_wer": .05}}
    assert ea.choose_enhancement(table, 0.03) == "enh_10"  # 30 dB costs too much on clean speech
    assert ea.choose_enhancement(table, 0.04) == "enh_30"
    v = lambda wer, s: {"pooled_wer": wer, "seconds_mean": s}  # noqa: E731
    assert ea.choose_variants({"default": v(.1, .3), "vad": v(.099, .3), "beam_1": v(.11, .1)}
                              ) == (False, 5)
    assert ea.choose_variants({"default": v(.1, .3), "vad": v(.09, .3), "beam_1": v(.101, .1)}
                              ) == (True, 1)


def test_tables_are_readable() -> None:
    cell = dict(n=5, wer=0.1, seconds_mean=0.2, seconds_p95=0.3, audio_s_mean=4.0, accepted=0.0)
    d = {"difference": -0.02, "low": -0.04, "high": -0.01, "n": 5}
    text = ea.format_result({
        "split": "test-clean", "n": 5, "model": "small.en", "device": "cuda", "chosen": "enh_20",
        "summary": {"clean": {"raw": cell, "baseline": cell, "enh_20": cell},
                    "music +0 dB": {"raw": cell, "baseline": cell, "enh_20": cell},
                    "silence_music": {"raw": cell, "enh_20": cell}},
        "differences": {"clean": d, "music +0 dB": d}})
    assert "| music +0 dB | 10.0 | 10.0 | 10.0 | -2.0 (-4.0 .. -1.0) |" in text
    assert "enhanced 20 dB" in text and "| music alone | 0.0 | 0.0 |" in text


def test_counting_stored_transcripts_again(config, tmp_path, monkeypatch, capsys) -> None:
    from soundspy.cli.main import main

    cfg = dataclasses.replace(config, paths={**config.paths, "experiments": tmp_path})
    folder = tmp_path / "asr"
    folder.mkdir()
    rows = []
    for i in range(4):
        rows += [_row(f"u{i}", "clean", s, "yes", "yes") for s in ("raw", "enh_10")]
        rows += [dataclasses.replace(_row(f"u{i}", "music +0 dB", s, "convert five gigabytes",
                                          hyp), snr_db=0.0)
                 for s, hyp in (("raw", "convert 5 GB"), ("enh_10", "convert five megabytes"))]
    ea.save_rows(folder / "per_utterance.csv", rows)
    old = {"split": "test-clean", "n": 4, "model": "small.en", "device": "cuda",
           "chosen": "enh_10", "summary": ea.summarise(rows),
           "differences": {c: ea.bootstrap_difference(rows, c, "enh_10", "raw")
                           for c in ("clean", "music +0 dB")}}
    ea.write_json(folder / "metrics.json", old)
    monkeypatch.setattr("soundspy.config.load_config", lambda *a, **k: cfg)
    assert main(["evaluate", "asr", "--rescore"]) == 0
    assert "| music +0 dB | 33.3 | 0.0 | 33.3 | 33.3 |" in capsys.readouterr().out
    new = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert new["summary"]["music +0 dB"]["raw"]["wer"] == 0.0
    assert new["differences"]["music +0 dB"]["difference"] == pytest.approx(1 / 3)
    assert (folder / "rescoring.md").is_file() and (folder / "metrics.md").is_file()


# --- the real room ------------------------------------------------------------------------------


def test_recording_the_prompts(config, tmp_path, fake_sounddevice) -> None:
    from soundspy.cli.record_asr_benchmark_cmd import record_session
    from soundspy.io.devices import resolve_input
    from soundspy.io.mic_source import MicSource
    from soundspy.io.storage import read_sidecar

    cfg = dataclasses.replace(config, paths={**config.paths, "raw": tmp_path / "raw"})
    prompts = [ra.Prompt(i, f"question {i}") for i in (1, 2, 3)]
    # room ready; 1 read; back to 1 and read it again; 2 skipped; 3 read
    keys = iter(["", "", "", "r", "", "", "s", "", ""])
    pauses = []

    def ask(text: str) -> str:
        import time

        time.sleep(0.05)
        pauses.append(text)
        return next(keys)

    with MicSource(resolve_input(config.device_profile), config.capture) as mic:
        (path,) = record_session(cfg, mic, prompts, ["quiet"], session="s1", ask=ask)
    assert path == tmp_path / "benchmark_asr" / "s1" / "quiet.wav"
    marks = read_sidecar(path)["marks"]
    assert [m["prompt"] for m in marks] == [1, 3]
    assert marks[0]["start"] < marks[0]["stop"] <= marks[1]["start"] < marks[1]["stop"]
    assert marks[1]["stop"] <= sf.info(str(path)).frames
    with MicSource(resolve_input(config.device_profile), config.capture) as mic, \
            pytest.raises(ValueError, match="already recorded"):
        record_session(cfg, mic, prompts, ["quiet"], session="s1", ask=ask)


def test_an_interrupted_part_keeps_what_was_read(config, tmp_path, fake_sounddevice) -> None:
    from soundspy.cli.record_asr_benchmark_cmd import record_session
    from soundspy.io.devices import resolve_input
    from soundspy.io.mic_source import MicSource
    from soundspy.io.storage import read_sidecar

    cfg = dataclasses.replace(config, paths={**config.paths, "raw": tmp_path / "raw"})
    answers = iter(["", "", ""])

    def ask(text: str) -> str:
        try:
            return next(answers)
        except StopIteration:
            raise KeyboardInterrupt from None

    with MicSource(resolve_input(config.device_profile), config.capture) as mic, \
            pytest.raises(KeyboardInterrupt):
        record_session(cfg, mic, [ra.Prompt(1, "one"), ra.Prompt(2, "two")], ["quiet"],
                       session="s2", ask=ask)
    path = tmp_path / "benchmark_asr" / "s2" / "quiet.wav"
    assert [m["prompt"] for m in read_sidecar(path)["marks"]] == [1]


def test_scoring_the_prompts(config, stub_asr) -> None:
    from soundspy.core.audio import AudioBuffer

    x = np.arange(4 * SR, dtype=np.float32).reshape(-1, 1)
    marks = [{"prompt": n, "text": "What time is it?", "start": n * SR, "stop": n * SR + SR // 2}
             for n in (1, 2)]
    takes = [ra.Take("quiet", AudioBuffer(x, SR), marks)]
    enhance = lambda take: {"enh_10": -take, "enh_20": take * 0}  # noqa: E731
    rows = ra.score_takes(config, takes, stub_asr, enhance)
    assert len(rows) == 6 and all(r.errors.errors == 0 for r in rows)
    heard = stub_asr.heard[0].samples.ravel()
    a = config.assistant
    assert heard[0] == SR - round(a.preroll_ms * SR / 1000)
    assert heard.size == SR // 2 + round((a.preroll_ms + a.postroll_ms) * SR / 1000)
    held = ra.score_takes(config, takes, stub_asr, enhance, role="held-out",
                          systems=("raw", "enh_10"))
    assert {(r.utterance, r.system) for r in held} == {("p02", "raw"), ("p02", "enh_10")}
    with pytest.raises(ea.AsrEvaluationError, match="nothing recorded"):
        ra.find_session(Path("nowhere"))
