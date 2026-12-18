"""``soundspy report`` (steps 08 and 13): the evaluation document and its figures from fixture
result files; missing results leave notes instead of failing."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from soundspy.report import build


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _system(si: float, sup: float = -20.0) -> dict:
    return {"si_sdr_i": si, "si_sdr_i_median": si + 0.1, "suppression_db": sup, "worse": 7,
            "n": 483, "n_empty": 17}


def _fixtures(exp: Path) -> None:
    per_class = {c: {"ap": 0.5 + 0.05 * i, "f1": 0.4} for i, c in enumerate(("speech", "music"))}
    det = {"per_class": per_class, "map": 0.55, "f1": 0.45}
    _write(exp / "det_mn10_v1" / "metrics.json",
           {s: {"fine_tuned": det, "zero_shot": {**det, "map": 0.41}} for s in ("val", "test")})
    overall = {"mixture": _system(0.0, 0.0), "timeline": _system(2.19), "live": _system(-4.85),
               "oracle": _system(8.1), "irm": _system(24.5)}
    by_class = {"speech": {"timeline": {"si_sdr_i": 1.0}}}
    _write(exp / "ext_mask_baseline" / "metrics.json",
           {"test": {"attenuation_db": 30, "overall": overall, "by_target_class": by_class}})
    hybrid = {"hybrid_offline": _system(3.2), "hybrid_live": _system(2.06), "wf": _system(3.28),
              "timeline": _system(2.19), "live": _system(-4.85)}
    bench = {"pair_a": {"overall": {"hybrid_offline": {"si_sdr_i": 7.0}}}}
    _write(exp / "ext_hybrid" / "metrics.json", {"test": {"overall": hybrid, "benchmarks": bench}})
    cells = {"dfn": {"pause_short_db": -29.5, "pause_long_db": -31.6},
             "hybrid_live": {"pause_short_db": -33.0, "pause_long_db": -42.5}}
    summary = {"40": {"mixes music": cells, "music_only": {"hybrid_live": {"suppression_db": -46}},
                      "speech_only": {"hybrid_live": {"interruption": 0.003}}},
               "30": {"mix +0 dB": {"hybrid_live": {"si_sdr_i": 9.9}}}}
    _write(exp / "ext_hybrid_07d" / "real_room.json",
           {"sess": {"role": "held-out", "ratios_db": [0.0], "summary": summary}})
    cell = {"speech": {"si_sdr_i": 6.97}, "pair_a": {"si_sdr_i": 6.27},
            "pair_absent": {"suppression_db": -24.3}, "librispeech": {"si_sdr_i": 12.4}}
    _write(exp / "ext_hybrid_07d" / "synthetic_test.json",
           {"split": "test", "attenuations_db": [30.0, 40.0],
            "rows": {"dfn": {"centred": {"30": cell}},
                     "07d": {"centred": {"30": cell}, "live": {"30": cell}}}})
    _write(exp / "realtime" / "latency_latest.json",
           {"time": "2026-11-20T10:00", "modes": {"speech": {
               "title": "Hybrid, speech route", "median_ms": 118.0, "min_ms": 116.0,
               "max_ms": 121.0, "found": 10, "estimate_ms": 124.0}}})
    parts = {"input_ms": 22.0, "chunk_ms": 20.0, "chain_ms": 40.0, "queue_ms": 20.0,
             "output_ms": 22.0}
    _write(exp / "realtime" / "latency_screening.json",
           {"A | speech": {"summary": {"underruns": 0, "rtf_p95_max": 0.34,
                                       "latency_ms_median": 124.0, "extractor_ms": 39.98,
                                       "latency_parts_mean": parts}}})
    summary = {"underruns": 0, "input_dropped": 0, "output_dropped": 0, "rtf_p95_max": 0.37,
               "rtf_p95_median": 0.30, "latency_ms_median": 134.0, "ram_mb_first": 1253.6,
               "ram_mb_last": 1189.2, "vram_mb_first": 58.0, "vram_mb_last": 58.0,
               "latency_parts_mean": parts}
    samples = [{"t_s": 60.0 * i, "underruns": 0, "rtf_p95": 0.3, "ram_mb": 1200.0,
                "vram_reserved_mb": 58.0} for i in range(31)]
    _write(exp / "realtime" / "soak_20261120-000522.json",
           {"time": "2026-11-20T00:05:22", "minutes": 30.0, "route": "speech_enhancer",
            "method": "hybrid", "attenuation_db": 40.0, "overrides": [],
            "thread_priority": "mmcss", "summary": summary, "samples": samples})
    _write(exp / "realtime" / "soak_20261120-001529.json",  # a --set run: not in the tables
           {"time": "2026-11-20T00:15:29", "minutes": 3.0, "route": "waveformer",
            "overrides": ["output.prebuffer_chunks=1"], "summary": summary, "samples": []})


def test_report_from_fixture_results(config, tmp_path: Path) -> None:
    exp = tmp_path / "experiments"
    _fixtures(exp)
    cfg = dataclasses.replace(config, paths={**config.paths, "experiments": exp},
                              project_root=tmp_path)
    result = build(cfg, out=tmp_path / "docs")
    text = result["path"].read_text(encoding="utf-8")
    for heading in ("## 1. Setup", "## 2. Detection", "## 3. Extraction", "## 4. Benchmarks",
                    "## 5. Real room", "## 6. Real time", "## 7. Speech recognition",
                    "## 13. Robustness", "## 14. Negative results", "## 15. Limitations"):
        assert heading in text
    assert "+3.20" in text and "−4.85" in text  # extraction rows, typographic minus
    assert "Held-out session" in text and "−42.5" in text
    assert "118.0" in text and "soundspy measure-latency --all" in text
    assert text.count("*Reproduce:*") >= 5  # every table names its command
    assert "**Long runs**" in text and "mmcss" in text and "1253.6 -> 1189.2" in text
    assert "output.prebuffer_chunks" not in text
    assert "07d speech-route gate (offline)" in text and "+12.40" in text
    names = {p.name for p in result["figures"]}
    diagrams = {"architecture.png", "chain_sound_focus.png", "pipeline_assistant.png"}  # no data
    assert names == {"detection_ap.png", "extraction_si_sdri.png", "pause_suppression.png",
                     "latency_breakdown.png"} | diagrams
    assert all(f"](figures/{name})" in text for name in diagrams)
    assert all(p.stat().st_size > 1000 for p in result["figures"])


def _interval(low: float, high: float) -> dict:
    return {"difference": (low + high) / 2, "low": low, "high": high, "prompts": 40}


def _assistant_fixtures(exp: Path) -> None:
    cell = {"n": 300, "wer": 0.1, "substitutions": 5, "deletions": 3, "insertions": 2, "words": 100}
    cells = {"raw": cell, "enh_10": {**cell, "wer": 0.08, "substitutions": 3}}
    conditions = ["clean", "music -5 dB", "music +5 dB", "background -5 dB", "background +5 dB",
                  "silence_music"]
    _write(exp / "asr" / "metrics.json", {"n": 300, "chosen": "enh_10",
                                          "summary": {c: cells for c in conditions}})
    _write(exp / "dates.json", {"asr/metrics.json": "2026-12-16"})
    _write(exp / "asr" / "names.json", {
        "date": "2026-12-18", "voices": ["a", "b"], "summary": {"clean": {
            "named": 30, "ordinary": 15, "right_without": 11, "right_with": 29,
            "invented_without": 0, "invented_with": 0}}})

    def condition(wer: float, right: float) -> dict:
        return {"n": 120, "rejected": 0.0, "wer": wer, "understood": right, "correct": right}

    noise = {"raw": condition(0.286, 0.5), "enh_10": condition(0.217, 0.6)}
    changes = {"enh_10": {"wer": _interval(-0.1, -0.04), "understood": _interval(-0.02, 0.03),
                          "correct": _interval(0.05, 0.15)}}
    worse = {"enh_10": {"wer": _interval(0.01, 0.02), "understood": _interval(0.0, 0.0),
                        "correct": _interval(-0.01, 0.01)}}
    clean = {"raw": condition(0.004, 0.99), "enh_10": condition(0.004, 0.99)}
    _write(exp / "e2e" / "metrics.json", {
        "recognised": "2026-12-17T23:14", "answered": "2026-12-17T23:30", "model": "Model 4B",
        "recordings": 1480, "prompts": 40, "draws": 3, "checkable": 27, "configured": "enh_10",
        "summary": {"systems": ["raw", "enh_10"],
                    "conditions": {"clean": clean, "all -5 dB": noise, "babble -5 dB": noise},
                    "differences": {"clean": worse, "all -5 dB": changes,
                                    "babble -5 dB": changes}}})
    spread = {"n": 9, "median": 1.5, "p95": 2.5, "max": 3.5}
    questions = {"asked": 54, "refused": 0, "errors": 0, "pieces": 90, "late_pieces": 2,
                 **{k: spread for k in ("recognition_s", "text_s", "first_word_s", "done_s",
                                        "tokens_per_s", "first_spoken_word_s", "voice_rtf")}}
    mode = {"periods": 6, "underruns": 0, "dropped": 0, "rtf_p95_max": 0.4, "start_s": spread,
            "cpu_percent": spread, "ram_mb": [2000.0, 2010.0], "ollama_mb": [900.0, 905.0],
            "computer_mb": [9000.0, 9000.0], "card_mb": [3500.0, 3510.0], "card_peak_mb": 3655.0}
    _write(exp / "realtime" / "app_soak.json", {
        "time": "2026-12-18T01:00:00", "minutes": 60.0, "turn_minutes": 5.0,
        "summary": {"semantic": mode, "assistant": mode, "questions": questions, "problems": 0},
        "periods": [{"t_s": 0.0, "mode": "semantic"}, {"t_s": 300.0, "mode": "assistant"}],
        "samples": [{"t_s": 10.0 * i, "card_mb": 3500.0, "ram_mb": 2000.0} for i in range(60)]})
    _write(exp / "robustness.json", {"date": "2026-12-18", "cases": [
        {"case": "Ollama stopped", "result": "pass", "what": "a clear message"}]})


def test_the_assistants_half(config, tmp_path: Path) -> None:
    exp = tmp_path / "experiments"
    _assistant_fixtures(exp)
    cfg = dataclasses.replace(config, paths={**config.paths, "experiments": exp},
                              project_root=tmp_path)
    result = build(cfg, out=tmp_path / "docs")
    text = result["path"].read_text(encoding="utf-8")
    assert "*Measured:* 2026-12-16" in text  # from dates.json
    assert "| clean | 11 of 30 | 29 of 30 | 0 of 15 |" in text
    assert "**−7.0** (−10.0 … −4.0)" in text and "**+10.0** (+5.0 … +15.0)" in text
    assert "+0.5 (−2.0 … +3.0)" in text  # not bold: the interval contains 0
    # the conclusion is read from the intervals, also where the enhancement hurts
    assert ("*word errors*: better with the enhancement for all noises −5 dB; people talking "
            "−5 dB; worse for clean") in text
    assert "*right way*: better with the enhancement for no condition; worse for no" in text
    assert "word errors 28.6 % → 21.7 %, right answers 50 % → 60 %" in text  # at a glance
    assert "2000 → 2010" in text and "Ollama stopped" in text
    assert {p.name for p in result["figures"]} == {
        "asr_noise.png", "e2e_noise.png", "response_times.png", "soak_memory.png",
        "architecture.png", "chain_sound_focus.png", "pipeline_assistant.png"}


def test_report_with_nothing_measured_yet(config, tmp_path: Path) -> None:
    cfg = dataclasses.replace(config, paths={**config.paths, "experiments": tmp_path / "none"},
                              project_root=tmp_path)
    result = build(cfg, out=tmp_path / "docs", with_figures=False)
    text = result["path"].read_text(encoding="utf-8")
    assert "no detection results" in text and "not measured yet" in text
    assert "detection" in result["missing"]
