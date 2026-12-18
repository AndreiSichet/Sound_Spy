"""The assistant's voice and the names it must understand. ``soundspy evaluate voice`` (step 13)

* ``speed``: how long the voice computes for one second of speech. Every sentence is said **once**:
  a real answer is always new, and a repeated sentence is much faster (the network's memory for this
  length is already there), which once hid a slow setting.
* ``names``: the words of ``asr.hotwords`` ("Cluj", "Ollama"), spoken by the project's own voices,
  clean and over pink noise, recognised without and with the second look (``asr/hints.py``).
  Synthetic speech: it shows what the second look changes, not how well a person is understood.

Results: ``experiments/tts/speed.json`` and ``experiments/asr/names.json``. The comparison with the
other voice engine (Piper) was made once, in an environment outside the project (its licence is the
GPL); its figures are in ``experiments/tts/metrics.json``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from soundspy.config import AppConfig
from soundspy.core.audio import AudioBuffer
from soundspy.training.experiment import write_json

PARTS = ("speed", "names")
Progress = Callable[[str], None]

SENTENCES = (
    "Warming up takes a moment.",  # not counted
    "The capital of Australia is Canberra.", "There is 117 GB free on drive D.",
    "It costs about $205 in most shops.",
    "Memory is fast, but it forgets everything when the power goes off.", "A disk is slower.",
    "Storage keeps your files for years, even without electricity.",
    "The newest driver came out on 9 December 2026.", "Yes, it is.",
    "You have 16 GB of memory, and 9 of them are in use.", "Blender 5.0 was released in November.",
    "The weather in Cluj is cloudy today, with a light wind from the west.",
    "That is a good question.", "Your battery is at 84% and charging.",
    "The Nobel Prize in Physics went to three scientists.",
    "Light travels about 300,000 km in one second.", "I could not find that.")

# (the name that has to be written, what is said); None: an ordinary sentence with similar words
NAMES = (
    ("Cluj", "What is the weather in Cluj today?"), ("Cluj", "How far is Cluj from Bucharest?"),
    ("Cluj-Napoca", "How many people live in Cluj-Napoca?"),
    ("UTCN", "What can I study at U T C N?"), ("Sound Spy", "What does Sound Spy do?"),
    ("Ollama", "Is Ollama running on this computer?"),
    ("Ollama", "What is the newest version of Ollama?"), ("Qwen", "Who made the Qwen model?"),
    ("Qwen", "Is Qwen better than Gemma?"), ("Firecrawl", "How much does Firecrawl cost?"),
    (None, "When was the first computer built?"), (None, "Which clubs play in the final?"),
    (None, "Does a llama eat grass?"), (None, "Why do my glasses fog up when it rains?"),
    (None, "Give me a clue about the next question."))
NOISES: tuple[tuple[str, float | None], ...] = (("clean", None), ("5 dB", 5.0), ("0 dB", 0.0))
LEVEL = 0.05  # RMS of the speech given to the recogniser
SEED = 1


def said_s(samples: np.ndarray, rate: int, floor_db: float = -50.0) -> float:
    """Seconds of speech without the silence before and after it."""
    n = rate // 200
    frames = samples[:samples.size // n * n].reshape(-1, n)
    levels = np.sqrt([np.mean(frame ** 2) for frame in frames])
    loud = np.flatnonzero(levels > 10 ** (floor_db / 20) * max(levels.max(initial=0.0), 1e-4))
    return float((loud[-1] + 1 - loud[0]) * n / rate) if loud.size else 0.0


def measure_speed(synthesizer, voice: str) -> dict[str, Any]:
    from soundspy.tts.normalize import spoken

    rows = []
    for sentence in SENTENCES:
        text, at = spoken(sentence), time.perf_counter()
        audio = synthesizer.synthesize(text, voice=voice)
        took = time.perf_counter() - at
        rows.append((took, said_s(audio.samples.reshape(-1), audio.sample_rate)))
        time.sleep(0.15)
    took, audio = np.array(rows[1:]).T
    return {"sentences": len(took), "rtf": round(float(took.sum() / audio.sum()), 3),
            "rtf_worst": round(float((took / audio).max()), 3),
            "sentence_s": round(float(np.median(took)), 3)}


def pink(rng: np.random.Generator, n: int) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(n))
    return np.fft.irfft(spectrum / np.maximum(np.arange(spectrum.size), 40) ** 0.5, n)


def spoken_names(synthesizer, voices) -> list[dict[str, Any]]:
    """Every sentence by every voice, 16 kHz, clean and in noise."""
    from soundspy.dsp.resample import resample

    rng, out = np.random.default_rng(SEED), []
    for voice in voices:
        for name, text in NAMES:
            x = resample(synthesizer.synthesize(text, voice=voice), 16000).samples.reshape(-1)
            x = np.concatenate([np.zeros(3000, np.float32), x, np.zeros(5000, np.float32)])
            power = float(np.mean(x[np.abs(x) > 1e-3] ** 2))
            noise = pink(rng, x.size)
            for condition, snr in NOISES:
                y = x if snr is None else x + noise * np.sqrt(
                    power / np.mean(noise ** 2) / 10 ** (snr / 10))
                out.append({"name": name, "text": text, "voice": voice, "condition": condition,
                            "samples": (LEVEL * y / np.sqrt(power)).astype(np.float32)})
    return out


def score_names(rows: list[dict[str, Any]], names) -> dict[str, dict[str, int]]:
    """Per condition: sentences with a name, how many have it right, and ordinary sentences in
    which a name was written."""
    out = {}
    for condition, _ in NOISES:
        here = [r for r in rows if r["condition"] == condition]
        named, plain = [r for r in here if r["name"]], [r for r in here if not r["name"]]
        out[condition] = {
            "named": len(named), "ordinary": len(plain),
            **{f"right_{k}": sum(r["name"] in r[k] for r in named) for k in ("without", "with")},
            **{f"invented_{k}": sum(any(n in r[k] for n in names) for r in plain)
               for k in ("without", "with")}}
    return out


def run_names(config: AppConfig, synthesizer, *, load=None, progress: Progress = print
              ) -> dict[str, Any]:
    from soundspy.training.evaluate_asr import load_model, with_asr

    load = load or load_model
    recordings = spoken_names(synthesizer, config.tts.voices)
    progress(f"{len(recordings)} recordings")
    rows = [{k: v for k, v in r.items() if k != "samples"} for r in recordings]
    for key, changed in (("without", with_asr(config, hotwords=())), ("with", config)):
        recogniser = load(changed)
        for row, r in zip(rows, recordings, strict=True):
            row[key] = recogniser.transcribe(AudioBuffer(r["samples"].reshape(-1, 1), 16000)).text
    return {"date": f"{datetime.now():%Y-%m-%d}", "model": config.asr.model,
            "voices": list(config.tts.voices), "summary": score_names(rows, config.asr.hotwords),
            "rows": rows}


def run_evaluation(config: AppConfig, *, parts=PARTS, progress: Progress = print
                   ) -> dict[str, Any]:
    from soundspy.tts.kokoro import load_synthesizer

    folder = Path(config.paths["experiments"])
    synthesizer, result = load_synthesizer(config), {}
    if "speed" in parts:
        result["speed"] = {"date": f"{datetime.now():%Y-%m-%d}", "voice": config.tts.voice,
                           "threads": config.tts.threads,
                           **measure_speed(synthesizer, config.tts.voice)}
        write_json(folder / "tts" / "speed.json", result["speed"])
    if "names" in parts:
        result["names"] = run_names(config, synthesizer, progress=progress)
        write_json(folder / "asr" / "names.json", result["names"])
    return result


def format_result(result: dict[str, Any]) -> str:
    lines = []
    if speed := result.get("speed"):
        lines += [f"{speed['voice']}, {speed['threads']} threads: {speed['rtf']:.2f} s of "
                  f"computing per second of speech (worst sentence {speed['rtf_worst']:.2f}), "
                  f"{speed['sentence_s']:.2f} s for a sentence", ""]
    if names := result.get("names"):
        lines += ["| names | without the second look | with it | invented in ordinary sentences |",
                  "|---|---|---|---|",
                  *(f"| {c} | {s['right_without']} of {s['named']} | {s['right_with']} of "
                    f"{s['named']} | {s['invented_with']} of {s['ordinary']} |"
                    for c, s in names["summary"].items()), ""]
    return "\n".join(lines)
