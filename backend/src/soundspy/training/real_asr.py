"""The real-room speech recognition benchmark (step 09): the owner, the laptop, the real room.

``soundspy record-asr-benchmark`` shows the prompts of ``configs/asr/prompts.txt`` one by one; the
owner reads each once in a quiet room and once with music playing. The truth is the prompt
itself. One session is a folder ``data/benchmark_asr/<session>/`` with one **continuous**
recording per part::

    quiet.wav / quiet.json       every channel, native rate; the sidecar holds ``marks``:
    music.wav / music.json       [{"prompt": 1, "text": ..., "start": frame, "stop": frame}, ...]

``start`` / ``stop`` are the moments of the two key presses, like pressing and releasing
push-to-talk. Because the recording goes on between the prompts, the enhancement can run over the
whole take and meets every question warm, as in the app; the utterance is then cut with the
assistant's pre-roll and post-roll.

``soundspy evaluate asr --benchmark real`` scores the raw microphone against the enhancement.
The prompts are split by position: odd ones are the **tuning** half, even ones the **held-out**
half. Nothing may be chosen on the held-out half.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from soundspy.config import AppConfig
from soundspy.core.audio import AudioBuffer
from soundspy.training.evaluate_asr import (
    SR,
    AsrEvaluationError,
    Row,
    Systems,
    configured_enhancement,
    enhancement_name,
    experiment_dir,
    ordered_systems,
    pct,
    recognise,
    save_rows,
    summarise,
    system_name,
)
from soundspy.training.experiment import write_json

PARTS = ("quiet", "music")
ROLES = ("tuning", "held-out")


@dataclass(frozen=True)
class Prompt:
    number: int  # 1-based position in the file
    text: str

    @property
    def role(self) -> str:
        return "tuning" if self.number % 2 else "held-out"


def read_prompts(path: Path) -> list[Prompt]:
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    texts = [line for line in lines if line and not line.startswith("#")]
    if not texts:
        raise AsrEvaluationError(f"no prompts in {path}")
    return [Prompt(i, text) for i, text in enumerate(texts, 1)]


def prompts_path(config: AppConfig) -> Path:
    return Path(config.configs_dir) / "asr" / "prompts.txt"


def split_prompts(prompts: Sequence[Prompt], role: str | None) -> list[Prompt]:
    return [p for p in prompts if role is None or p.role == role]


def benchmark_root(config: AppConfig) -> Path:
    """``data/benchmark_asr`` (next to ``data/raw``; git-ignored like it)."""
    return Path(config.paths["raw"]).parent / "benchmark_asr"


def find_session(root: Path, session: str | None = None) -> Path:
    """The session folder (default: the newest)."""
    found = sorted(p for p in Path(root).iterdir() if p.is_dir()) if Path(root).is_dir() else []
    if not found:
        raise AsrEvaluationError(f"nothing recorded yet in {root}: run "
                                 "`soundspy record-asr-benchmark`")
    if session is None:
        return found[-1]
    for folder in found:
        if folder.name == session:
            return folder
    raise AsrEvaluationError(f"no session {session!r} in {root}; sessions: "
                             f"{[f.name for f in found]}")


@dataclass
class Take:
    part: str
    audio: AudioBuffer  # one channel
    marks: list[dict[str, Any]]


def load_takes(folder: Path) -> list[Take]:
    from soundspy.extraction.offline import mono
    from soundspy.io.storage import load_recording

    takes = []
    for part in PARTS:
        wav = Path(folder) / f"{part}.wav"
        if not wav.is_file():
            continue
        audio, data = load_recording(wav)
        takes.append(Take(part, mono(audio), list(data.get("marks") or [])))
    if not any(t.marks for t in takes):
        raise AsrEvaluationError(f"no marked prompts in {folder}")
    return takes


def cut(samples: np.ndarray, mark: dict[str, Any], sample_rate: int, preroll_ms: float,
        postroll_ms: float) -> np.ndarray:
    """The utterance as push-to-talk would have recorded it."""
    start = max(0, int(mark["start"]) - round(preroll_ms * sample_rate / 1000.0))
    stop = min(samples.size, int(mark["stop"]) + round(postroll_ms * sample_rate / 1000.0))
    return samples[start:stop]


def score_takes(config: AppConfig, takes: Sequence[Take], transcriber,
                enhance: Callable[[np.ndarray], dict[str, np.ndarray]], *,
                role: str | None = None, systems: Sequence[str] | None = None) -> list[Row]:
    """``enhance(whole take) -> {system: whole take}``, as long as its input."""
    a = config.assistant
    rows: list[Row] = []
    for take in takes:
        if take.audio.sample_rate != SR:
            raise AsrEvaluationError(f"the enhancement needs {SR} Hz, the {take.part} take has "
                                     f"{take.audio.sample_rate} Hz")
        x = take.audio.samples.reshape(-1)
        signals = {"raw": x, **enhance(x)}
        for mark in take.marks:
            prompt = Prompt(int(mark["prompt"]), str(mark["text"]))
            if role is not None and prompt.role != role:
                continue
            for name, signal in signals.items():
                if systems is not None and name not in systems:
                    continue
                rows.append(recognise(transcriber, config, f"p{prompt.number:02d}", take.part,
                                      take.part, None, name, prompt.text,
                                      cut(signal, mark, SR, a.preroll_ms, a.postroll_ms), SR))
    return rows


def evaluate_real(config: AppConfig, *, session: str | None = None, role: str | None = None,
                  progress: Callable[[str], None] = print) -> tuple[dict[str, Any], list[Row]]:
    from soundspy.asr.whisper import load_transcriber

    if role is not None and role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    folder = find_session(benchmark_root(config), session)
    takes = load_takes(folder)
    chosen = configured_enhancement(config)
    ev = config.asr.evaluation
    enhancements = sorted({chosen, *(enhancement_name(a, False) for a in ev.tune_attenuations_db),
                           *(enhancement_name(a, True) for a in ev.attenuations_db)})
    progress(f"session {folder.name}: "
             + ", ".join(f"{t.part} {len(t.marks)} prompts" for t in takes)
             + f"; {role or 'all'} prompts")
    transcriber = load_transcriber(config)
    transcriber.start()
    enhancer = Systems(config, enhancements, baseline=False)
    # on the held-out half only the configured enhancement is looked at
    systems = ("raw", chosen) if role == "held-out" else None
    rows = score_takes(config, takes, transcriber, enhancer.enhanced, role=role, systems=systems)
    if not rows:
        raise AsrEvaluationError(f"no {role or ''} prompts in {folder}")
    result = {"session": folder.name, "role": role or "all", "model": transcriber.name,
              "device": transcriber.device, "chosen": chosen, "summary": summarise(rows),
              "errors": errors_of(rows, chosen)}
    return result, rows


def errors_of(rows: Sequence[Row], chosen: str) -> list[dict[str, Any]]:
    """The prompts that were not understood word by word, raw and with the chosen enhancement."""
    return [{"part": r.condition, "prompt": r.utterance, "system": r.system,
             "said": r.reference, "heard": r.hypothesis, "rejected": r.rejected,
             "errors": r.errors.errors}
            for r in rows if r.errors.errors and r.system in ("raw", chosen)]


def format_real(result: dict[str, Any]) -> str:
    summary, chosen = result["summary"], result["chosen"]
    systems = ordered_systems(next(iter(summary.values())))
    lines = [f"# Real room: session {result['session']}, {result['role']} prompts", "",
             f"{result['model']} on {result['device']}; chosen: {system_name(chosen)}. Word "
             "error rate in %.", "",
             "| room | prompts | " + " | ".join(system_name(s) for s in systems) + " |",
             "|---|---|" + "---|" * len(systems)]
    for part, row in summary.items():
        lines.append(f"| {part} | {row['raw']['n']} | "
                     + " | ".join(pct(row[s]["wer"]) for s in systems) + " |")
    if result["errors"]:
        lines += ["", "| room | prompt | system | said | heard |", "|---|---|---|---|---|"]
        lines += [f"| {e['part']} | {e['prompt']} | {system_name(e['system'])} | {e['said']} | "
                  f"{e['heard'] or '(nothing)'} |" for e in result["errors"]]
    return "\n".join([*lines, ""])


def run_real_asr(config: AppConfig, *, session: str | None = None, role: str | None = None,
                 name: str = "asr", progress: Callable[[str], None] = print) -> dict[str, Any]:
    result, rows = evaluate_real(config, session=session, role=role, progress=progress)
    folder = experiment_dir(config, name)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"real_{result['session']}_{result['role']}"
    write_json(folder / f"{stem}.json", result)
    (folder / f"{stem}.md").write_text(format_real(result), encoding="utf-8", newline="\n")
    save_rows(folder / f"{stem}.csv", rows)
    return {**result, "path": folder / f"{stem}.md"}
