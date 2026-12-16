"""Does Tab 1's enhancement make speech recognition better in noise? (step 09)

``soundspy evaluate asr --tune`` makes every choice on **dev-clean** (model, enhancement, voice
detection, beam); ``soundspy evaluate asr`` scores the configured system on **test-clean**. The
measure is the word error rate (``asr/wer.py``).

**One case** imitates push-to-talk in a room where the noise was there before the question::

    noise       ###########################################
    speech              ........................
                | lead  |                     |tail|
    recognised        [pre-roll + speech + post-roll]

* **Speech:** a LibriSpeech utterance (``evaluation.utterance_s`` long), brought to the level the
  owner's voice has at the laptop microphone (``speech_level_dbfs``; DeepFilterNet3 is sensitive
  to very quiet input, so the level matters).
* **Noise:** one FSD50K / ESC-50 clip of the same split, ``music`` or ``background`` (clips
  without any of the app's classes, hence without speech), its active part repeated to the
  length; scaled so that the speech's active level is ``snr_db`` above the noise's mean level.
* The noise starts ``lead_s`` earlier because the assistant's enhancement runs during the whole
  session: the utterance meets a warm DeepFilterNet3, as in the app.
* Every **system** hears the same samples: ``raw`` (the mixture), ``baseline`` (Tab 1's Baseline
  with the live detector's lag), ``enh_<A>`` (DeepFilterNet3, everything else turned down by A
  dB) and ``enh_<A>_gate`` (the same followed by the speech-route gate: exactly Tab 1's speech
  route). The ``clean`` condition is the speech alone: its raw WER is the lower bound.

``silence`` cases hold the noise alone: whatever is recognised there should be rejected
(``asr/reject.py``).

The audio is prepared by several CPU processes and recognised in one sequence on the graphics
card (as in the app), so the recognition times are the app's.

**Rules for the choices** (fixed before the first result; "pooled" = mean WER over the tuning
conditions with noise, with the enhancement at the middle attenuation, without the gate, unless
stated):

1. *Model:* lowest pooled WER among the models within ``MAX_VRAM_MB`` and ``MAX_SECONDS`` for a
   5 s utterance; within ``TIE`` the faster one.
2. *Enhancement* (attenuation, with or without the gate): lowest pooled WER among those whose WER
   on clean speech is at most ``MAX_CLEAN_COST`` above the raw one.
3. *Voice detection, beam 1:* changed from the defaults (off, 5) only if the pooled WER improves
   by more than ``TIE``, or (beam) if it is not worse by more than ``TIE`` / 2 and faster.

The grid of rule 2 was widened once, after a first run on dev-clean: with Tab 1's gate and 20 dB
every model did 1.5-1.8 points **worse** than on the raw microphone. A diagnostic on the same
dev-clean cases showed why (the gate switches the sound on and off around quiet syllables, and
strong suppression removes parts of words), so lighter settings and "no gate" joined the grid
before anything was measured on test-clean.
"""

from __future__ import annotations

import csv
import dataclasses
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from soundspy.asr.base import Transcriber
from soundspy.asr.reject import reject_reason
from soundspy.asr.wer import WordErrors, normalize, total, word_errors
from soundspy.config import AppConfig
from soundspy.core.audio import AudioBuffer
from soundspy.dsp.resample import resample_array
from soundspy.training.experiment import write_json
from soundspy.training.real_benchmark import active_power

SR = 48_000  # the microphone's and the enhancement's rate
ASR_SR = 16_000
KINDS = ("music", "background")
SUBSETS = {"val": "dev-clean", "test": "test-clean"}
MAX_VRAM_MB = 1500.0
MAX_SECONDS = 1.0
TIE = 0.003  # 0.3 percentage points
MAX_CLEAN_COST = 0.01
TAIL_S = 0.1  # after the post-roll

Progress = Callable[[str], None]


class AsrEvaluationError(RuntimeError):
    """The evaluation cannot run (data or model missing). Message for the user."""


# --- speech and noise ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpeechClip:
    id: str
    path: Path
    text: str
    duration_s: float


def read_utterances(root: Path, subset: str, seconds: tuple[float, float]) -> list[SpeechClip]:
    """Every utterance of a LibriSpeech subset whose length is in range, with its text."""
    import soundfile as sf

    folder = Path(root) / subset
    out = []
    for listing in sorted(folder.glob("*/*/*.trans.txt")):
        for line in listing.read_text(encoding="utf-8").splitlines():
            name, _, text = line.partition(" ")
            path = listing.parent / f"{name}.flac"
            if not text or not path.is_file():
                continue
            duration = sf.info(str(path)).duration
            if seconds[0] <= duration <= seconds[1]:
                out.append(SpeechClip(name, path, text.strip(), duration))
    if not out:
        raise AsrEvaluationError(f"no LibriSpeech utterances in {folder}: run `soundspy data "
                                 "download librispeech`")
    return out


def choose(items: Sequence[Any], n: int, seed: int) -> list[Any]:
    """``n`` of ``items``, the same ones for the same seed; a larger ``n`` only adds more."""
    order = np.random.default_rng(seed).permutation(len(items))
    return [items[i] for i in order[:n]]


def noise_ids(library, split: str, kind: str, *, min_s: float = 4.0) -> list[str]:
    """The clips a kind of noise is drawn from (sorted ids)."""
    role = "fg:music" if kind == "music" else "bg"
    return sorted(i for i, c in library.clips.items()
                  if c.role == role and c.split == split and c.duration_s >= min_s)


def noise_bed(library, clip_id: str, seconds: float, sample_rate: int = SR) -> np.ndarray:
    """The clip's longest active stretch, repeated with 50 ms crossfades to ``seconds``."""
    start, stop = max(library.regions(clip_id), key=lambda r: r[1] - r[0])
    stop = max(stop, start + 1.0)
    part = library.load_segment(clip_id, start, min(stop - start, seconds), sample_rate)
    n, fade = round(seconds * sample_rate), round(0.05 * sample_rate)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    out = part
    while out.size < n:
        joined = out[-fade:] * (1.0 - ramp) + part[:fade] * ramp
        out = np.concatenate((out[:-fade], joined, part[fade:]))
    return out[:n]


@dataclass(frozen=True)
class CaseSpec:
    """What to mix: decided once, the same for every system."""

    clip: SpeechClip
    kind: str  # clean | music | background | silence_music | silence_background
    snr_db: float | None = None
    noise: str | None = None

    @property
    def condition(self) -> str:
        return self.kind if self.snr_db is None else f"{self.kind} {self.snr_db:+g} dB"


def make_specs(library, clips: Sequence[SpeechClip], split: str, snrs_db: Iterable[float],
               seed: int, *, silence: bool = True) -> list[CaseSpec]:
    """Per utterance: clean, every kind x ratio (one noise clip per kind), the noise alone."""
    rng = np.random.default_rng(seed + 1)
    ratios = [float(s) for s in snrs_db]
    pools = {kind: noise_ids(library, split, kind) for kind in KINDS}
    for kind, pool in pools.items():
        if not pool:
            raise AsrEvaluationError(f"no {kind} clips in the {split} split")
    specs = []
    for clip in clips:
        drawn = {kind: pools[kind][int(rng.integers(len(pools[kind])))] for kind in KINDS}
        specs.append(CaseSpec(clip, "clean"))
        for kind in KINDS:
            specs += [CaseSpec(clip, kind, s, drawn[kind]) for s in ratios]
            if silence:
                specs.append(CaseSpec(clip, f"silence_{kind}", None, drawn[kind]))
    return specs


@dataclass
class Mixed:
    mixture: np.ndarray
    start: int  # the utterance as push-to-talk cuts it: pre-roll ... post-roll
    stop: int


def mix_case(speech: np.ndarray, noise: np.ndarray | None, snr_db: float | None, *,
             level_dbfs: float, lead_s: float, preroll_s: float, postroll_s: float,
             with_speech: bool = True, sample_rate: int = SR) -> Mixed:
    """Put the speech (its active level at ``level_dbfs``) on the noise (see the module)."""
    lead, tail = round(lead_s * sample_rate), round((postroll_s + TAIL_S) * sample_rate)
    speech = np.asarray(speech, dtype=np.float32).reshape(-1)
    target = 10.0 ** (level_dbfs / 10.0)
    speech = speech * np.float32(np.sqrt(target / max(active_power(speech, sample_rate), 1e-20)))
    n = lead + speech.size + tail
    mixture = np.zeros(n, dtype=np.float32)
    if with_speech:
        mixture[lead:lead + speech.size] = speech
    if noise is not None:
        bed = noise[:n]
        wanted = target / 10.0 ** ((snr_db or 0.0) / 10.0)
        level = float(np.mean(bed.astype(np.float64) ** 2))
        mixture = mixture + bed * np.float32(np.sqrt(wanted / max(level, 1e-20)))
    return Mixed(mixture.astype(np.float32), lead - round(preroll_s * sample_rate),
                 lead + speech.size + round(postroll_s * sample_rate))


# --- the systems (CPU processes) ----------------------------------------------------------------


def enhancement_name(attenuation_db: float, gate: bool) -> str:
    return f"enh_{attenuation_db:g}" + ("_gate" if gate else "")


def parse_enhancement(system: str) -> tuple[float, bool]:
    """``enh_10_gate`` -> ``(10.0, True)``."""
    return float(system.removeprefix("enh_").removesuffix("_gate")), system.endswith("_gate")


def configured_enhancement(config: AppConfig) -> str:
    return enhancement_name(config.assistant.attenuation_db, config.assistant.gate)


class Systems:
    """Prepares what each system's recogniser would hear, at 16 kHz."""

    def __init__(self, config: AppConfig, enhancements: Sequence[str], *,
                 baseline: bool = True) -> None:
        """``enhancements``: system names (``enhancement_name``)."""
        from soundspy.config import speech_model_dir
        from soundspy.extraction.speech_enhancer import load_speech_core

        self.config = config
        self.enhancements = {name: parse_enhancement(name) for name in enhancements}
        sp = config.extraction.hybrid.speech
        self.core = load_speech_core(speech_model_dir(config), "cpu", post_filter=sp.post_filter,
                                     backend=sp.backend, cpu_threads=1)
        self.detector = None
        if baseline:
            from soundspy.detection.inference import load_core

            det = config.detection
            if det is None or det.checkpoint is None:
                raise AsrEvaluationError("the baseline needs the detection model")
            self.detector = load_core(Path(det.checkpoint), "cpu")

    def enhanced(self, mixture: np.ndarray) -> dict[str, np.ndarray]:
        """Every enhancement, from one pass of the network."""
        from soundspy.extraction.speech_enhancer import enhance_whole, latency_samples
        from soundspy.training.evaluate_hybrid import mix_with_positions, speech_gate_positions

        hy = self.config.extraction.hybrid
        est = enhance_whole(self.core, mixture, input_gain_db=hy.speech.input_gain_db)
        gate = dataclasses.replace(hy.speech_gate, enabled=True)
        positions = speech_gate_positions(est, mixture, hy.speech.labels, gate, None, SR,
                                          latency_samples(self.core.p, self.core.lag_frames))
        no_gate = np.ones_like(positions)  # 1 = open
        return {name: mix_with_positions(positions if gated else no_gate, est, mixture, a)
                for name, (a, gated) in self.enhancements.items()}

    def baseline(self, mixture: np.ndarray, attenuation_db: float) -> np.ndarray:
        """Tab 1's Baseline as it runs live (the detector's decisions with their lag)."""
        from soundspy.core.target import TargetSpec
        from soundspy.extraction.activity import causal_timeline
        from soundspy.extraction.mask_baseline import MaskBaselineExtractor
        from soundspy.extraction.offline import run_offline

        det, ext = self.config.detection, self.config.extraction
        audio = AudioBuffer(mixture.reshape(-1, 1), SR)
        live = causal_timeline(self.detector, audio, hop_s=det.live.hop_s,
                               ema_alpha=det.live.ema_alpha, hysteresis=det.live.hysteresis,
                               delay_s=ext.evaluation.live_delay_s,
                               lag_s=ext.mask_baseline.noise_guard_s)
        target = TargetSpec(labels=frozenset(ext.hybrid.speech.labels),
                            attenuation_db=attenuation_db)
        return run_offline(MaskBaselineExtractor(ext.mask_baseline, live), audio,
                           target).samples.reshape(-1)

    def __call__(self, case: Mixed) -> dict[str, np.ndarray]:
        signals = {"raw": case.mixture, **self.enhanced(case.mixture)}
        if self.detector is not None:
            signals["baseline"] = self.baseline(case.mixture,
                                                self.config.assistant.attenuation_db)
        return {name: to_asr(x[case.start:case.stop]) for name, x in signals.items()}


def to_asr(x: np.ndarray) -> np.ndarray:
    return resample_array(x.reshape(-1, 1), SR, ASR_SR).reshape(-1)


def load_speech(path: Path) -> np.ndarray:
    import soundfile as sf

    data, rate = sf.read(str(path), dtype="float32", always_2d=True)  # LibriSpeech: one channel
    return resample_array(data, rate, SR).reshape(-1)


def prepare_case(spec: CaseSpec, config: AppConfig, library, systems
                 ) -> dict[str, np.ndarray]:
    ev, a = config.asr.evaluation, config.assistant
    speech = load_speech(spec.clip.path)
    seconds = ev.lead_s + speech.size / SR + a.postroll_ms / 1000.0 + TAIL_S
    noise = None if spec.noise is None else noise_bed(library, spec.noise, seconds + 0.01)
    return systems(mix_case(
        speech, noise, spec.snr_db, level_dbfs=ev.speech_level_dbfs, lead_s=ev.lead_s,
        preroll_s=a.preroll_ms / 1000.0, postroll_s=a.postroll_ms / 1000.0,
        with_speech=not spec.kind.startswith("silence")))


_STATE: dict[str, Any] = {}  # of one preparation process


def _start_process(config: AppConfig, enhancements: tuple[str, ...], baseline: bool) -> None:
    import torch

    from soundspy.data.mixtures import ClipLibrary

    torch.set_num_threads(1)
    _STATE.update(config=config, library=ClipLibrary.from_config(config),
                  systems=Systems(config, enhancements, baseline=baseline))


def _prepare(spec: CaseSpec) -> tuple[CaseSpec, dict[str, np.ndarray]]:
    return spec, prepare_case(spec, _STATE["config"], _STATE["library"], _STATE["systems"])


def prepared(config: AppConfig, specs: Sequence[CaseSpec], enhancements: Sequence[str], *,
             baseline: bool, workers: int) -> Iterator[tuple[CaseSpec, dict[str, np.ndarray]]]:
    """The cases in order, prepared ahead by ``workers`` processes."""
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    args = (config, tuple(enhancements), baseline)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                             initializer=_start_process, initargs=args) as pool:
        waiting: deque = deque()
        for spec in specs:
            waiting.append(pool.submit(_prepare, spec))
            if len(waiting) >= 4 * workers:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


# --- recognition and scores ---------------------------------------------------------------------


@dataclass
class Row:
    utterance: str
    condition: str
    kind: str
    snr_db: float | None
    system: str
    reference: str
    hypothesis: str
    errors: WordErrors
    seconds: float
    audio_s: float
    rejected: str | None
    no_speech_prob: float
    avg_logprob: float | None


def recognise(transcriber: Transcriber, config: AppConfig, utterance: str, condition: str,
              kind: str, snr_db: float | None, system: str, reference: str,
              samples: np.ndarray, sample_rate: int = ASR_SR) -> Row:
    result = transcriber.transcribe(AudioBuffer(samples.reshape(-1, 1), sample_rate))
    silence = kind.startswith("silence")
    errors = word_errors("" if silence else normalize(reference), normalize(result.text),
                         normalized=True)
    return Row(utterance, condition, kind, snr_db, system, "" if silence else reference,
               result.text, errors, result.elapsed_s, samples.size / sample_rate,
               reject_reason(result, config.asr.reject), result.no_speech_prob,
               result.avg_logprob)


def summarise(rows: Iterable[Row]) -> dict[str, dict[str, dict[str, Any]]]:
    """``{condition: {system: {...}}}``; ``accepted`` is the share of results that would have
    become a question (for ``silence`` conditions it should be 0)."""
    groups: dict[tuple[str, str], list[Row]] = {}
    for row in rows:
        groups.setdefault((row.condition, row.system), []).append(row)
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for (condition, system), items in groups.items():
        e = total(r.errors for r in items)
        out.setdefault(condition, {})[system] = {
            "n": len(items), "wer": e.wer, "substitutions": e.substitutions,
            "deletions": e.deletions, "insertions": e.insertions, "words": e.words,
            "seconds_mean": float(np.mean([r.seconds for r in items])),
            "seconds_p95": float(np.percentile([r.seconds for r in items], 95)),
            "audio_s_mean": float(np.mean([r.audio_s for r in items])),
            "rejected": float(np.mean([r.rejected is not None for r in items])),
            "accepted": float(np.mean([r.rejected is None for r in items])),
        }
    return out


def pooled(summary: dict, system: str, conditions: Iterable[str]) -> float:
    """Mean WER over conditions (every condition counts the same)."""
    return float(np.mean([summary[c][system]["wer"] for c in conditions]))


def noisy(summary: dict) -> list[str]:
    return [c for c in summary if c.endswith("dB")]


def bootstrap_difference(rows: Sequence[Row], condition: str, a: str, b: str, *,
                         samples: int = 2000, seed: int = 0) -> dict[str, float]:
    """WER(a) - WER(b) on one condition, with the 95 % interval of a paired bootstrap over the
    utterances (both systems always on the same ones)."""
    pairs: dict[str, dict[str, WordErrors]] = {}
    for r in rows:
        if r.condition == condition and r.system in (a, b):
            pairs.setdefault(r.utterance, {})[r.system] = r.errors
    both = [p for p in pairs.values() if a in p and b in p]
    ea = np.array([p[a].errors for p in both], dtype=float)
    eb = np.array([p[b].errors for p in both], dtype=float)
    words = np.array([p[a].words for p in both], dtype=float)
    index = np.random.default_rng(seed).integers(len(both), size=(samples, len(both)))
    diffs = (ea - eb)[index].sum(-1) / words[index].sum(-1)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"difference": float((ea.sum() - eb.sum()) / words.sum()), "low": float(low),
            "high": float(high), "n": len(both)}


# --- the choices (dev-clean) --------------------------------------------------------------------


def with_asr(config: AppConfig, **changes: Any) -> AppConfig:
    return dataclasses.replace(config, asr=dataclasses.replace(config.asr, **changes))


def load_model(config: AppConfig, device: str | None = None) -> Transcriber:
    from soundspy.asr.models import model_folder
    from soundspy.asr.whisper import WhisperTranscriber

    t = WhisperTranscriber(model_folder(config), config.asr, device=device)
    t.start()
    return t


def measure_model(config: AppConfig, speech_5s: np.ndarray) -> dict[str, Any]:
    """Card memory (the growth, after a 30 s utterance) and the median time for a 5 s
    utterance, on the graphics card and on the CPU."""
    import gc

    from soundspy.engine.resources import device_memory_mb

    out: dict[str, Any] = {}
    audio = AudioBuffer(speech_5s.reshape(-1, 1), ASR_SR)
    long = AudioBuffer(np.tile(speech_5s, 6)[:30 * ASR_SR].reshape(-1, 1), ASR_SR)
    for device in ("cuda", "cpu"):
        gc.collect()
        before = device_memory_mb()
        t = load_model(config, device)
        times = [t.transcribe(audio).elapsed_s for _ in range(9)]
        out[f"{device}_s"] = float(np.median(times))
        if device == "cuda" and before is not None:
            t.transcribe(long)
            out["vram_mb"] = round(device_memory_mb()["used"] - before["used"], 1)
        del t
    gc.collect()
    return out


def _score(config: AppConfig, transcriber: Transcriber, cases: list, systems: Iterable[str]
           ) -> list[Row]:
    systems = tuple(systems)
    return [recognise(transcriber, config, spec.clip.id, spec.condition, spec.kind, spec.snr_db,
                      name, spec.clip.text, audio[name])
            for spec, audio in cases for name in systems]


def choose_model(table: dict[str, dict[str, Any]]) -> str:
    """Rule 1 (module docstring)."""
    fits = {k: v for k, v in table.items()
            if v.get("vram_mb", 0.0) <= MAX_VRAM_MB and v["cuda_s"] <= MAX_SECONDS}
    if not fits:
        raise AsrEvaluationError("no model fits the memory and time limits")
    best = min(v["pooled_wer"] for v in fits.values())
    tied = {k: v for k, v in fits.items() if v["pooled_wer"] <= best + TIE}
    return min(tied, key=lambda k: tied[k]["cuda_s"])


def choose_enhancement(table: dict[str, dict[str, float]], raw_clean: float) -> str:
    """Rule 2: ``{system: {pooled_wer, clean_wer}}`` -> system."""
    allowed = {k: v for k, v in table.items() if v["clean_wer"] <= raw_clean + MAX_CLEAN_COST}
    pool = allowed or table
    return min(pool, key=lambda k: pool[k]["pooled_wer"])


def choose_variants(variants: dict[str, dict[str, Any]]) -> tuple[bool, int]:
    """Rule 3: ``(vad_filter, beam_size)``."""
    d, vad, beam = variants["default"], variants["vad"], variants["beam_1"]
    use_vad = vad["pooled_wer"] < d["pooled_wer"] - TIE
    fast = (beam["pooled_wer"] <= d["pooled_wer"] + TIE / 2
            and beam["seconds_mean"] < d["seconds_mean"])
    return bool(use_vad), 1 if fast else 5


def tune(config: AppConfig, *, n: int | None = None, workers: int = 4,
         progress: Progress = print) -> dict[str, Any]:
    from soundspy.data.mixtures import ClipLibrary

    ev = config.asr.evaluation
    library = ClipLibrary.from_config(config)
    clips = choose(read_utterances(_librispeech(config), SUBSETS["val"], ev.utterance_s),
                   n or ev.n_tune, ev.seed)
    specs = make_specs(library, clips, "val", ev.tune_snrs_db, ev.seed)
    progress(f"dev-clean: {len(clips)} utterances, {len(specs)} cases; preparing the audio ...")
    started = time.perf_counter()
    cases = []
    grid = [enhancement_name(a, gate) for gate in (False, True) for a in ev.tune_attenuations_db]
    for item in prepared(config, specs, grid, baseline=False, workers=workers):
        cases.append(item)
        if len(cases) % 200 == 0:
            progress(f"  {len(cases)}/{len(specs)} ({time.perf_counter() - started:.0f} s)")
    middle = enhancement_name(
        sorted(ev.tune_attenuations_db)[len(ev.tune_attenuations_db) // 2], False)
    speech_cases = [c for c in cases if not c[0].kind.startswith("silence")]
    quiet_cases = [c for c in cases if c[0].kind.startswith("silence")]
    sample = next(a["raw"] for s, a in cases
                  if s.kind == "clean" and a["raw"].size >= 5 * ASR_SR)[:5 * ASR_SR]
    result: dict[str, Any] = {"split": "dev-clean", "n": len(clips), "middle": middle,
                              "rules": {"tie": TIE, "max_clean_cost": MAX_CLEAN_COST,
                                        "max_vram_mb": MAX_VRAM_MB, "max_seconds": MAX_SECONDS}}

    # 1. the model
    models: dict[str, Any] = {}
    for name in config.asr.models:
        cfg = with_asr(config, model=name, model_dir=None, vad_filter=False, beam_size=5)
        info = measure_model(cfg, sample)
        summary = summarise(_score(cfg, load_model(cfg), speech_cases, ("raw", middle)))
        where = noisy(summary)
        models[name] = {**info, "pooled_wer": pooled(summary, middle, where),
                        "pooled_wer_raw": pooled(summary, "raw", where),
                        "clean_wer": summary["clean"][middle]["wer"],
                        "clean_wer_raw": summary["clean"]["raw"]["wer"], "summary": summary}
        progress(f"  {name}: WER {pct(models[name]['pooled_wer'])} % enhanced, "
                 f"{pct(models[name]['pooled_wer_raw'])} % raw; {info} "
                 f"({time.perf_counter() - started:.0f} s)")
    result.update(models=models, model=choose_model(models))
    base = with_asr(config, model=result["model"], model_dir=None, vad_filter=False, beam_size=5)

    # 2. the enhancement
    summary = summarise(_score(base, load_model(base), speech_cases, ("raw", *grid)))
    table = {s: {"pooled_wer": pooled(summary, s, noisy(summary)),
                 "clean_wer": summary["clean"][s]["wer"]} for s in grid}
    system = choose_enhancement(table, summary["clean"]["raw"]["wer"])
    result.update(enhancements=table, enhancement_summary=summary, enhancement=system)
    progress(f"  enhancement: {system}; "
             + ", ".join(f"{s} {pct(v['pooled_wer'], 2)}" for s, v in table.items()))

    # 3. voice detection and beam, with the chosen enhancement
    variants: dict[str, Any] = {}
    for label, changes in (("default", {}), ("vad", {"vad_filter": True}),
                           ("beam_1", {"beam_size": 1})):
        cfg = with_asr(base, **changes)
        s = summarise(_score(cfg, load_model(cfg), cases, (system,)))
        variants[label] = {
            "pooled_wer": pooled(s, system, noisy(s)), "clean_wer": s["clean"][system]["wer"],
            "seconds_mean": float(np.mean([s[c][system]["seconds_mean"] for c in noisy(s)])),
            "silence_accepted": {c: s[c][system]["accepted"] for c in s
                                 if c.startswith("silence")}}
        progress(f"  {label}: {variants[label]}")
    use_vad, beam = choose_variants(variants)
    result.update(variants=variants, vad_filter=use_vad, beam_size=beam)

    # what the rejection thresholds have to separate: noise alone against speech
    final = with_asr(base, vad_filter=use_vad, beam_size=beam)
    transcriber = load_model(final)
    result["rejection"] = rejection_table(
        _score(final, transcriber, quiet_cases, ("raw", system)),
        _score(final, transcriber, speech_cases, ("raw", system)))
    result["seconds"] = round(time.perf_counter() - started, 1)
    return result


def rejection_table(quiet: list[Row], speech: list[Row]) -> dict[str, Any]:
    def points(rows: list[Row]) -> list[list[Any]]:
        return [[r.condition, r.system, r.hypothesis, r.no_speech_prob, r.avg_logprob,
                 r.rejected] for r in rows]

    return {
        "noise_only": {"n": len(quiet), "results": points(quiet),
                       "accepted": float(np.mean([r.rejected is None for r in quiet]))},
        "speech": {"n": len(speech), "results": points([r for r in speech if r.rejected]),
                   "rejected": float(np.mean([r.rejected is not None for r in speech])),
                   "by_condition": {c: {s: v["rejected"] for s, v in systems.items()}
                                    for c, systems in summarise(speech).items()}},
    }


def _librispeech(config: AppConfig) -> Path:
    return Path(config.paths["external"]) / "librispeech" / "LibriSpeech"


# --- the report's numbers (test-clean) ----------------------------------------------------------


def evaluate(config: AppConfig, *, split: str = "test", n: int | None = None, workers: int = 4,
             baseline: bool = True, progress: Progress = print
             ) -> tuple[dict[str, Any], list[Row]]:
    """The configured recogniser on every system and condition."""
    from soundspy.asr.whisper import load_transcriber
    from soundspy.data.mixtures import ClipLibrary

    ev = config.asr.evaluation
    library = ClipLibrary.from_config(config)
    clips = choose(read_utterances(_librispeech(config), SUBSETS[split], ev.utterance_s),
                   n or ev.n, ev.seed)
    specs = make_specs(library, clips, split, ev.snrs_db, ev.seed)
    transcriber = load_transcriber(config)
    transcriber.start()
    chosen = configured_enhancement(config)
    enhancements = sorted({*(enhancement_name(a, True) for a in ev.attenuations_db), chosen})
    progress(f"{SUBSETS[split]}: {len(clips)} utterances, {len(specs)} cases; "
             f"{transcriber.name} on {transcriber.device}; enhancement {chosen}")
    rows: list[Row] = []
    started = time.perf_counter()
    for done, (spec, audio) in enumerate(prepared(config, specs, enhancements, baseline=baseline,
                                                  workers=workers), 1):
        for name, samples in audio.items():
            if spec.kind.startswith("silence") and name not in ("raw", chosen):
                continue
            rows.append(recognise(transcriber, config, spec.clip.id, spec.condition, spec.kind,
                                  spec.snr_db, name, spec.clip.text, samples))
        if done % 200 == 0:
            progress(f"  {done}/{len(specs)} cases ({time.perf_counter() - started:.0f} s)")
    summary = summarise(rows)
    result = {
        "split": SUBSETS[split], "n": len(clips), "model": transcriber.name,
        "device": transcriber.device, "chosen": chosen,
        "settings": {"beam_size": config.asr.beam_size, "vad_filter": config.asr.vad_filter,
                     "temperatures": list(config.asr.temperatures),
                     "hotwords": list(config.asr.hotwords),
                     "evaluation": dataclasses.asdict(ev)},
        "summary": summary,
        "differences": {c: bootstrap_difference(rows, c, chosen, "raw")
                        for c in (*noisy(summary), "clean")},
        "seconds": round(time.perf_counter() - started, 1)}
    return result, rows


# --- files and tables ---------------------------------------------------------------------------

NAMES = {"raw": "raw", "baseline": "Baseline"}


def experiment_dir(config: AppConfig, name: str = "asr") -> Path:
    return Path(config.paths["experiments"]) / name


def pct(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{100 * value:.{digits}f}"


def system_name(system: str) -> str:
    if not system.startswith("enh_"):
        return NAMES.get(system, system)
    attenuation, gate = parse_enhancement(system)
    return f"enhanced {attenuation:g} dB" + (" + gate" if gate else "")


def ordered_systems(found: Iterable[str]) -> list[str]:
    found = list(found)
    enhanced = sorted((s for s in found if s.startswith("enh_")),
                      key=lambda s: parse_enhancement(s)[::-1])
    return [s for s in ("raw", "baseline") if s in found] + enhanced


def format_result(result: dict[str, Any]) -> str:
    summary, chosen = result["summary"], result["chosen"]
    systems = ordered_systems(summary["clean"])
    lines = [f"# Speech recognition in noise ({result['split']}, {result['n']} utterances)", "",
             f"{result['model']} on {result['device']}; chosen: {system_name(chosen)}. Word "
             "error rate in %, lower is better.", "",
             "| condition | " + " | ".join(system_name(s) for s in systems)
             + " | chosen - raw (95 % interval) |", "|---|" + "---|" * (len(systems) + 1)]
    for condition in [c for c in summary if not c.startswith("silence")]:
        d = result["differences"][condition]
        cells = [pct(summary[condition][s]["wer"]) for s in systems]
        lines.append(f"| {condition} | " + " | ".join(cells)
                     + f" | {100 * d['difference']:+.1f} ({100 * d['low']:+.1f} .. "
                       f"{100 * d['high']:+.1f}) |")
    quiet = [c for c in summary if c.startswith("silence")]
    if quiet:
        lines += ["", "Noise alone (no speech): share of results taken for a question (%)", "",
                  "| condition | raw | chosen |", "|---|---|---|"]
        lines += [f"| {c.removeprefix('silence_')} alone | {pct(summary[c]['raw']['accepted'])} | "
                  f"{pct(summary[c][chosen]['accepted'])} |" for c in quiet]
    used = [summary[c][chosen] for c in noisy(summary)]
    lines += ["", f"Recognition time (chosen): mean "
              f"{np.mean([c['seconds_mean'] for c in used]):.2f} s, p95 up to "
              f"{np.max([c['seconds_p95'] for c in used]):.2f} s, for "
              f"{np.mean([c['audio_s_mean'] for c in used]):.1f} s of audio on average.", ""]
    return "\n".join(lines)


def format_tuning(result: dict[str, Any]) -> str:
    lines = [f"# Choices on {result['split']} ({result['n']} utterances)", "",
             f"WER in %. Noisy = mean over the conditions with noise; enhanced = "
             f"{system_name(result['middle'])}.", "",
             "| model | noisy, enhanced | noisy, raw | clean, enhanced | clean, raw | "
             "5 s on the GPU (s) | on the CPU (s) | VRAM (MB) |",
             "|---|---|---|---|---|---|---|---|"]
    for name, m in result["models"].items():
        mark = " **(chosen)**" if name == result["model"] else ""
        lines.append(f"| {name}{mark} | {pct(m['pooled_wer'])} | {pct(m['pooled_wer_raw'])} | "
                     f"{pct(m['clean_wer'])} | {pct(m['clean_wer_raw'])} | {m['cuda_s']:.2f} | "
                     f"{m['cpu_s']:.2f} | {m.get('vram_mb', float('nan')):.0f} |")
    raw = result["enhancement_summary"]
    lines += ["", "| enhancement | noisy | clean |", "|---|---|---|",
              f"| raw | {pct(pooled(raw, 'raw', noisy(raw)))} | "
              f"{pct(raw['clean']['raw']['wer'])} |"]
    for name, row in result["enhancements"].items():
        mark = " **(chosen)**" if name == result["enhancement"] else ""
        lines.append(f"| {system_name(name)}{mark} | {pct(row['pooled_wer'])} | "
                     f"{pct(row['clean_wer'])} |")
    lines += ["", "| variant | noisy | clean | mean time (s) | noise alone taken for speech (%) |",
              "|---|---|---|---|---|"]
    for name, v in result["variants"].items():
        accepted = ", ".join(f"{c.removeprefix('silence_')} {pct(a)}"
                             for c, a in v["silence_accepted"].items())
        lines.append(f"| {name} | {pct(v['pooled_wer'])} | {pct(v['clean_wer'])} | "
                     f"{v['seconds_mean']:.2f} | {accepted} |")
    lines += ["", f"Chosen: {result['model']}, {system_name(result['enhancement'])}, VAD "
              f"{'on' if result['vad_filter'] else 'off'}, beam {result['beam_size']}.", ""]
    return "\n".join(lines)


def save_rows(path: Path, rows: Sequence[Row]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["utterance", "condition", "system", "substitutions", "deletions",
                         "insertions", "words", "seconds", "audio_s", "rejected",
                         "no_speech_prob", "avg_logprob", "reference", "hypothesis"])
        for r in rows:
            e = r.errors
            writer.writerow([r.utterance, r.condition, r.system, e.substitutions, e.deletions,
                             e.insertions, e.words, round(r.seconds, 4), round(r.audio_s, 2),
                             r.rejected or "", r.no_speech_prob, r.avg_logprob, r.reference,
                             r.hypothesis])


def run_tuning(config: AppConfig, *, n: int | None = None, name: str = "asr", workers: int = 4,
               progress: Progress = print) -> dict[str, Any]:
    result = tune(config, n=n, workers=workers, progress=progress)
    folder = experiment_dir(config, name)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "tuning.json", result)
    (folder / "tuning.md").write_text(format_tuning(result), encoding="utf-8", newline="\n")
    return {**result, "path": folder}


def run_evaluation(config: AppConfig, *, split: str = "test", n: int | None = None,
                   name: str = "asr", workers: int = 4, baseline: bool = True,
                   progress: Progress = print) -> dict[str, Any]:
    result, rows = evaluate(config, split=split, n=n, workers=workers, baseline=baseline,
                            progress=progress)
    folder = experiment_dir(config, name)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "metrics.json", result)
    (folder / "metrics.md").write_text(format_result(result), encoding="utf-8", newline="\n")
    save_rows(folder / "per_utterance.csv", rows)
    return {**result, "path": folder}


# --- counting again (step 10) -------------------------------------------------------------------


def read_rows(path: Path, *, strict: bool = False) -> list[Row]:
    """The rows ``save_rows`` wrote, their errors counted again from the two texts."""
    rows = []
    with Path(path).open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            kind, _, ratio = r["condition"].removesuffix(" dB").partition(" ")
            rows.append(Row(
                r["utterance"], r["condition"], kind, float(ratio) if ratio else None,
                r["system"], r["reference"], r["hypothesis"],
                word_errors(r["reference"], r["hypothesis"], strict=strict),
                float(r["seconds"]), float(r["audio_s"]), r["rejected"] or None,
                float(r["no_speech_prob"]),
                float(r["avg_logprob"]) if r["avg_logprob"] else None))
    return rows


def rescore(config: AppConfig, name: str = "asr") -> dict[str, Any]:
    """Count the stored transcripts again with today's rules (``asr/wer.py``) and rewrite the
    tables; nothing is recognised again, so only the counting changes. Returns old and new."""
    import json

    from soundspy.training.real_asr import errors_of, format_real

    folder = experiment_dir(config, name)
    compared: dict[str, Any] = {}
    jobs = [(folder / "per_utterance.csv", folder / "metrics.json", format_result),
            *((p.with_suffix(".csv"), p, format_real) for p in sorted(folder.glob("real_*.json")))]
    for table, target, formatter in jobs:
        if not table.is_file() or not target.is_file():
            continue
        result = json.loads(target.read_text(encoding="utf-8"))
        before, rows = summarise(read_rows(table, strict=True)), read_rows(table)
        after = summarise(rows)
        result["summary"] = after
        if "differences" in result:
            result["differences"] = {c: bootstrap_difference(rows, c, result["chosen"], "raw")
                                     for c in result["differences"]}
        if "errors" in result:
            result["errors"] = errors_of(rows, result["chosen"])
        write_json(target, result)
        target.with_suffix(".md").write_text(formatter(result), encoding="utf-8", newline="\n")
        compared[target.stem] = {
            "chosen": result["chosen"],
            "wer": {c: {s: {"old": before[c][s]["wer"], "new": after[c][s]["wer"]}
                        for s in after[c]} for c in after if not c.startswith("silence")}}
    if not compared:
        raise AsrEvaluationError(f"no stored transcripts in {folder}")
    text = format_rescoring(compared)
    (folder / "rescoring.md").write_text(text, encoding="utf-8", newline="\n")
    return {"compared": compared, "text": text, "path": folder / "rescoring.md"}


def format_rescoring(compared: dict[str, Any]) -> str:
    lines = ["# The same transcripts, counted with the old and the new rules", "",
             "Word error rate in %. New (step 10): units (\"gigabytes\" = \"GB\") and compounds "
             "(\"back-end\" = \"backend\") are not errors. Nothing was recognised again."]
    for name, item in compared.items():
        chosen = item["chosen"]
        lines += ["", f"## {name}", "",
                  f"| condition | raw, old | raw, new | {system_name(chosen)}, old | "
                  f"{system_name(chosen)}, new |", "|---|---|---|---|---|"]
        table = dict(item["wer"])
        conditions = [c for c in table if c.endswith("dB")]
        if conditions:
            table["all noisy"] = {s: {k: float(np.mean([table[c][s][k] for c in conditions]))
                                      for k in ("old", "new")} for s in ("raw", chosen)}
        for condition, systems in table.items():
            lines.append(f"| {condition} | " + " | ".join(
                pct(systems[s][k]) for s in ("raw", chosen) for k in ("old", "new")) + " |")
    return "\n".join([*lines, ""])
