"""``soundspy evaluate``: score the detection model or an extraction method.

    soundspy evaluate detection [--experiment det_mn10_v1] [--split test|val]
    soundspy evaluate gate [--checkpoint experiments/tse_waveformer_v2/checkpoints/best.pt]
    soundspy evaluate extraction --method mask_baseline [--split test] [--n 500]
                                 [--sample-rate 48000] [--name ext_neural_tse_v2]
                                 [--no-reverb] [--no-benchmarks]
    soundspy evaluate extraction --method hybrid [--benchmark real [--session ID[+ID]]
                                 [--name ext_hybrid_07d] [--role tuning|held-out]
                                 [--max-seconds S]]
    soundspy evaluate hybrid-gate [--n 200] [--bench-n 40]
    soundspy evaluate speech-gate --session ID [--n 1000] [--bench-n 40]
    soundspy evaluate speech-gate --check
    soundspy evaluate asr [--tune] [--split test|val] [--n 300] [--workers 4] [--no-baseline]
    soundspy evaluate asr --benchmark real [--session ID] [--role tuning|held-out]
    soundspy evaluate asr --rescore
    soundspy evaluate llm [--models qwen3.5-4b,granite4.1-3b] [--rescore]
    soundspy evaluate llm --score-review
    soundspy evaluate tools [--part routing|system|search] [--split dev|test|other] [--runs 3]
                            [--fresh]
    soundspy evaluate e2e [--part asr|answers|web] [--workers 2]
    soundspy evaluate voice [--part speed|names]

**detection** scores the trained model against the zero-shot baseline, writes
``experiments/<name>/metrics.json`` and prints a per-class table (without a trained checkpoint
only the zero-shot baseline is scored).

**extraction** (step 06) runs five systems over the same seeded subset of recipes (no processing,
the baseline with the offline / live / true activity, and the ideal-ratio-mask upper bound),
writes ``experiments/ext_<method>/`` (``metrics.json``, ``metrics.md``, ``per_recipe.csv``) and
renders listening examples to ``outputs/eval/ext_<method>/``.

**gate** (step 07b) tries a grid of output-gate settings on the validation set with the neural
model (default: ``extraction.neural_tse.checkpoint``) and writes ``gate_tuning.json`` / ``.md``
next to the checkpoint's experiment.

**hybrid** (step 07c): ``--method hybrid`` scores the hybrid extractor and its parts (see
``training/evaluate_hybrid.py``) on the test recipes and benchmarks; ``--benchmark real`` instead
scores the real-room benchmark the owner recorded (``soundspy record-benchmark``).
**hybrid-gate** tries the ``tuning`` grid of ``hybrid.yaml`` on validation recipes and writes
``experiments/ext_hybrid/gate_tuning.json`` / ``.md``.

**speech-gate** (step 07d, ``training/evaluate_speech_gate.py``): ``--session`` tunes the
speech-route gate (``speech_tuning`` of ``hybrid.yaml``) on validation recipes and that real-room
**tuning** session; ``--check`` scores the configured gate on the test set's Speech-selected
benchmarks. Both write to ``experiments/ext_hybrid_07d/``.

**asr** (step 09, ``training/evaluate_asr.py``): the word error rate of the speech recognition on
LibriSpeech in music and other noise, with and without the enhancement. ``--tune`` makes the
choices on dev-clean; without it the configured system is scored on test-clean. ``--benchmark
real`` scores the prompts recorded with ``soundspy record-asr-benchmark``
(``training/real_asr.py``). Results in ``experiments/asr/``. ``--rescore`` counts the stored
transcripts again after a change of the counting rules (``asr/wer.py``).

**llm** (step 10, ``training/evaluate_llm.py``): the candidate language models of
``configs/llm/default.yaml`` that are installed in Ollama answer ``configs/llm/eval.yaml``.
Results in ``experiments/llm/``, the owner's blind review in ``outputs/eval/llm/review.md``;
``--score-review`` merges the scores written there and chooses, ``--rescore`` applies changed
patterns to the stored answers.

**tools** (step 11, ``training/evaluate_tools.py``): does the assistant choose the right tool (the
model alone against the hybrid router), are its answers about this computer true, are the web
answers right and supported by the pages they cite? ``search`` uses the real internet;
``--fresh`` ignores stored search results (for measuring the time). Results in
``experiments/tools/``.

**e2e** (step 13, ``training/evaluate_e2e.py``): the owner's recorded prompts in noise through the
whole assistant, with and without the enhancement: word errors, right way, right answer. ``web``
asks the three web questions with the real search. Results in ``experiments/e2e/``.

**voice** (step 13, ``training/evaluate_voice.py``): how fast the assistant's voice computes, and
what the second look at names ("Cluj") changes in recognition. Results in ``experiments/tts/`` and
``experiments/asr/names.json``.
"""

from __future__ import annotations

import argparse
import math

NAME = "evaluate"
HELP = "evaluate detection, extraction, recognition, language models, tools, voice, or all at once"


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(NAME, help=HELP, description=HELP)
    parser.add_argument("task", choices=("detection", "extraction", "gate", "hybrid-gate",
                                         "speech-gate", "asr", "llm", "tools", "e2e",
                                         "voice"))
    parser.add_argument("--tune", action="store_true",
                        help="asr: choose model, enhancement, VAD and beam on dev-clean")
    parser.add_argument("--rescore", action="store_true",
                        help="asr, llm: score the stored transcripts / answers again")
    parser.add_argument("--models", default=None,
                        help="llm: which models, separated by commas (default: all installed)")
    parser.add_argument("--score-review", action="store_true",
                        help="llm: merge the owner's scores from the blind review and choose")
    parser.add_argument("--no-baseline", action="store_true",
                        help="asr: skip the Baseline enhancement (faster)")
    parser.add_argument("--checkpoint", default=None,
                        help="gate: the neural model (default: extraction.neural_tse.checkpoint)")
    parser.add_argument("--experiment", default=None, help="experiment name (default from config)")
    parser.add_argument("--split", choices=("val", "test", "dev", "other"), default="test",
                        help="which part of the data (dev, other: tools)")
    parser.add_argument("--part", choices=("all", "routing", "system", "search", "asr", "answers",
                                           "web", "speed", "names"), default="all",
                        help="tools: routing, system or search; e2e: asr, answers or web; voice: "
                             "speed or names")
    parser.add_argument("--runs", type=int, default=3,
                        help="tools: how often every routing and system question is asked")
    parser.add_argument("--fresh", action="store_true",
                        help="tools: do not use stored search results and pages")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="only the first N recipes")
    parser.add_argument("--method", choices=("mask_baseline", "neural_tse", "hybrid"),
                        default="mask_baseline",
                        help="extraction: mask_baseline = the five step-06 systems; neural_tse = "
                             "those plus the neural extractor, also on a reverberant copy; "
                             "hybrid = the baseline systems plus the hybrid and its parts")
    parser.add_argument("--benchmark", choices=("real",), default=None,
                        help="extraction (hybrid) and asr: the owner's real-room recordings "
                             "instead of the synthetic sets")
    parser.add_argument("--session", default=None,
                        help="--benchmark real: the recording session (default: the newest; "
                             "several joined by +); "
                             "speech-gate: the tuning session")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="--benchmark real: only the first seconds of every take")
    parser.add_argument("--role", choices=("tuning", "held-out"), default=None,
                        help="--benchmark real: what the session is used for (stored)")
    parser.add_argument("--check", action="store_true",
                        help="speech-gate: the test check instead of the tuning")
    parser.add_argument("--bench-n", type=int, default=40,
                        help="hybrid-gate: recipes per validation pair benchmark")
    parser.add_argument("--n", type=int, default=None,
                        help="extraction: number of recipes (default from config)")
    parser.add_argument("--sample-rate", type=int, default=None,
                        help="extraction: processing rate (default from config)")
    parser.add_argument("--name", default=None,
                        help="extraction: experiment / examples folder (default ext_<method>)")
    parser.add_argument("--no-reverb", action="store_true",
                        help="extraction, neural_tse: skip the reverberant copy")
    parser.add_argument("--no-benchmarks", action="store_true",
                        help="extraction, neural_tse: skip the benchmark sets")
    parser.set_defaults(handler=run)


def _f(x: float) -> str:
    return "  -  " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def format_table(result: dict, labels: list[str]) -> str:
    models = [m for m in ("fine_tuned", "zero_shot") if m in result]
    head = f"{'class':<13}" + "".join(f"{m + ' AP':>15}{'F1':>7}{'P':>7}{'R':>7}" for m in models)
    lines = [head, "-" * len(head)]
    for lab in labels:
        cells = ""
        for m in models:
            c = result[m]["per_class"][lab]
            cells += (f"{_f(c['ap']):>15}{_f(c.get('f1')):>7}{_f(c.get('precision')):>7}"
                      f"{_f(c.get('recall')):>7}")
        pos = result[models[0]]["per_class"][lab]["positives"]
        lines.append(f"{lab:<13}{cells}   ({pos} positive windows)")
    cells = "".join(f"{_f(result[m]['map']):>15}{_f(result[m].get('f1')):>7}"
                    f"{_f(result[m].get('precision')):>7}{_f(result[m].get('recall')):>7}"
                    for m in models)
    lines.append(f"{'macro / mAP':<13}{cells}")
    return "\n".join(lines)


def run_extraction(args: argparse.Namespace) -> int:
    from soundspy.config import ConfigError, load_config
    from soundspy.data.mixtures import RecipeError
    from soundspy.data.prepare import PrepareError
    from soundspy.training.evaluate_extraction import (
        ExtractionEvalError,
        evaluate_extraction,
        format_markdown,
    )

    try:
        config = load_config()
        result = evaluate_extraction(config, args.method, args.split, n=args.n,
                                     sample_rate=args.sample_rate, device=args.device,
                                     name=args.name,
                                     reverberant=False if args.no_reverb else None,
                                     benchmarks=False if args.no_benchmarks else None,
                                     progress=lambda m: print(m, flush=True))
    except (ConfigError, ExtractionEvalError, PrepareError, RecipeError, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    print()
    print(format_markdown(result, list(config.labels)))
    print(f"-> {result['experiment_dir']}")
    if result["examples_dir"]:
        print(f"listening examples -> {result['examples_dir']}")
    return 0


def run_gate(args: argparse.Namespace) -> int:
    from pathlib import Path

    from soundspy.config import ConfigError, load_config
    from soundspy.data.cache import CacheError
    from soundspy.extraction.neural_tse import NeuralUnavailable
    from soundspy.training.tune_gate import format_table
    from soundspy.training.tune_gate import run as tune

    try:
        config = load_config()
        checkpoint = (Path(args.checkpoint) if args.checkpoint
                      else config.extraction.neural_tse.checkpoint)
        if checkpoint is None:
            raise ConfigError("no neural checkpoint configured: pass --checkpoint")
        result = tune(config, checkpoint, args.device, n=args.n,
                      progress=lambda m: print(m, flush=True))
    except (ConfigError, CacheError, NeuralUnavailable, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    print(format_table(result))
    chosen = result["chosen"]
    print("chosen (strongest suppression costing <= 0.3 dB SI-SDRi):",
          chosen["gate"] if chosen else "none")
    print(f"-> {result['path']}")
    return 0


def run_hybrid_gate(args: argparse.Namespace) -> int:
    from soundspy.config import ConfigError, load_config
    from soundspy.training.evaluate_hybrid import format_table
    from soundspy.training.evaluate_hybrid import run_tuning as tune

    try:
        config = load_config()
        result = tune(config, args.device, n=args.n or 200, bench_n=args.bench_n,
                      progress=lambda m: print(m, flush=True))
    except (ConfigError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    print(format_table(result))
    chosen = result["chosen"]
    print(f"chosen (strongest suppression costing <= {result['max_cost_db']:g} dB SI-SDRi, "
          "live detector):", chosen["gate"] if chosen else "none")
    print(f"-> {result['path']}")
    return 0


def run_real(args: argparse.Namespace) -> int:
    from soundspy.config import ConfigError, load_config
    from soundspy.training.real_benchmark import RealBenchmarkError, evaluate_real, format_real

    try:
        config = load_config()
        result = evaluate_real(config, session=args.session, device=args.device,
                               name=args.name or "ext_hybrid", role=args.role,
                               max_seconds=args.max_seconds,
                               progress=lambda m: print(m, flush=True))
    except (ConfigError, RealBenchmarkError, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    print(format_real(result))
    print(f"-> {result['path']}")
    return 0


def run_speech_gate(args: argparse.Namespace) -> int:
    from soundspy.config import ConfigError, load_config
    from soundspy.training import evaluate_speech_gate as esg
    from soundspy.training.real_benchmark import RealBenchmarkError

    progress = lambda m: print(m, flush=True)  # noqa: E731
    try:
        config = load_config()
        if args.check:
            result = esg.run_check(config, args.device, progress=progress)
            print(esg.format_synthetic(result))
        else:
            if args.session is None:
                raise ValueError("speech-gate tuning needs --session (the tuning session)")
            result = esg.run_tuning(config, args.session, args.device, n=args.n or 1000,
                                    bench_n=args.bench_n, progress=progress)
            print(esg.format_tuning(result))
            chosen = result["chosen"]
            print("chosen:", chosen["gate"] if chosen else "none",
                  "warm-up:", result["chosen_warmup_ms"])
    except (ConfigError, RealBenchmarkError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    print(f"-> {result['path']}")
    return 0


def run_asr(args: argparse.Namespace) -> int:
    from soundspy.asr.base import AsrUnavailable
    from soundspy.config import ConfigError, configure_cache_env, load_config
    from soundspy.training import evaluate_asr as ea

    progress = lambda m: print(m, flush=True)  # noqa: E731
    try:
        config = load_config()
        configure_cache_env(config)
        name, workers = args.name or "asr", args.workers or 4
        if args.rescore:
            result = ea.rescore(config, name)
            print(result["text"])
        elif args.benchmark == "real":
            from soundspy.training.real_asr import format_real, run_real_asr

            result = run_real_asr(config, session=args.session, role=args.role, name=name,
                                  progress=progress)
            print(format_real(result))
        elif args.tune:
            result = ea.run_tuning(config, n=args.n, name=name, workers=workers,
                                   progress=progress)
            print(ea.format_tuning(result))
        else:
            result = ea.run_evaluation(config, split=args.split, n=args.n, name=name,
                                       workers=workers, baseline=not args.no_baseline,
                                       progress=progress)
            print(ea.format_result(result))
    except (ConfigError, AsrUnavailable, RuntimeError, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    print(f"-> {result['path']}")
    return 0


def run_llm(args: argparse.Namespace) -> int:
    from soundspy.asr.base import AsrUnavailable
    from soundspy.config import ConfigError, configure_cache_env, load_config
    from soundspy.llm.base import LLMError
    from soundspy.training import evaluate_llm as el

    try:
        config = load_config()
        configure_cache_env(config)
        name = args.name or "llm"
        if args.score_review:
            result = el.merge_review(config, name)
        elif args.rescore:
            result = el.rescore(config, name)
        else:
            keys = [k.strip() for k in args.models.split(",")] if args.models else None
            result = el.run_evaluation(config, keys=keys, name=name,
                                       progress=lambda m: print(m, flush=True))
    except (ConfigError, AsrUnavailable, LLMError, el.LlmEvaluationError, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    print()
    print(el.format_result(result))
    chosen = config.llm.models[result["chosen"]]
    print(f"{'chosen' if result['final'] else 'provisional choice'}: {chosen.title}")
    if result["chosen"] != config.llm.model:
        print(f"  the assistant uses {config.llm.models[config.llm.model].title}; to change it: "
              f"model: {result['chosen']} in configs/llm/default.yaml")
    print(f"-> {result['path']}")
    if "review" in result:
        print(f"blind review -> {result['review']}")
    return 0


def run_tools(args: argparse.Namespace) -> int:
    from soundspy.config import ConfigError, configure_cache_env, load_config
    from soundspy.llm.base import LLMError
    from soundspy.training import evaluate_tools as et

    try:
        config = load_config()
        configure_cache_env(config)
        result = et.run_evaluation(
            config, parts=et.PARTS if args.part == "all" else (args.part,), splits=(args.split,),
            runs=args.runs, fresh=args.fresh, name=args.name or "tools",
            progress=lambda m: print(m, flush=True))
    except (ConfigError, LLMError, et.ToolsEvaluationError) as exc:
        print(f"error: {exc}")
        return 1
    print()
    print(et.format_result(result))
    print(f"results: {result['path']}")
    return 0


def run_e2e(args: argparse.Namespace) -> int:
    from soundspy.asr.base import AsrUnavailable
    from soundspy.config import ConfigError, configure_cache_env, load_config
    from soundspy.llm.base import LLMError
    from soundspy.training import evaluate_e2e as e2e
    from soundspy.training.evaluate_asr import AsrEvaluationError
    from soundspy.training.evaluate_tools import ToolsEvaluationError

    try:
        config = load_config()
        configure_cache_env(config)
        result = e2e.run_evaluation(
            config, parts=e2e.PARTS if args.part == "all" else (args.part,),
            name=args.name or "e2e", workers=args.workers or 2,
            progress=lambda m: print(m, flush=True))
    except (ConfigError, AsrUnavailable, LLMError, e2e.E2eError, AsrEvaluationError,
            ToolsEvaluationError) as exc:
        print(f"error: {exc}")
        return 1
    print()
    print(e2e.format_result(result))
    print(f"results: {result['path']}")
    return 0


def run_voice(args: argparse.Namespace) -> int:
    from soundspy.asr.base import AsrUnavailable
    from soundspy.config import ConfigError, configure_cache_env, load_config
    from soundspy.training import evaluate_voice as ev
    from soundspy.tts.speech import voice_missing

    try:
        config = load_config()
        configure_cache_env(config)
        if missing := voice_missing(config):
            print(f"error: {missing}")
            return 1
        result = ev.run_evaluation(config, parts=ev.PARTS if args.part == "all" else (args.part,))
    except (ConfigError, AsrUnavailable) as exc:
        print(f"error: {exc}")
        return 1
    print(ev.format_result(result))
    return 0


def run(args: argparse.Namespace) -> int:
    parts = {"tools": ("routing", "system", "search"), "e2e": ("asr", "answers", "web"),
             "voice": ("speed", "names")}
    if args.part != "all" and args.part not in parts.get(args.task, ()):
        print(f"error: --part {args.part} does not belong to `evaluate {args.task}`")
        return 2
    if args.task == "e2e":
        return run_e2e(args)
    if args.task == "voice":
        return run_voice(args)
    if args.task == "tools":
        return run_tools(args)
    if args.split in ("dev", "other"):
        print(f"error: --split {args.split} belongs to `evaluate tools`")
        return 2
    if args.task == "llm":
        return run_llm(args)
    if args.task == "asr":
        return run_asr(args)
    if args.task == "extraction" and args.benchmark == "real":
        return run_real(args)
    if args.task == "extraction":
        return run_extraction(args)
    if args.task == "gate":
        return run_gate(args)
    if args.task == "hybrid-gate":
        return run_hybrid_gate(args)
    if args.task == "speech-gate":
        return run_speech_gate(args)

    from soundspy.config import ConfigError, load_config
    from soundspy.data.mixtures import RecipeError
    from soundspy.data.prepare import PrepareError
    from soundspy.training.datasets import LoaderStalled
    from soundspy.training.evaluate import EvaluationError, evaluate_detection

    try:
        config = load_config()
        name = args.experiment or config.detection.training.name
        result = evaluate_detection(config, name, args.split, device=args.device,
                                    workers=args.workers, limit=args.limit,
                                    progress=lambda m: print(m, flush=True))
    except (ConfigError, EvaluationError, PrepareError, RecipeError, LoaderStalled,
            ValueError) as exc:
        print(f"error: {exc}")
        return 1
    print(f"\n{args.split}: {result['windows']} windows from {result['recipes']} recipes")
    print(format_table(result, list(config.labels)))
    return 0
