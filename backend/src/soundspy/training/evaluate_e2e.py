"""Does Sound Focus help the assistant in noise? (step 13) ``soundspy evaluate e2e``

The experiment that joins the two halves of the project. The owner's 40 recorded prompts (the quiet
take of the real-room benchmark) are mixed digitally with noise and take the assistant's whole way::

    prompt + noise ─► enhancement off / on ─► recognition ─► router ─► tools ─► language model
                                                  │             │                     │
                                              word errors   right way?         right answer?

* **Noise:** music and crowd chatter (*babble*) from the test split, and the owner's own music,
  recorded in the same room by the same microphone. Ratios are the active speech level against the
  noise's mean level. Every prompt meets ``draws`` different noises per kind.
* **The noise starts ``lead_s`` before the question** (over room tone from the same recording),
  because the enhancement runs all session long and meets every question warm.
* **Systems:** the raw microphone; the enhancement as the app uses it (10 dB); 20 dB for contrast.
  All hear the same mixtures.
* **Measured:** the word error rate; whether the question took a right way (a recording rejected as
  noise did not); whether the answer is correct, for the prompts with a checkable one: values read
  on this computer, key facts for general knowledge. The web search is a stand-in here (daily
  limit, changing pages), so for web questions only the way counts.
* A separate small run asks the web questions with the real search at one ratio (``--part web``).

Equal recognised texts get the same answer (fixed seed), so each distinct text is asked once. The
95 % intervals are a paired bootstrap over the **prompts**: the noises of one prompt are not
independent of each other.

What is expected of each prompt (``configs/assistant/e2e_eval.yaml``) was written down before the
first run, and nothing is tuned on the results. ``experiments/e2e/``: ``rows.csv`` (one line per
recording and system), ``answers.json``, ``metrics.json``, ``metrics.md``.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from soundspy.config import AppConfig, ConfigError, override
from soundspy.training import evaluate_asr as ea
from soundspy.training import evaluate_tools as et
from soundspy.training.evaluate_llm import _Seeded, plain
from soundspy.training.experiment import write_json
from soundspy.training.real_asr import benchmark_root, find_session, prompts_path, read_prompts
from soundspy.training.real_benchmark import active_power

PARTS = ("asr", "answers", "web")
ROUTES = ("system", "search", "direct")
KINDS = {"music": "music", "babble": "people talking", "room_music": "the owner's music"}
MEASURES = {"wer": "word error rate", "understood": "right way", "correct": "right answer"}
SR = ea.SR

Progress = Callable[[str], None]


class E2eError(RuntimeError):
    """The evaluation cannot run. Message for the user."""


# --- what is asked ------------------------------------------------------------------------------


def settings_path(config: AppConfig) -> Path:
    return Path(config.configs_dir) / "assistant" / "e2e_eval.yaml"


def load_settings(config: AppConfig) -> dict[str, Any]:
    path = settings_path(config)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    texts = {p.number: p.text for p in read_prompts(prompts_path(config))}
    if set(data["prompts"]) != set(texts):
        raise ConfigError(f"{path}: the prompts must be numbered 1-{len(texts)} like prompts.txt")
    for number, item in data["prompts"].items():
        item.update(id=f"p{number:02d}", question=texts[number])
        if not item.get("route") or set(item["route"]) - set(ROUTES):
            raise ConfigError(f"{path}: prompt {number}: unknown route {item.get('route')}")
        patterns = [*item.get("facts", []), *item.get("wrong", []),
                    *(p for v in item.get("values", []) for p in et._several(v))]
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ConfigError(f"{path}: prompt {number}: {pattern!r}: {exc}") from exc
    return data


def scored(item: dict[str, Any]) -> bool:
    """Whether the answer can be checked (else only the way)."""
    return bool(item.get("values") or item.get("facts"))


# --- the recordings -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    prompt: int
    kind: str  # clean | music | babble | room_music
    snr_db: float | None = None
    draw: int = 0
    noise: str | None = None  # a clip's id, or "<take>@<second>" of the owner's music

    @property
    def condition(self) -> str:
        return self.kind if self.snr_db is None else f"{self.kind} {self.snr_db:+g} dB"


def babble_ids(index, rule: dict[str, str], *, split: str = "test", min_s: float = 4.0
               ) -> list[str]:
    """Background clips with people talking (``any``) and nothing louder (``none``)."""
    out = []
    for rec in index[["clip_id", "raw_labels", "role", "split", "duration_s"]].itertuples(
            index=False):
        labels = ";".join(rec.raw_labels)
        if rec.role == "bg" and rec.split == split and rec.duration_s >= min_s and \
                re.search(rule["any"], labels) and not re.search(rule["none"], labels):
            out.append(rec.clip_id)
    return sorted(out)


def make_cases(settings: dict[str, Any], prompts: Sequence[int],
               pools: dict[str, Sequence[str]]) -> list[Case]:
    """Per prompt: clean, and every kind x ratio x draw. One noise per draw for all ratios."""
    rng = np.random.default_rng(settings["seed"])
    cases = []
    for prompt in prompts:
        cases.append(Case(prompt, "clean"))
        for kind, pool in pools.items():
            if not pool:
                raise E2eError(f"no clips for {kind}")
            chosen = rng.choice(len(pool), size=settings["draws"],
                                replace=len(pool) < settings["draws"])
            for draw, i in enumerate(chosen):
                cases += [Case(prompt, kind, float(snr), draw, pool[int(i)])
                          for snr in settings["snrs_db"]]
    return cases


def question_with_lead(take: np.ndarray, mark: dict[str, Any], *, lead_s: float, preroll_s: float,
                       postroll_s: float, sample_rate: int = SR) -> tuple[np.ndarray, int, int]:
    """``(room tone + question, start, stop)`` of what push-to-talk would have recorded. The tone
    is the take's own, from before its first prompt (the gaps between prompts are too short)."""
    start = max(0, int(mark["start"]) - round(preroll_s * sample_rate))
    stop = min(take.size, int(mark["stop"]) + round((postroll_s + ea.TAIL_S) * sample_rate))
    n, fade = round(lead_s * sample_rate), round(0.02 * sample_rate)
    tone = np.resize(take[sample_rate:sample_rate + n + fade], n + fade)
    question = take[start:stop]
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    joined = np.concatenate((tone[:n], tone[n:] * (1.0 - ramp) + question[:fade] * ramp,
                             question[fade:]))
    return joined.astype(np.float32), n, joined.size - round(ea.TAIL_S * sample_rate)


def add_noise(question: np.ndarray, start: int, stop: int, noise: np.ndarray, snr_db: float,
              sample_rate: int = SR) -> np.ndarray:
    """The question's active level (pauses left out) is ``snr_db`` above the noise's mean level."""
    bed = noise[:question.size].astype(np.float32)
    wanted = active_power(question[start:stop], sample_rate) / 10.0 ** (snr_db / 10.0)
    level = float(np.mean(bed.astype(np.float64) ** 2))
    return question + bed * np.float32(np.sqrt(wanted / max(level, 1e-20)))


_STATE: dict[str, Any] = {}  # of one preparation process


def _start_process(config: AppConfig, settings: dict[str, Any]) -> None:
    import torch

    from soundspy.data.mixtures import ClipLibrary
    from soundspy.training.real_asr import load_takes

    torch.set_num_threads(1)
    quiet = next(t for t in load_takes(find_session(benchmark_root(config), settings["session"]))
                 if t.part == "quiet")
    names = tuple(ea.enhancement_name(a, False) for a in settings["attenuations_db"])
    _STATE.update(config=config, settings=settings, library=ClipLibrary.from_config(config),
                  systems=ea.Systems(config, names, baseline=False),
                  take=quiet.audio.samples.reshape(-1),
                  marks={int(m["prompt"]): m for m in quiet.marks}, music={})


def room_music(config: AppConfig, session: str, take: str) -> np.ndarray:
    from soundspy.extraction.offline import mono
    from soundspy.io.storage import load_recording

    path = Path(config.paths["raw"]).parent / "benchmark" / session / f"{take}.wav"
    if not path.is_file():
        raise E2eError(f"{path} is missing (soundspy record-benchmark)")
    audio = mono(load_recording(path)[0])
    if audio.sample_rate != SR:
        raise E2eError(f"{path}: {SR} Hz expected")
    return audio.samples.reshape(-1)


def _prepare(case: Case) -> tuple[Case, dict[str, np.ndarray]]:
    config, settings, a = _STATE["config"], _STATE["settings"], _STATE["config"].assistant
    x, start, stop = question_with_lead(
        _STATE["take"], _STATE["marks"][case.prompt], lead_s=settings["lead_s"],
        preroll_s=a.preroll_ms / 1000.0, postroll_s=a.postroll_ms / 1000.0)
    if case.noise is not None:
        if case.kind == "room_music":
            take, _, second = case.noise.partition("@")
            if take not in _STATE["music"]:
                _STATE["music"][take] = room_music(config, settings["noise"]["room_music"]
                                                   ["session"], take)
            noise = _STATE["music"][take][round(float(second) * SR):]
        else:
            noise = ea.noise_bed(_STATE["library"], case.noise, x.size / SR + 0.01)
        x = add_noise(x, start, stop, noise, case.snr_db)
    signals = {"raw": x, **_STATE["systems"].enhanced(x)}
    return case, {name: ea.to_asr(y[start:stop]) for name, y in signals.items()}


def noise_pools(config: AppConfig, settings: dict[str, Any]) -> dict[str, list[str]]:
    from soundspy.data.mixtures import ClipLibrary
    from soundspy.data.prepare import load_clip_index

    pools: dict[str, list[str]] = {}
    for kind, rule in settings["noise"].items():
        if kind == "music":
            pools[kind] = ea.noise_ids(ClipLibrary.from_config(config), "test", "music")
        elif kind == "babble":
            pools[kind] = babble_ids(load_clip_index(config.paths["processed"]), rule)
        else:  # every stretch of 12 s (longer than any question with its lead)
            pools[kind] = [f"{take}@{s}" for take in rule["takes"]
                           for s in range(0, int(room_music(config, rule["session"], take).size
                                                 / SR) - 12, 4)]
    return pools


def _key(prompt: int, kind: str, snr_db: float | None, draw: int, noise: str | None) -> tuple:
    return prompt, kind, snr_db, draw, noise or ""


def run_recognition(config: AppConfig, settings: dict[str, Any], *, workers: int = 2,
                    part: Path | None = None, progress: Progress = print) -> list[dict[str, Any]]:
    """``part``: where the finished rows are kept on the way; an interrupted run goes on there."""
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from soundspy.asr.whisper import load_transcriber

    cases = make_cases(settings, sorted(settings["prompts"]), noise_pools(config, settings))
    systems = 1 + len(settings["attenuations_db"])
    rows: list[dict[str, Any]] = read_rows(part) if part is not None and part.is_file() else []
    have = {_key(r["prompt"], r["kind"], r["snr_db"], r["draw"], r["noise"]) for r in rows}
    cases = [c for c in cases if _key(c.prompt, c.kind, c.snr_db, c.draw, c.noise) not in have]
    progress(f"{len(cases)} recordings x {systems} systems ({len(have)} already recognised)")
    transcriber = load_transcriber(config)
    transcriber.start()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                             initializer=_start_process, initargs=(config, settings)) as pool:
        todo, waiting = iter(cases), deque()
        for _ in cases[:4 * workers]:
            waiting.append(pool.submit(_prepare, next(todo)))
        done = 0
        while waiting:
            case, signals = waiting.popleft().result()
            if (following := next(todo, None)) is not None:
                waiting.append(pool.submit(_prepare, following))
            item = settings["prompts"][case.prompt]
            for system, samples in signals.items():
                r = ea.recognise(transcriber, config, item["id"], case.condition, case.kind,
                                 case.snr_db, system, item["question"], samples)
                rows.append({"prompt": case.prompt, "kind": case.kind, "snr_db": case.snr_db,
                             "draw": case.draw, "noise": case.noise or "", "system": system,
                             "errors": r.errors.errors, "words": r.errors.words,
                             "rejected": r.rejected or "", "asr_s": round(r.seconds, 4),
                             "heard": r.hypothesis})
            done += 1
            if done % 100 == 0:
                progress(f"  {done} / {len(cases)} recognised")
                if part is not None:
                    save_rows(part, rows)
    return rows


# --- answers ------------------------------------------------------------------------------------


def score_way(item: dict[str, Any], answer: dict[str, Any]) -> bool:
    """Whether the question went one of the right ways."""
    used = {t["name"] for t in answer["tools"]}
    looked = any(t["name"] == et.SYSTEM and t["ok"] and (
        t["category"] == "all" or t["category"] in (item.get("category") or [t["category"]]))
        for t in answer["tools"])
    return any({"system": looked and et.SEARCH not in used, "search": et.SEARCH in used,
                "direct": not used}[way] for way in item["route"])


def score_text(item: dict[str, Any], answer: dict[str, Any]) -> bool | None:
    """Whether the answer is right; None where that cannot be checked."""
    text = plain(answer["text"])
    if item.get("values"):
        read = "\n".join(t["result"] for t in answer["tools"] if t["name"] == et.SYSTEM)
        return not et.missing_values(item, read, answer["text"])
    if item.get("facts"):
        return all(re.search(p, text, re.IGNORECASE | re.DOTALL) for p in item["facts"]) and \
            not any(re.search(p, text, re.IGNORECASE) for p in item.get("wrong", []))
    return None


def _answer_record(answer) -> dict[str, Any]:
    return {"text": answer.text, "route": answer.record()["route"],
            "seconds": round(answer.total_s, 3),
            "tools": [{"name": t.call.name, "category": t.call.arguments.get("category"),
                       "ok": t.ok, "result": t.content if t.call.name == et.SYSTEM else ""}
                      for t in answer.tools]}


def run_answers(config: AppConfig, settings: dict[str, Any], rows: Sequence[dict[str, Any]],
                client, *, done: dict[str, Any] | None = None, save: Callable[[dict], None]
                = lambda answers: None, progress: Progress = print) -> dict[str, dict[str, Any]]:
    """Every distinct recognised text once, with the app's router, tools and settings (the web
    search is a stand-in). ``done``: answers of an interrupted run."""
    from soundspy.assistant.router import Router
    from soundspy.assistant.tools import ToolRegistry, build_tools

    tools = ToolRegistry([build_tools(config, lambda: {
        "Mode": "Assistant", "Language model": f"{client.name}, run by Ollama on this computer"}
        ).get(et.SYSTEM), et.stand_in_search()])
    tools.prepare()
    router, seeded = Router(config.tools.router), _Seeded(client, settings["seed"])
    short = override(config, "llm.max_answer_tokens", et.ROUTING_TOKENS)
    # a text of a prompt whose answer is not scored needs no complete answer
    texts: dict[str, bool] = {}
    for r in rows:
        if not r["rejected"]:
            texts[r["heard"]] = texts.get(r["heard"], False) or scored(
                settings["prompts"][r["prompt"]])
    answers = {k: v for k, v in (done or {}).items() if k in texts}
    open_ = [t for t in texts if t not in answers]
    progress(f"{len(open_)} different texts to answer ({len(answers)} already answered)")
    started = time.perf_counter()
    for i, text in enumerate(open_, 1):
        answers[text] = _answer_record(et._ask(config if texts[text] else short, seeded, tools,
                                               router, text))
        if i % 50 == 0:
            save(answers)
            progress(f"  {i} / {len(open_)} answered, {time.perf_counter() - started:.0f} s")
    return answers


def score_rows(settings: dict[str, Any], rows: Iterable[dict[str, Any]],
               answers: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """``understood`` and ``correct`` of every row. A recording taken for noise was not understood,
    and has no answer."""
    out = []
    for r in rows:
        item = settings["prompts"][r["prompt"]]
        answer = None if r["rejected"] else answers.get(r["heard"])
        way = answer is not None and score_way(item, answer)
        right = (answer is not None and bool(score_text(item, answer))) if scored(item) else None
        out.append({**r, "understood": int(way), "correct": None if right is None else int(right),
                    "class": "system" if item.get("values") else "direct" if item.get("facts")
                    else ""})
    return out


# --- summaries ----------------------------------------------------------------------------------


def _measure(rows: Sequence[dict[str, Any]], measure: str) -> tuple[np.ndarray, np.ndarray]:
    """Numerators and denominators of one row each: errors / words, or right / asked."""
    if measure == "wer":
        return (np.array([r["errors"] for r in rows], float),
                np.array([r["words"] for r in rows], float))
    kept = [r for r in rows if r[measure] is not None]
    return np.array([r[measure] for r in kept], float), np.ones(len(kept))


def _value(rows: Sequence[dict[str, Any]], measure: str) -> float | None:
    a, b = _measure(rows, measure)
    return float(a.sum() / b.sum()) if b.sum() else None


def difference(rows: Sequence[dict[str, Any]], measure: str, a: str, b: str, *,
               samples: int = 5000, seed: int = 0) -> dict[str, Any]:
    """``measure`` of system ``a`` minus ``b`` with the 95 % interval of a paired bootstrap over
    the prompts."""
    prompts = sorted({r["prompt"] for r in rows if measure == "wer" or r[measure] is not None})
    sums = np.zeros((2, 2, len(prompts)))
    for s, system in enumerate((a, b)):
        for p, prompt in enumerate(prompts):
            x, y = _measure([r for r in rows if r["prompt"] == prompt and r["system"] == system],
                            measure)
            sums[s, :, p] = x.sum(), y.sum()
    pick = np.random.default_rng(seed).integers(len(prompts), size=(samples, len(prompts)))
    parts = np.take(sums, pick, axis=2).sum(-1)
    diffs = parts[0, 0] / parts[0, 1] - parts[1, 0] / parts[1, 1]
    low, high = np.percentile(diffs, [2.5, 97.5])
    total = sums.sum(-1)
    return {"difference": float(total[0, 0] / total[0, 1] - total[1, 0] / total[1, 1]),
            "low": float(low), "high": float(high), "prompts": len(prompts)}


def summarise(settings: dict[str, Any], rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    systems = list(dict.fromkeys(r["system"] for r in rows))
    groups: dict[str, list[dict[str, Any]]] = {"clean": [r for r in rows if r["kind"] == "clean"]}
    for snr in settings["snrs_db"]:
        groups[f"all {snr:+g} dB"] = [r for r in rows if r["snr_db"] == snr]
        for kind in settings["noise"]:
            groups[f"{kind} {snr:+g} dB"] = [r for r in rows
                                             if r["kind"] == kind and r["snr_db"] == snr]
    out: dict[str, Any] = {"systems": systems, "conditions": {}, "differences": {}}
    for name, group in groups.items():
        out["conditions"][name] = {}
        for system in systems:
            mine = [r for r in group if r["system"] == system]
            out["conditions"][name][system] = {
                "n": len(mine), "rejected": float(np.mean([bool(r["rejected"]) for r in mine])),
                **{m: _value(mine, m) for m in MEASURES},
                **{f"correct_{c}": _value([r for r in mine if r["class"] == c], "correct")
                   for c in ("system", "direct")}}
        out["differences"][name] = {system: {m: difference(group, m, system, "raw")
                                             for m in MEASURES}
                                    for system in systems if system != "raw"}
    return out


# --- the web questions, with the real search ------------------------------------------------------


def run_web(config: AppConfig, settings: dict[str, Any], rows: Sequence[dict[str, Any]],
            client, *, progress: Progress = print) -> dict[str, Any]:
    """The prompts with ``web`` in the settings, at one ratio and for one noise per kind: does the
    recognised text still lead to an answer with sources? Costs at most as many searches as there
    are different texts."""
    from soundspy.assistant.router import Router
    from soundspy.assistant.tools import build_tools

    web = settings["web"]
    tools = build_tools(dataclasses.replace(config, tools=dataclasses.replace(
        config.tools, web=dataclasses.replace(config.tools.web, max_per_minute=1000))))
    tools.prepare()
    router, seeded = Router(config.tools.router), _Seeded(client, settings["seed"])
    items = {int(n): {**settings["prompts"][int(n)], **spec} for n, spec in
             web["prompts"].items()}
    chosen = [r for r in rows if r["prompt"] in items and r["draw"] == 0 and (
        r["kind"] == "clean" or (r["snr_db"] == web["snr_db"] and r["kind"] in web["noise"]))
        and r["system"] in ("raw", ea.configured_enhancement(config))]
    answers: dict[str, Any] = {}
    out, last = [], None
    for r in chosen:
        item = items[r["prompt"]]
        row = {k: r[k] for k in ("prompt", "kind", "snr_db", "system", "heard", "rejected")}
        if r["rejected"]:
            out.append({**row, "good": False, "answer": ""})
            continue
        if r["heard"] not in answers:
            if last is not None:
                time.sleep(max(0.0, last + config.tools.evaluation.search_pause_s
                               - time.monotonic()))
            last = time.monotonic()
            answers[r["heard"]] = et._ask(config, seeded, tools, router, r["heard"])
        answer = answers[r["heard"]]
        score = et.score_search({**item, "answer": ""}, answer)
        out.append({**row, "good": bool(score["correct"] and score["grounded"]),
                    "searched": score["searched"], "cites": score["cites"],
                    "answer": answer.text, "query": answer.record()["search_query"],
                    "sources": [s.url for s in answer.sources if s.url]})
        progress(f"  {item['id']} {r['kind']:<10} {r['system']:<7} "
                 f"{'ok' if out[-1]['good'] else '--'}  {r['heard']!r}: "
                 f"{' '.join(answer.text.split())[:110]}")
    return {"snr_db": web["snr_db"], "recorded": str(web.get("recorded") or ""),
            "run": datetime.now().isoformat(timespec="minutes"), "rows": out}


# --- files and tables ---------------------------------------------------------------------------

COLUMNS = ("prompt", "kind", "snr_db", "draw", "noise", "system", "errors", "words", "rejected",
           "asr_s", "heard", "understood", "correct", "class")


def experiment_dir(config: AppConfig, name: str = "e2e") -> Path:
    return Path(config.paths["experiments"]) / name


def save_rows(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, COLUMNS, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: "" if v is None else v for k, v in r.items()} for r in rows)


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for key in ("prompt", "draw", "errors", "words"):
            r[key] = int(r[key])
        for key in ("understood", "correct"):
            r[key] = int(r[key]) if r.get(key) else None
        r["snr_db"] = float(r["snr_db"]) if r["snr_db"] else None
        r["asr_s"] = float(r["asr_s"])
    return rows


def system_title(system: str) -> str:
    return "raw microphone" if system == "raw" else \
        f"enhanced, {ea.parse_enhancement(system)[0]:g} dB"


def condition_title(condition: str) -> str:
    kind, _, ratio = condition.partition(" ")
    return {**KINDS, "all": "all noises"}.get(kind, kind) + (f", {ratio}" if ratio else "")


def _pct(x: float | None, digits: int = 0) -> str:
    return "–" if x is None else f"{100 * x:.{digits}f} %"


def _interval(d: dict[str, Any]) -> str:
    clear = "**" if d["low"] > 0 or d["high"] < 0 else ""
    return (f"{clear}{100 * d['difference']:+.1f}{clear} "
            f"({100 * d['low']:+.1f} … {100 * d['high']:+.1f})").replace("-", "−")


def format_result(result: dict[str, Any], *, title: str = "# Sound Focus and the assistant in noise"
                  ) -> str:
    s = result["summary"]
    systems = s["systems"]
    lines = [title, "", f"{result['prompts']} prompts of the owner (quiet take, session "
             f"{result['session']}), {result['draws']} different noises per prompt, kind and "
             f"ratio; {result['recordings']} recordings, {result['texts']} different texts "
             f"answered by {result.get('model', '(not yet)')}. {result['checkable']} prompts have "
             "a checkable answer.", "",
             "| speech to noise | " + " | ".join(
                 f"{MEASURES[m]}: {system_title(x)}" for m in MEASURES for x in systems) + " |",
             "|---|" + "---|" * (len(MEASURES) * len(systems))]
    for name, cells in s["conditions"].items():
        lines.append(f"| {condition_title(name)} | " + " | ".join(
            _pct(cells[x][m], 1 if m == "wer" else 0) for m in MEASURES for x in systems) + " |")
    chosen = result["configured"]
    lines += ["", f"What the enhancement changes ({system_title(chosen)}, against the raw "
              "microphone), in percentage points, with 95 % intervals; **bold**: the interval "
              "does not contain 0. Fewer word errors, more right ways and answers are better.", "",
              "| speech to noise | word errors | right way | right answer |", "|---|---|---|---|"]
    lines += [f"| {condition_title(name)} | " + " | ".join(_interval(d[chosen][m])
                                                           for m in MEASURES) + " |"
              for name, d in s["differences"].items()]
    if web := result.get("web"):
        lines += ["", f"Web questions with the real search at {web['snr_db']:+g} dB (run "
                  f"{web['run']}; references looked up on {web['recorded']}, not checked by the "
                  "owner):", "", "| prompt | noise | system | heard | right, and a cited page says "
                  "so |", "|---|---|---|---|---|"]
        lines += [f"| {r['prompt']} | {condition_title(r['kind'])} | {system_title(r['system'])} "
                  f"| {r['heard'] or '(nothing)'} | {'yes' if r['good'] else 'no'} |"
                  for r in web["rows"]]
    return "\n".join([*lines, ""])


def run_evaluation(config: AppConfig, *, parts: Sequence[str] = PARTS, name: str = "e2e",
                   workers: int = 2, client=None, progress: Progress = print) -> dict[str, Any]:
    if config.asr is None or config.llm is None or config.tools is None:
        raise E2eError("the assistant is not configured")
    settings, folder = load_settings(config), experiment_dir(config, name)
    folder.mkdir(parents=True, exist_ok=True)
    table, store, target = (folder / f for f in ("rows.csv", "answers.json", "metrics.json"))
    result = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else {}
    if "asr" in parts:
        part = folder / "rows.part.csv"
        save_rows(table, run_recognition(config, settings, workers=workers, part=part,
                                         progress=progress))
        part.unlink(missing_ok=True)
        result["recognised"] = datetime.now().isoformat(timespec="minutes")
    if not table.is_file():
        raise E2eError("nothing recognised yet: `soundspy evaluate e2e --part asr`")
    rows = read_rows(table)
    if client is None and {"answers", "web"} & set(parts):
        from soundspy.llm import models
        from soundspy.llm.ollama import OllamaClient

        models.load_model(config)
        client = OllamaClient(config.llm)
    if client is not None:
        result["model"] = client.name
    answers: dict[str, Any] = {}
    if store.is_file():
        stored = json.loads(store.read_text(encoding="utf-8"))
        if client is None or stored["model"] == client.name:
            answers = stored["answers"]
    if "answers" in parts:
        def save(found: dict[str, Any]) -> None:
            write_json(store, {"model": client.name, "answers": found})

        # a new recognition keeps the answers to the same texts; an old answer file is complete
        answers = run_answers(config, settings, rows, client, done=answers, save=save,
                              progress=progress)
        save(answers)
        result["answered"] = datetime.now().isoformat(timespec="minutes")
    rows = score_rows(settings, rows, answers)
    save_rows(table, rows)
    if "web" in parts:
        progress("web questions")
        result["web"] = run_web(config, settings, rows, client, progress=progress)
    result.update(
        session=settings["session"], prompts=len(settings["prompts"]), draws=settings["draws"],
        recordings=len(rows) // (1 + len(settings["attenuations_db"])), texts=len(answers),
        checkable=sum(scored(i) for i in settings["prompts"].values()),
        configured=ea.configured_enhancement(config), summary=summarise(settings, rows),
        noises=dict(Counter(r["kind"] for r in rows if r["system"] == "raw")))
    write_json(target, result)
    (folder / "metrics.md").write_text(format_result(result), encoding="utf-8", newline="\n")
    return {**result, "path": folder}
