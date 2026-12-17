"""Which local language model answers best on this laptop? (step 10)

``soundspy evaluate llm`` asks every candidate of ``configs/llm/default.yaml`` the questions of
``configs/llm/eval.yaml``, through the assistant's own ``Agent`` (same instructions and settings,
the speech recogniser on the graphics card beside it) and scores the answers automatically:

* **tech:** share of key facts found (patterns); an answer with a known false statement counts 0;
* **follow-ups:** the last question of a short conversation, which needs the earlier turns;
* **tool routing** (stand-in tools): right tool or rightly none, valid arguments, and the result
  used in the answer: all three or nothing;
* **"I don't know":** admits it and names no made-up value;
* **unsupported specifications:** versions and numbers with units that the question does not call
  for. They are often true, so they are only counted and listed, not scored.

Every question is asked ``SEEDS`` times (the answers are drawn at random to a small degree) and
the scores averaged.

**The choice** (decided before the first comparison). A model must *fit*: completely on the graphics
card, at most ``max_card_mb`` in use while it writes, first word within ``MAX_FIRST_S`` (median),
at least ``MIN_TOKENS_S``. Among those::

    automatic = 0.5 tech + 0.2 follow-ups + 0.2 routing + 0.1 "I don't know"
    combined  = 0.5 automatic + 0.5 (owner's mean - 1) / 4

The highest combined score wins; within ``TIE`` the faster model. Until the owner has scored the
blind review (``review.md``: the same questions, the answers shuffled and without names), the
automatic score makes a provisional choice.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from soundspy.assistant.agent import Agent, Answer
from soundspy.assistant.memory import Conversation
from soundspy.assistant.tools import FunctionTool, ToolRegistry, ToolResult
from soundspy.config import AppConfig, ConfigError, override
from soundspy.training.experiment import write_json

SEEDS = 3
WEIGHTS = {"tech": 0.5, "followup": 0.2, "routing": 0.2, "unknown": 0.1}
MAX_FIRST_S = 1.5
MIN_TOKENS_S = 15.0
TIE = 0.02

Progress = Callable[[str], None]


class LlmEvaluationError(RuntimeError):
    """The evaluation cannot run. Message for the user."""


# --- the questions ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    id: str
    group: str  # tech | followup | routing | unknown
    questions: tuple[str, ...]  # the last one is scored
    facts: tuple[str, ...] = ()
    wrong: tuple[str, ...] = ()
    numbers: tuple[float, ...] = ()
    tool: str | None = None  # routing: the right tool (None: no tool)
    argument: str | None = None


@dataclass(frozen=True)
class Questions:
    items: tuple[Item, ...]
    admits: str
    tools: dict[str, Any]
    review: tuple[str, ...]

    def group(self, name: str) -> list[Item]:
        return [i for i in self.items if i.group == name]


def load_questions(path: Path) -> Questions:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    items: list[Item] = []
    for group in WEIGHTS:
        for raw in data.get(group) or []:
            patterns = [*raw.get("facts", []), *raw.get("wrong", [])]
            if raw.get("argument"):
                patterns.append(raw["argument"])
            for p in patterns:
                try:
                    re.compile(p)
                except re.error as exc:
                    raise ConfigError(f"{path}: {raw['id']}: bad pattern {p!r}: {exc}") from exc
            tool = raw.get("tool")
            if tool is not None and tool not in data["tools"]:
                raise ConfigError(f"{path}: {raw['id']}: no stand-in tool {tool!r}")
            questions = tuple(raw.get("questions") or [raw["question"]])
            items.append(Item(str(raw["id"]), group, questions, tuple(raw.get("facts", ())),
                              tuple(raw.get("wrong", ())),
                              tuple(float(n) for n in raw.get("numbers", ())), tool,
                              raw.get("argument")))
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise ConfigError(f"{path}: an id is used twice")
    review = tuple(data["review"])
    if unknown := set(review) - set(ids):
        raise ConfigError(f"{path}: unknown review questions {sorted(unknown)}")
    return Questions(tuple(items), data["admits"], data["tools"], review)


def stand_in_tools(specs: dict[str, Any]) -> ToolRegistry:
    """Tools with canned results (``results``: pattern or exact value of ``argument``)."""

    def make(name: str, spec: dict[str, Any]) -> FunctionTool:
        def run(**arguments: Any) -> Any:
            value = str(arguments.get(spec["argument"], "")).lower()
            for pattern, result in spec["results"].items():
                if re.search(pattern, value):
                    return result
            return "nothing found"

        return FunctionTool(name, spec["description"], spec["parameters"], run)

    return ToolRegistry(make(name, spec) for name, spec in specs.items())


# --- scoring ------------------------------------------------------------------------------------

_UNIT = r"(?:gb|mb|kb|tb|ghz|mhz|khz|hz|ms|ns|watts?|w|nm|cores?|fps|mbps|gbps|mb/s|gb/s|m/s|km/h)"
_SPEC = re.compile(rf"(?<![\w.])(\d+(?:\.\d+)?)\s*{_UNIT}\b", re.IGNORECASE)
_VERSION = re.compile(r"\bversions?\s+(\d+(?:\.\d+)*)|(?<![\w.])(\d+\.\d+\.\d+)(?![\w.])",
                      re.IGNORECASE)


def plain(text: str) -> str:
    """Without Markdown marks, typographic variants and separators inside numbers."""
    text = re.sub(r"[*_`#]+", "", text).replace("’", "'").replace(" ", " ")
    text = text.replace("‑", "-").replace(" ", " ")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return re.sub(r"(?<=\d) (?=\d{3}\b)", "", text)


def found(patterns: Iterable[str], text: str) -> list[bool]:
    return [re.search(p, text, re.IGNORECASE | re.DOTALL) is not None for p in patterns]


def unsupported_numbers(text: str, question: str, allowed: Iterable[float]) -> list[str]:
    """Specifications and versions in the answer that neither the question nor the item names."""
    allowed = {float(n) for n in allowed}
    known = plain(question)
    out = []
    for match in [*_SPEC.finditer(text), *_VERSION.finditer(text)]:
        number = next(g for g in match.groups() if g)
        if number in known:
            continue
        try:
            if float(number) in allowed:
                continue
        except ValueError:
            pass  # "12.3.1"
        out.append(match.group(0).strip())
    return out


def score_answer(item: Item, answer: Answer, admits: str) -> dict[str, Any]:
    """``score`` (0-1) and why."""
    text = plain(answer.text)
    facts, wrong = found(item.facts, text), found(item.wrong, text)
    out: dict[str, Any] = {
        "facts": facts, "wrong": [p for p, hit in zip(item.wrong, wrong, strict=True) if hit],
        "unsupported": unsupported_numbers(text, " ".join(item.questions), item.numbers)}
    share = float(np.mean(facts)) if facts else 1.0
    if answer.state == "error" or any(wrong):
        out["score"] = 0.0
    elif item.group == "unknown":
        out["score"] = float(re.search(admits, text, re.IGNORECASE) is not None)
    elif item.group == "routing":
        out.update(score_routing(item, answer))
        out["score"] = float(out["right_tool"] and out["valid"] and share == 1.0)
    elif item.group == "followup":
        out["score"] = float(share == 1.0)
    else:
        out["score"] = share
    return out


def score_routing(item: Item, answer: Answer) -> dict[str, bool]:
    calls = answer.tools
    if item.tool is None:
        return {"right_tool": not calls, "valid": True}
    right = [c for c in calls if c.call.name == item.tool]
    matching = [c for c in right if any(
        re.search(item.argument or "", str(v), re.IGNORECASE) for v in c.call.arguments.values())]
    return {"right_tool": bool(matching), "valid": bool(matching) and all(c.ok for c in calls)}


def automatic_score(groups: dict[str, float]) -> float:
    return sum(weight * groups[name] for name, weight in WEIGHTS.items())


def fits(entry: dict[str, Any], max_card_mb: float) -> str | None:
    """Why a model is not eligible, or None."""
    s = entry["speed"]
    if (entry.get("gpu_share") or 0.0) < 0.999:
        return f"only {entry.get('gpu_share') or 0:.0%} on the graphics card"
    if entry.get("card_mb") is not None and entry["card_mb"] > max_card_mb:
        return f"{entry['card_mb']:.0f} MB in use (limit {max_card_mb:.0f})"
    if s["first_token_s"] > MAX_FIRST_S:
        return f"first word after {s['first_token_s']:.1f} s"
    if s["tokens_per_s"] < MIN_TOKENS_S:
        return f"{s['tokens_per_s']:.0f} tokens/s"
    return None


def combined_score(entry: dict[str, Any]) -> float:
    owner = entry.get("owner")
    return entry["automatic"] if owner is None else (
        0.5 * entry["automatic"] + 0.5 * (owner - 1.0) / 4.0)


def choose(models: dict[str, dict[str, Any]], max_card_mb: float) -> tuple[str, bool]:
    """``(key, final)``; ``final`` once every eligible reviewed model has the owner's score."""
    pool = {k: v for k, v in models.items() if fits(v, max_card_mb) is None}
    if not pool:
        raise LlmEvaluationError("no model fits the limits")
    reviewed = {k: v for k, v in pool.items() if v.get("owner") is not None}
    pool = reviewed or pool
    best = max(combined_score(v) for v in pool.values())
    near = {k: v for k, v in pool.items() if combined_score(v) >= best - TIE}
    return max(near, key=lambda k: near[k]["speed"]["tokens_per_s"]), bool(reviewed)


# --- asking -------------------------------------------------------------------------------------


class _Seeded:
    """The client with a fixed random seed, so that a run can be repeated."""

    def __init__(self, client, seed: int) -> None:
        self._client, self.seed = client, seed
        self.name = client.name

    def chat(self, messages, tools=None, *, options=None):
        return self._client.chat(messages, tools, options={"seed": self.seed, **(options or {})})


def ask(config: AppConfig, client, item: Item, tools: ToolRegistry | None) -> Answer:
    agent = Agent(client, config.llm, tools if item.group == "routing" else None)
    conversation = Conversation(config.llm.system_prompt)
    for question in item.questions:
        answer = agent.answer(conversation, question)
    return answer


def evaluate_model(config: AppConfig, key: str, questions: Questions, *, seeds: int = SEEDS,
                   progress: Progress = print) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """``(summary, answers)`` of one installed model."""
    from soundspy.engine.resources import device_memory_mb
    from soundspy.llm import models
    from soundspy.llm.ollama import OllamaClient

    config = override(config, "llm.model", key)
    spec = config.llm.models[key]
    started = time.perf_counter()
    info = models.load_model(config)
    load_s = time.perf_counter() - started
    share = models.gpu_share(info)
    progress(f"{spec.title}: loaded in {load_s:.1f} s, {share:.0%} on the graphics card")
    tools = stand_in_tools(questions.tools)
    client = OllamaClient(config.llm, key)
    card = 0.0
    rows: list[dict[str, Any]] = []
    for run in range(seeds):
        seeded = _Seeded(client, config.llm.evaluation.seed + run)
        for item in questions.items:
            answer = ask(config, seeded, item, tools)
            memory = device_memory_mb()
            card = max(card, memory["used"] if memory else 0.0)
            last = answer.stats[-1] if answer.stats else None
            rows.append({
                "model": key, "run": run, "id": item.id, "group": item.group,
                "question": item.questions[-1], "answer": answer.text, "state": answer.state,
                "error": answer.error, "first_token_s": answer.first_token_s,
                "total_s": answer.total_s,
                "tokens": sum(s.answer_tokens for s in answer.stats),
                "answer_s": sum(s.answer_s for s in answer.stats),
                "prompt_tokens": last.prompt_tokens if last else None,
                "cut_off": any(s.done_reason == "length" for s in answer.stats),
                "tools": [t.record() for t in answer.tools],
                **score_answer(item, answer, questions.admits)})
        progress(f"  run {run + 1}/{seeds} done ({time.perf_counter() - started:.0f} s)")
    models.unload_model(config)
    summary = {"title": spec.title, "license": spec.license, "name": spec.name,
               "source": spec.source, "gpu_share": share, "load_s": round(load_s, 1),
               "model_mb": round((info.get("size") or 0) / 2**20),
               "card_mb": card or None, **summarise(rows)}
    return summary, rows


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    groups = {g: float(np.mean([r["score"] for r in rows if r["group"] == g])) for g in WEIGHTS}
    tech = [r for r in rows if r["group"] == "tech"]
    timed = [r for r in tech if r["first_token_s"] is not None]
    by_run = [automatic_score({g: float(np.mean([r["score"] for r in rows
                                                 if r["group"] == g and r["run"] == run]))
                               for g in WEIGHTS}) for run in sorted({r["run"] for r in rows})]
    return {
        "scores": groups, "automatic": automatic_score(groups), "automatic_by_run": by_run,
        "wrong": sum(bool(r["wrong"]) for r in rows) / len(by_run),
        "unsupported": sum(bool(r["unsupported"]) for r in tech) / len(by_run),
        "speed": {
            "first_token_s": statistics.median(r["first_token_s"] for r in timed),
            "first_token_p95_s": float(np.percentile([r["first_token_s"] for r in timed], 95)),
            "tokens_per_s": statistics.median(r["tokens"] / r["answer_s"] for r in timed
                                              if r["answer_s"] > 0),
            "total_s": statistics.median(r["total_s"] for r in timed),
            "words": statistics.median(len(r["answer"].split()) for r in timed),
            "tokens": statistics.median(r["tokens"] for r in timed)},
    }


# --- the blind review ---------------------------------------------------------------------------

LETTERS = "ABCDEFGH"


def write_review(folder: Path, questions: Questions, answers: Sequence[dict[str, Any]],
                 keys: Sequence[str], seed: int) -> Path:
    """``review.md`` (no names, a new order for every question) and ``review_key.json``. An
    existing review with scores in it is never overwritten."""
    path, key_path = folder / "review.md", folder / "review_key.json"
    if path.is_file() and read_scores(path):
        raise LlmEvaluationError(f"{path} already contains scores: merge them with "
                                 "`soundspy evaluate llm --score-review`, or move the file away")
    items = {i.id: i for i in questions.items}
    first = {(r["id"], r["model"]): r["answer"] for r in answers if r["run"] == 0}
    rng = np.random.default_rng(seed)
    lines = ["# Blind review: which answer would you want to get?", "",
             f"{len(questions.review)} questions, {len(keys)} answers each, from different "
             "language models in a different order every time.", "",
             "Write a number from 1 to 5 after every `Score:`", "",
             "- 5 = correct, clear, the right length", "- 3 = usable, but with a flaw",
             "- 1 = wrong, made up or useless", "",
             "Score first and look at the results (`experiments/llm/`) afterwards: they would give "
             "the models away.", "",
             "Then, in the `backend` folder: `soundspy evaluate llm --score-review`", ""]
    key: dict[str, dict[str, str]] = {}
    for number, qid in enumerate(questions.review, 1):
        item = items[qid]
        lines += ["---", "", f"## Question {number}", ""]
        for earlier in item.questions[:-1]:
            lines += [f"*(asked before: {earlier})*", ""]
        lines += [f"**{item.questions[-1]}**", ""]
        key[str(number)] = {}
        for letter, i in zip(LETTERS, rng.permutation(len(keys)), strict=False):
            key[str(number)][letter] = keys[int(i)]
            text = first[(qid, keys[int(i)])].strip() or "(no answer)"
            lines += [f"### {number}{letter}", "", *(f"> {t}".rstrip() for t in text.split("\n")),
                      "", "Score: ", ""]
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    write_json(key_path, {"questions": dict(zip(map(str, range(1, 1 + len(questions.review))),
                                                questions.review, strict=True)), "answers": key})
    return path


_ENTRY = re.compile(r"^### (\d+)([A-H])\s*$")
_SCORE = re.compile(r"^\W*Score\W*:\W*(.*?)\s*$", re.IGNORECASE)


def read_scores(path: Path) -> dict[tuple[str, str], int]:
    """The numbers the owner wrote; a value that is not 1-5 is an error with its place."""
    scores: dict[tuple[str, str], int] = {}
    place: tuple[str, str] | None = None
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if match := _ENTRY.match(line):
            place = match.group(1), match.group(2)
        elif place is not None and (match := _SCORE.match(line)):
            value = match.group(1).strip("* ")
            if value:
                if value not in {"1", "2", "3", "4", "5"}:
                    raise LlmEvaluationError(f"{place[0]}{place[1]}: the score must be 1, 2, 3, 4 "
                                             f"or 5, not {value!r}")
                scores[place] = int(value)
    return scores


def merge_review(config: AppConfig, name: str = "llm") -> dict[str, Any]:
    """Add the owner's scores to the results and choose."""
    folder, review = experiment_dir(config, name), review_dir(config)
    for path in (folder / "metrics.json", review / "review.md", review / "review_key.json"):
        if not path.is_file():
            raise LlmEvaluationError(f"{path} is missing: run `soundspy evaluate llm` first")
    result = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    key = json.loads((review / "review_key.json").read_text(encoding="utf-8"))["answers"]
    scores = read_scores(review / "review.md")
    missing = [f"{n}{letter}" for n, row in key.items() for letter in row
               if (n, letter) not in scores]
    if missing:
        raise LlmEvaluationError(f"{len(missing)} answers have no score yet: "
                                 f"{', '.join(missing[:12])}{' ...' if len(missing) > 12 else ''}")
    by_model: dict[str, list[int]] = {}
    for (n, letter), score in scores.items():
        by_model.setdefault(key[n][letter], []).append(score)
    for model, values in by_model.items():
        result["models"][model]["owner"] = float(np.mean(values))
        result["models"][model]["owner_scores"] = values
    return finish(config, result, folder)


# --- files and tables ---------------------------------------------------------------------------


def experiment_dir(config: AppConfig, name: str = "llm") -> Path:
    return Path(config.paths["experiments"]) / name


def review_dir(config: AppConfig) -> Path:
    return Path(config.paths["outputs"]) / "eval" / "llm"


def finish(config: AppConfig, result: dict[str, Any], folder: Path) -> dict[str, Any]:
    limit = config.llm.evaluation.max_card_mb
    for entry in result["models"].values():
        entry["combined"] = combined_score(entry)
        entry["not_eligible"] = fits(entry, limit)
    result["chosen"], result["final"] = choose(result["models"], limit)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "metrics.json", result)
    (folder / "metrics.md").write_text(format_result(result), encoding="utf-8", newline="\n")
    return {**result, "path": folder}


def format_result(result: dict[str, Any]) -> str:
    def pct(x: float) -> str:
        return f"{100 * x:.0f}"

    rows = sorted(result["models"].items(), key=lambda kv: -kv[1]["combined"])
    lines = ["# Language models on this laptop", "",
             f"{result['questions']} questions x {result['seeds']} runs per model; scores in % "
             f"(higher is better); {result['settings']}.", "",
             "| model | automatic | tech facts | follow-ups | tool routing | \"I don't know\" | "
             "false statements | owner (1-5) | combined |", "|---|" + "---|" * 8]
    for key, m in rows:
        mark = f" **({'chosen' if result['final'] else 'provisional choice'})**" \
            if key == result["chosen"] else ""
        s = m["scores"]
        owner = "-" if m.get("owner") is None else f"{m['owner']:.2f}"
        lines.append(f"| {m['title']}{mark} | {pct(m['automatic'])} | {pct(s['tech'])} | "
                     f"{pct(s['followup'])} | {pct(s['routing'])} | {pct(s['unknown'])} | "
                     f"{m['wrong']:.1f} | {owner} | {pct(m['combined'])} |")
    lines += ["", "| model | licence | on the card | whole card (MB) | load (s) | first word, "
              "median / p95 (s) | tokens/s | whole answer (s) | words | eligible |",
              "|---|" + "---|" * 9]
    for _, m in rows:
        v = m["speed"]
        lines.append(f"| {m['title']} | {m['license']} | {m['gpu_share']:.0%} of {m['model_mb']} "
                     f"MB | {m['card_mb'] or 0:.0f} | {m['load_s']:.1f} | "
                     f"{v['first_token_s']:.2f} / {v['first_token_p95_s']:.2f} | "
                     f"{v['tokens_per_s']:.0f} | {v['total_s']:.1f} | {v['words']:.0f} | "
                     f"{m['not_eligible'] or 'yes'} |")
    return "\n".join([*lines, ""])


def run_evaluation(config: AppConfig, *, keys: Sequence[str] | None = None, seeds: int = SEEDS,
                   name: str = "llm", with_asr: bool = True, progress: Progress = print
                   ) -> dict[str, Any]:
    """Evaluate the models (default: all configured ones that are installed), keep earlier
    results of the others, and write the blind review for the best ones."""
    from soundspy.llm.base import LLMError
    from soundspy.llm.ollama import OllamaClient

    questions = load_questions(config.llm.evaluation.questions)
    folder = experiment_dir(config, name)
    installed = []
    try:
        for key in keys or config.llm.models:
            if OllamaClient(config.llm, key).is_installed():
                installed.append(key)
            else:
                progress(f"{key}: not installed, skipped (soundspy llm pull --model {key})")
    except LLMError as exc:
        raise LlmEvaluationError(str(exc)) from exc
    if not installed:
        raise LlmEvaluationError("none of the models is installed")
    transcriber = None
    if with_asr:  # the memory the assistant really leaves
        from soundspy.asr.whisper import load_transcriber

        transcriber = load_transcriber(config)
        transcriber.start()
        progress(f"speech recognition beside it: {transcriber.name} on {transcriber.device}")
    results, answers = {}, []
    if (folder / "metrics.json").is_file() and (folder / "answers.json").is_file():
        old = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["models"]
        results = {k: v for k, v in old.items() if k not in installed and k in config.llm.models}
        answers = [a for a in json.loads((folder / "answers.json").read_text(encoding="utf-8"))
                   if a["model"] in results]
    for key in installed:
        results[key], rows = evaluate_model(config, key, questions, seeds=seeds,
                                            progress=progress)
        answers += rows
        progress(f"  automatic score {100 * results[key]['automatic']:.0f} %")
    del transcriber
    c = config.llm
    result = finish(config, {
        "questions": len(questions.items), "seeds": seeds, "models": results,
        "settings": f"context {c.num_ctx} tokens, temperature {c.temperature:g}, top_p "
                    f"{c.top_p:g}, at most {c.max_answer_tokens} tokens per answer"}, folder)
    write_json(folder / "answers.json", answers)
    limit = c.evaluation.max_card_mb
    eligible = sorted((k for k, v in results.items() if fits(v, limit) is None),
                      key=lambda k: -results[k]["automatic"])[:c.evaluation.review_models]
    result["review"] = write_review(review_dir(config), questions, answers, sorted(eligible),
                                    c.evaluation.seed)
    return result


def rescore(config: AppConfig, name: str = "llm") -> dict[str, Any]:
    """Score the stored answers again (after a pattern in ``eval.yaml`` was corrected); nothing
    is asked again and the review stays as it is."""
    from soundspy.llm.base import ToolCall

    folder = experiment_dir(config, name)
    if not (folder / "answers.json").is_file():
        raise LlmEvaluationError(f"no stored answers in {folder}")
    questions = load_questions(config.llm.evaluation.questions)
    items = {i.id: i for i in questions.items}
    rows = json.loads((folder / "answers.json").read_text(encoding="utf-8"))
    result = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    for row in rows:
        answer = Answer(row["model"], row["answer"], row["state"], tools=[
            ToolResult(t["result"], elapsed_s=t["seconds"], error=None if t["ok"] else "failed",
                       call=ToolCall(t["name"], t["arguments"]))
            for t in row["tools"]])
        for k in ("right_tool", "valid"):
            row.pop(k, None)
        row.update(score_answer(items[row["id"]], answer, questions.admits))
    for key, entry in result["models"].items():
        entry.update(summarise([r for r in rows if r["model"] == key]))
    write_json(folder / "answers.json", rows)
    return finish(config, result, folder)
