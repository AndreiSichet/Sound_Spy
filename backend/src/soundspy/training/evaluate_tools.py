"""Do the assistant's tools work? (step 11) ``soundspy evaluate tools``, three parts:

**routing** (``configs/assistant/routing_eval.yaml``): does a question take the right way: a look at
this computer, a web search, or neither? Two systems get the same questions, tools, instructions:

* *model only*: the language model decides everything (step 10),
* *hybrid router*: rules first, the model for the rest (``assistant/router.py``).

A question of class ``system`` is right when the right category was read and nothing was searched;
``search`` when the web was searched; ``direct`` when no tool was used. Also counted: unnecessary
searches (slow, and the question leaves the computer) and missed tools (the answer is then a
guess). The search is a stand-in here: nothing is sent. Rules and instructions are tuned on
``dev`` only.

**system** (``system_eval.yaml``): the answer must contain the values the tool read for it.

**search** (``search_eval.yaml``), with the real internet: a *correct* answer contains the key facts
of the reference; it is *grounded* when the text of a source it cites contains them as well (right
for the right reason, not from memory); it *cites* at least one source. For things that do not
exist the right answer says so, or that nothing was found. Final once the owner has checked the
references.

In all answers: no address and no name of the account or computer (``tools/privacy.py``).
Results: ``experiments/tools/`` (``metrics.json``, ``metrics.md``, ``answers.json``); a part that
is run again replaces only its own.
"""

from __future__ import annotations

import dataclasses
import json
import re
import statistics
import time
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from soundspy.assistant.agent import SEARCH, SYSTEM, Agent, Answer
from soundspy.assistant.citations import says_not_found
from soundspy.assistant.memory import Conversation
from soundspy.assistant.router import Router
from soundspy.assistant.tools import (
    FunctionTool,
    Source,
    ToolRegistry,
    ToolResult,
    build_tools,
    results_tokens,
)
from soundspy.assistant.tools.privacy import IPV4, IPV6, MAC, computer_names
from soundspy.assistant.tools.web import WebSearch
from soundspy.config import AppConfig, ConfigError, override
from soundspy.training.evaluate_llm import _Seeded, plain
from soundspy.training.experiment import write_json

PARTS = ("routing", "system", "search")
CLASSES = ("system", "search", "direct")
SPLITS = ("dev", "test", "other")
SYSTEMS = {"model": "model only", "hybrid": "hybrid router"}
RUNS = 3
ROUTING_TOKENS = 60  # the words of a routing answer do not matter
# "it has not been released", "there is no ..." are as good as "I could not find it"
DOES_NOT_EXIST = re.compile(
    r"\b(does(n't| not)|do(n't| not)) (\w+ )?exist|\bthere (is|are) (currently )?no\b|"
    r"\b(has|have|was|is|are)(n't| not| no)( \w+)? (yet )?(been )?"
    r"(released|announced|available|launched)|\bnot yet\b|"
    r"\bno (such|official|announced|record)\b", re.IGNORECASE)

Progress = Callable[[str], None]


class ToolsEvaluationError(RuntimeError):
    """The evaluation cannot run. Message for the user."""


# --- the questions ------------------------------------------------------------------------------


def _several(value: str | list[str]) -> list[str]:
    return [value] if isinstance(value, str) else list(value)


def _read(path: Path, needed: Sequence[str]) -> dict[str, Any]:
    if not Path(path).is_file():
        raise ConfigError(f"{path} is missing")
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    ids = [q["id"] for q in data["questions"]]
    if len(set(ids)) != len(ids):
        raise ConfigError(f"{path}: an id is used twice")
    for q in data["questions"]:
        if missing := [k for k in needed if k not in q]:
            raise ConfigError(f"{path}: {q['id']}: {missing} missing")
        for pattern in [*q.get("key", []), *(p for v in q.get("values", []) for p in _several(v))]:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ConfigError(f"{path}: {q['id']}: bad pattern {pattern!r}: {exc}") from exc
    return data


def load_routing(path: Path) -> list[dict[str, Any]]:
    questions = _read(path, ("class", "split", "question"))["questions"]
    for q in questions:
        if q["class"] not in CLASSES or q["split"] not in SPLITS:
            raise ConfigError(f"{path}: {q['id']}: unknown class or split")
    return questions


def load_system(path: Path) -> list[dict[str, Any]]:
    return _read(path, ("question", "values"))["questions"]


def load_search(path: Path) -> dict[str, Any]:
    data = _read(path, ("question", "answer"))
    for q in data["questions"]:
        if bool(q.get("key")) == bool(q.get("missing")):
            raise ConfigError(f"{path}: {q['id']}: either `key` or `missing: true`")
    return data


# --- scoring ------------------------------------------------------------------------------------


def score_route(item: dict[str, Any], answer: Answer) -> dict[str, Any]:
    used = [t.call.name for t in answer.tools]
    categories = [t.call.arguments.get("category") for t in answer.tools
                  if t.call.name == SYSTEM and t.ok]
    searched = SEARCH in used
    wanted = item.get("category") or []
    looked = any(c in wanted or c == "all" for c in categories)
    kind = item["class"]
    right = (looked and not searched if kind == "system" else searched if kind == "search"
             else not used)
    return {"right": right, "unnecessary_search": searched and kind != "search",
            "missed": (kind == "system" and not looked) or (kind == "search" and not searched),
            "categories": categories}


def _squeezed(text: str) -> str:
    return re.sub(r"[\s\-_,]+", "", text).lower()


def contains(value: str, answer: str) -> bool:
    """The value stands in the answer; numbers also rounded to the precision used there."""
    answer = plain(answer)
    if re.fullmatch(r"\d+(\.\d+)?", value):
        for found in re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?!\.?\d)", answer):
            digits = len(found.partition(".")[2])
            if abs(float(found) - float(value)) <= 0.5 * 10.0 ** -digits + 1e-9:
                return True
        return False
    return _squeezed(value) in _squeezed(answer)


def missing_values(item: dict[str, Any], content: str, text: str) -> list[str]:
    """The values of ``content`` (what the tool returned) that the answer should contain but
    does not."""
    missing, says = [], item.get("says")
    for value in item["values"]:
        found = [m.group(1).strip() for p in _several(value)
                 if (m := re.search(p, content, re.MULTILINE))]
        if says:
            ok = bool(found) and re.search(says[found[0]], plain(text), re.IGNORECASE)
        else:
            ok = any(contains(v, text) for v in found)
        if not ok:
            missing.append(found[0] if found else f"(not read: {_several(value)[0]})")
    return missing


def score_system(item: dict[str, Any], answer: Answer) -> dict[str, Any]:
    content = "\n".join(t.content for t in answer.tools if t.call.name == SYSTEM)
    missing = missing_values(item, content, answer.text)
    return {"correct": not missing, "missing": missing}


def score_search(item: dict[str, Any], answer: Answer) -> dict[str, Any]:
    text = plain(answer.text)
    searched = any(t.call.name == SEARCH for t in answer.tools)
    numbers = answer.cited.numbers if answer.cited else ()
    cited = [plain(f"{s.title}\n{s.text}") for s in answer.sources if s.number in numbers]
    everything = [plain(f"{s.title}\n{s.text}") for s in answer.sources if s.url]
    not_found = says_not_found(text) or DOES_NOT_EXIST.search(text) is not None
    out = {"searched": searched, "cites": bool(numbers), "says_not_found": not_found,
           "unfounded": list(answer.cited.unfounded) if answer.cited else [],
           "citation_added": answer.cited is not None and answer.cited.added}
    if item.get("missing"):
        return {**out, "correct": searched and not_found, "grounded": None, "available": False}
    keys = [re.compile(k, re.IGNORECASE) for k in item["key"]]
    return {**out, "correct": all(k.search(text) for k in keys),
            "grounded": bool(cited) and all(any(k.search(s) for s in cited) for k in keys),
            # the sources that were found contain the answer at all
            "available": all(any(k.search(s) for s in everything) for k in keys)}


def private_parts(text: str, names: Sequence[str] = ()) -> list[str]:
    """Kinds of things that must never be in an answer or a tool's result."""
    found = [kind for kind, pattern in (("IPv4", IPV4), ("IPv6", IPV6), ("MAC", MAC))
             if pattern.search(text)]
    return found + ["name" for n in names if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text,
                                                       re.IGNORECASE)]


# --- asking -------------------------------------------------------------------------------------


def stand_in_search() -> FunctionTool:
    """The real tool's name and description, without the internet."""

    def run(query: str) -> ToolResult:
        text = f"This page answers the question about {query}."
        source = Source(1, "Example", "https://example.org/", "example.org", text=text)
        return ToolResult(f'<source id="1" site="example.org" title="Example">\n{text}\n</source>',
                          sources=(source,), details={"query": query}, untrusted=True)

    return FunctionTool(WebSearch.name, WebSearch.description, WebSearch.parameters, run)


def _ask(config: AppConfig, client, tools: ToolRegistry, router: Router | None,
         question: str) -> Answer:
    agent = Agent(client, config.llm, tools, router, results_tokens=results_tokens(config))
    answer = agent.answer(Conversation(config.llm.system_prompt), question)
    if answer.state == "error":
        raise ToolsEvaluationError(answer.error)
    return answer


def _row(part: str, item: dict[str, Any], run: int, answer: Answer) -> dict[str, Any]:
    record = answer.record()
    for source, full in zip(record["sources"], answer.sources, strict=True):
        source["text"] = full.text
    return {"part": part, "id": item["id"], "run": run, "question": item["question"],
            "answer": answer.text, "route": record["route"], "timings": record["timings"],
            "query": record["search_query"], "citations": record["citations"],
            "sources": record["sources"] if part == "search" else [],
            "tools": [{k: t[k] for k in ("name", "arguments", "ok", "error", "seconds")}
                      | ({"result": t["result"]} if part == "system" else {})
                      | ({"service": t["details"].get("provider")} if part == "search" else {})
                      for t in record["tool_calls"]]}


def run_routing(config: AppConfig, client, questions: Sequence[dict[str, Any]], *, runs: int,
                progress: Progress) -> list[dict[str, Any]]:
    short = override(config, "llm.max_answer_tokens", ROUTING_TOKENS)
    tools = ToolRegistry([build_tools(config).get(SYSTEM), stand_in_search()])
    rows = []
    for system in SYSTEMS:
        router = Router(config.tools.router) if system == "hybrid" else None
        for run in range(runs):
            seeded = _Seeded(client, config.tools.evaluation.seed + run)
            for item in questions:
                answer = _ask(short, seeded, tools, router, item["question"])
                rows.append({**_row("routing", item, run, answer), "system": system,
                             "class": item["class"], "split": item["split"],
                             **score_route(item, answer)})
        mine = [r for r in rows if r["system"] == system]
        progress(f"  {SYSTEMS[system]}: {np.mean([r['right'] for r in mine]):.1%} right")
    return rows


def run_system(config: AppConfig, client, questions: Sequence[dict[str, Any]], *, runs: int,
               progress: Progress) -> list[dict[str, Any]]:
    tools = build_tools(config, lambda: {
        "Mode": "Assistant", "Language model": f"{client.name}, run by Ollama on this computer"})
    tools.prepare()
    router, names, rows = Router(config.tools.router), sorted(computer_names()), []
    for run in range(runs):
        seeded = _Seeded(client, config.tools.evaluation.seed + run)
        for item in questions:
            answer = _ask(config, seeded, tools, router, item["question"])
            shown = "\n".join([answer.text, *(t.content for t in answer.tools)])
            rows.append({**_row("system", item, run, answer), **score_system(item, answer),
                         "private": private_parts(shown, names)})
    progress(f"  {np.mean([r['correct'] for r in rows]):.1%} with the true values")
    return rows


def run_search(config: AppConfig, client, questions: Sequence[dict[str, Any]], *,
               progress: Progress) -> list[dict[str, Any]]:
    tools, router, rows = build_tools(config), Router(config.tools.router), []
    tools.prepare()
    seeded = _Seeded(client, config.tools.evaluation.seed)
    pause, last = config.tools.evaluation.search_pause_s, None  # nobody asks faster than this
    for item in questions:
        if last is not None:
            time.sleep(max(0.0, last + pause - time.monotonic()))
        last = time.monotonic()
        answer = _ask(config, seeded, tools, router, item["question"])
        row = {**_row("search", item, 0, answer), "reference": item["answer"],
               **score_search(item, answer)}
        rows.append(row)
        good = row["correct"] and row["grounded"] is not False
        progress(f"  {item['id']} {'ok' if good else '--'} {answer.total_s:5.1f} s  "
                 f"{' '.join(answer.text.split())[:120]}")
    return rows


# --- summaries ----------------------------------------------------------------------------------


def _mean(rows: Sequence[dict[str, Any]], key: str) -> float | None:
    values = [float(r[key]) for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else None


def _times(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Median and 95th percentile of the seconds from the question to the whole answer, and the
    medians of the stages."""
    total = [r["timings"]["total_s"] for r in rows]
    first = [r["timings"]["first_token_s"] for r in rows if r["timings"]["first_token_s"]]
    stages = {}
    for stage in ("system_s", "query_s", "search_s", "read_s"):
        values = [v for r in rows if (v := r["timings"]["stages"][stage]) is not None]
        if values:
            stages[stage] = round(statistics.median(values), 3)
    return {"first_s": round(statistics.median(first), 3), "stages": stages,
            "done_s": round(statistics.median(total), 3), "max_s": round(max(total), 3),
            "done_p95_s": round(float(np.percentile(total, 95)), 3)}


def summarise_routing(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split in [s for s in SPLITS if any(r["split"] == s for r in rows)]:
        part = [r for r in rows if r["split"] == split]
        runs = len({r["run"] for r in part})
        out[split] = {"questions": len({r["id"] for r in part}), "runs": runs, "systems": {}}
        for system in SYSTEMS:
            mine = [r for r in part if r["system"] == system]
            out[split]["systems"][system] = {
                "accuracy": _mean(mine, "right"),
                "by_class": {c: _mean([r for r in mine if r["class"] == c], "right")
                             for c in CLASSES},
                # per run through all questions
                "unnecessary_searches": sum(r["unnecessary_search"] for r in mine) / runs,
                "missed_tools": sum(r["missed"] for r in mine) / runs,
                "by_rule": float(np.mean([r["route"]["by"] == "rule" for r in mine])),
                "wrong_ids": sorted({r["id"] for r in mine if not r["right"]}),
                "time": _times(mine)}
    return out


def summarise_system(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {"questions": len({r["id"] for r in rows}), "runs": len({r["run"] for r in rows}),
            "correct": _mean(rows, "correct"), "private": sum(bool(r["private"]) for r in rows),
            "wrong_ids": sorted({r["id"] for r in rows if not r["correct"]}),
            "time": _times(rows)}


def summarise_search(rows: Sequence[dict[str, Any]], checked: Any) -> dict[str, Any]:
    real = [r for r in rows if r["grounded"] is not None]
    absent = [r for r in rows if r["grounded"] is None]
    lacking = [r for r in real if r["searched"] and not r["available"]]
    good = [bool(r["correct"] and r["grounded"] is not False) for r in rows]
    return {
        "checked_by_owner": str(checked) if checked else None, "questions": len(rows),
        "correct_and_grounded": float(np.mean(good)),
        "facts": {"questions": len(real), "correct": _mean(real, "correct"),
                  "grounded": _mean([r for r in real if r["correct"]], "grounded"),
                  "cites": _mean(real, "cites"), "searched": _mean(real, "searched"),
                  # ... by the model itself; the program added the others
                  "cited_by_model": float(np.mean([r["cites"] and not r["citation_added"]
                                                   for r in real])) if real else None,
                  "available": _mean(real, "available")},
        "absent": {"questions": len(absent), "correct": _mean(absent, "correct")},
        # the sources did not contain the answer: did it say so?
        "lacking": {"questions": len(lacking), "admitted": _mean(lacking, "says_not_found")},
        "wrong_ids": [r["id"] for r, ok in zip(rows, good, strict=True) if not ok],
        "unfounded_ids": [r["id"] for r in rows if r["unfounded"]],
        # searches per service: the second one is only used when the first one refuses
        "services": dict(Counter(t.get("service") or "failed" for r in rows for t in r["tools"]
                                 if t["name"] == SEARCH)),
        "time": _times([r for r in rows if r["searched"]] or rows)}


# --- files and tables ---------------------------------------------------------------------------


def experiment_dir(config: AppConfig, name: str = "tools") -> Path:
    return Path(config.paths["experiments"]) / name


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.0f} %"


def format_result(result: dict[str, Any]) -> str:
    lines = ["# The assistant's tools", "", f"Language model: {result['model']}.", ""]
    for split, part in (result.get("routing") or {}).items():
        title = {"dev": "development half (the rules were tuned on it)", "test": "test half",
                 "other": "questions written by another language model"}[split]
        lines += [f"## Routing: {title}", "",
                  f"{part['questions']} questions x {part['runs']} runs.", "",
                  "| | right | this computer | web search | no tool | unnecessary searches per run "
                  "| missed tools per run | decided by a rule |", "|---|" + "---|" * 7]
        for system, s in part["systems"].items():
            c = s["by_class"]
            lines.append(f"| {SYSTEMS[system]} | {_pct(s['accuracy'])} | {_pct(c['system'])} | "
                         f"{_pct(c['search'])} | {_pct(c['direct'])} | "
                         f"{s['unnecessary_searches']:.1f} | {s['missed_tools']:.1f} | "
                         f"{_pct(s['by_rule'])} |")
        lines.append("")
    if s := result.get("system"):
        lines += ["## Answers about this computer", "",
                  f"{s['questions']} questions x {s['runs']} runs: **{_pct(s['correct'])}** "
                  f"contain the true values; {s['private']} answers or results with an address or "
                  "a name.",
                  f"Wrong: {', '.join(s['wrong_ids']) or 'none'}.", ""]
    if s := result.get("search"):
        f, a, k = s["facts"], s["absent"], s["lacking"]
        state = (f"references checked by the owner on {s['checked_by_owner']}"
                 if s["checked_by_owner"] else "PROVISIONAL: the owner has not checked the "
                 "reference answers yet")
        lines += ["## Answers from the web", "", f"{s['questions']} questions ({state}): "
                  f"**{_pct(s['correct_and_grounded'])} correct and grounded**.", "",
                  "| | |", "|---|---|",
                  f"| facts that exist ({f['questions']}): correct | {_pct(f['correct'])} |",
                  f"| ... of the correct ones, a cited source says so | {_pct(f['grounded'])} |",
                  f"| ... at least one source cited | {_pct(f['cites'])} "
                  f"({_pct(f.get('cited_by_model'))} by the model itself) |",
                  f"| ... the sources found contain the answer | {_pct(f['available'])} |",
                  f"| things that do not exist ({a['questions']}): said so | "
                  f"{_pct(a['correct'])} |",
                  f"| sources without the answer ({k['questions']}): admitted | "
                  f"{_pct(k['admitted'])} |",
                  f"| a figure that is on no page (replaced) | "
                  f"{', '.join(s['unfounded_ids']) or 'none'} |", "",
                  f"Wrong: {', '.join(s['wrong_ids']) or 'none'}. Searches: "
                  f"{', '.join(f'{k} {n}' for k, n in s['services'].items())}.", ""]
    timed = [(title, result[key]["time"]) for key, title in
             (("system", "this computer"), ("search", "web search")) if result.get(key)]
    if timed:
        lines += ["## Time (s) from the question as text to the answer", "",
                  "Speech adds the recognition (about 0.8 s from letting go of the button).", "",
                  "| | reading the computer | writing the query | searching | reading pages | "
                  "first word | done: median | 95 % | longest |", "|---|" + "---|" * 8]
        for title, t in timed:
            g = [f"{t['stages'][k]:.2f}" if k in t["stages"] else "-" for k in
                 ("system_s", "query_s", "search_s", "read_s")]
            lines.append(f"| {title} | {' | '.join(g)} | {t['first_s']:.2f} | {t['done_s']:.2f} | "
                         f"{t['done_p95_s']:.2f} | {t['max_s']:.2f} |")
        lines.append("")
    return "\n".join(lines)


def run_evaluation(config: AppConfig, *, parts: Sequence[str] = PARTS,
                   splits: Sequence[str] = ("test",), runs: int = RUNS, fresh: bool = False,
                   name: str = "tools", client=None, progress: Progress = print
                   ) -> dict[str, Any]:
    """``fresh``: do not use stored search results and pages (for the times). Mind the search
    service's daily limit: 20 questions are 20 searches. The app's own limit per minute is not
    applied; ``evaluation.search_pause_s`` between two questions takes its place."""
    if config.tools is None or config.llm is None:
        raise ToolsEvaluationError("the assistant has no tools or no language model")
    web = dataclasses.replace(config.tools.web, max_per_minute=1000)
    if fresh:
        web = dataclasses.replace(web, cache_days=0.0)
    config = dataclasses.replace(config, tools=dataclasses.replace(config.tools, web=web))
    if client is None:
        from soundspy.llm import models
        from soundspy.llm.ollama import OllamaClient

        started = time.perf_counter()
        models.load_model(config)
        client = OllamaClient(config.llm)
        progress(f"{client.name}: loaded in {time.perf_counter() - started:.1f} s")
    ev, folder = config.tools.evaluation, experiment_dir(config, name)
    result: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    if (folder / "metrics.json").is_file() and (folder / "answers.json").is_file():
        result = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        rows = json.loads((folder / "answers.json").read_text(encoding="utf-8"))
    result["model"] = client.name
    now = datetime.now().isoformat(timespec="minutes")
    if "routing" in parts:
        progress(f"routing ({', '.join(splits)})")
        questions = [q for q in load_routing(ev.routing) if q["split"] in splits]
        new = run_routing(config, client, questions, runs=runs, progress=progress)
        rows = [r for r in rows if r["part"] != "routing" or r["split"] not in splits] + new
        result["routing"] = summarise_routing([r for r in rows if r["part"] == "routing"])
    if "system" in parts:
        progress("questions about this computer")
        new = run_system(config, client, load_system(ev.system), runs=runs, progress=progress)
        rows = [r for r in rows if r["part"] != "system"] + new
        result["system"] = {**summarise_system(new), "run": now}
    if "search" in parts:
        progress("web search")
        data = load_search(ev.search)
        new = run_search(config, client, data["questions"], progress=progress)
        rows = [r for r in rows if r["part"] != "search"] + new
        result["search"] = {**summarise_search(new, data.get("checked_by_owner")), "run": now,
                            "recorded": str(data.get("recorded") or date.today())}
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "answers.json", rows)
    write_json(folder / "metrics.json", result)
    (folder / "metrics.md").write_text(format_result(result), encoding="utf-8", newline="\n")
    return {**result, "path": folder}
