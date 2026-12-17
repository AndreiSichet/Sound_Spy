"""The evaluation of the assistant's tools (step 11): the question sets, scoring of the routing,
of answers about this computer and from the web, a whole run against ``tests/fake_ollama.py``."""

from __future__ import annotations

import dataclasses
import json
from collections import Counter

import pytest

from soundspy.assistant.agent import Answer
from soundspy.assistant.citations import Cited
from soundspy.assistant.router import Router
from soundspy.assistant.tools import FunctionTool, Source, ToolRegistry, ToolResult
from soundspy.config import ConfigError, load_config
from soundspy.llm.base import ToolCall
from soundspy.training import evaluate_tools as et


def _used(name: str, content: str = "", ok: bool = True, **arguments) -> ToolResult:
    return ToolResult(content, error=None if ok else "failed", call=ToolCall(name, arguments))


def _answer(text: str = "", *tools: ToolResult, sources=(), cited=()) -> Answer:
    return Answer("m", text, "done", tools=list(tools), sources=tuple(sources),
                  cited=Cited(text, tuple(cited), "model"))


# --- the questions ------------------------------------------------------------------------------


def test_the_question_sets_are_complete() -> None:
    ev = load_config().tools.evaluation
    routing = et.load_routing(ev.routing)
    main = [q for q in routing if q["split"] != "other"]
    assert Counter(q["class"] for q in main) == {"system": 30, "search": 25, "direct": 25}
    assert Counter(q["split"] for q in main) == {"dev": 40, "test": 40}
    assert all(q.get("category") for q in routing if q["class"] == "system")
    texts = [q["question"].lower() for q in routing]
    assert len(set(texts)) == len(texts)  # no question of one half in another
    assert len(et.load_system(ev.system)) == 20
    search = et.load_search(ev.search)
    assert len(search["questions"]) == 20
    for q in search["questions"]:  # the owner can check them, and they match themselves
        assert q["answer"] and (q.get("url") or q.get("missing")), q["id"]
        for pattern in q.get("key", []):
            assert et.re.search(pattern, et.plain(q["answer"]), et.re.IGNORECASE), q["id"]


def test_the_rules_never_send_a_question_the_wrong_way() -> None:
    """Rules are for the clear cases; everything else is left to the model."""
    config = load_config()
    router = Router(config.tools.router)
    for q in et.load_routing(config.tools.evaluation.routing):
        plan = router.decide(q["question"], "auto")
        if plan.search:
            assert q["class"] == "search", q["question"]
        if plan.category:  # or both: "Is there a newer driver for my graphics card?"
            assert q["class"] == "system" or plan.search, q["question"]


@pytest.mark.parametrize(("text", "message"), [
    ("questions: [{id: a, question: q, key: ['('], answer: x}]", "bad pattern"),
    ("questions: [{id: a, question: q, key: [x], answer: x}, {id: a, question: q}]", "used twice"),
    ("questions: [{id: a, question: q, key: [x]}]", "missing"),
    ("questions: [{id: a, question: q, answer: x}]", "either"),
])
def test_mistakes_in_a_set_are_found(tmp_path, text, message) -> None:
    path = tmp_path / "set.yaml"
    path.write_text(text, "utf-8")
    with pytest.raises(ConfigError, match=message):
        et.load_search(path)
    with pytest.raises(ConfigError, match="missing"):
        et.load_search(tmp_path / "nothing.yaml")


# --- scoring ------------------------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "tools", "right", "unnecessary", "missed"), [
    ("system", [("get_system_info", "gpu")], True, False, False),
    ("system", [("get_system_info", "all")], True, False, False),
    ("system", [("get_system_info", "cpu")], False, False, True),
    ("system", [("get_system_info", "gpu"), ("web_search", None)], False, True, False),
    ("system", [], False, False, True),
    ("search", [("web_search", None)], True, False, False),
    ("search", [("get_system_info", "gpu")], False, False, True),
    ("direct", [], True, False, False),
    ("direct", [("web_search", None)], False, True, False),
    ("direct", [("get_system_info", "gpu")], False, False, False),
])
def test_routing_is_scored(kind, tools, right, unnecessary, missed) -> None:
    item = {"class": kind, "category": ["gpu"] if kind == "system" else None}
    score = et.score_route(item, _answer("x", *(_used(n, category=c) for n, c in tools)))
    assert (score["right"], score["unnecessary_search"], score["missed"]) == (
        right, unnecessary, missed)


@pytest.mark.parametrize(("value", "answer", "found"), [
    ("8.53", "About 8.5 GB are free.", True),
    ("8.53", "About 9 GB are free.", True),
    ("8.53", "About 8.6 GB are free.", False),
    ("16", "It has 16GB.", True),
    ("16", "It has 160 GB.", False),
    ("1234", "1,234 MB", True),
    ("i5-12450H", "an Intel Core i5 12450H", True),
    ("RTX 3050 Ti", "an RTX 3050", False),
])
def test_values_are_found_as_people_write_them(value, answer, found) -> None:
    assert et.contains(value, answer) is found


def test_system_answers_are_compared_with_what_the_tool_read() -> None:
    item = {"values": [r"VRAM\): ([\d.]+) GB total", [r"Nothing: (\d+)", r"GPU\): (.+)$"]]}
    read = _used("get_system_info", "GPU): Testcard\n(VRAM): 4.0 GB total", category="gpu")
    assert et.score_system(item, _answer("A Testcard with 4 GB.", read))["correct"]
    wrong = et.score_system(item, _answer("A Testcard with 8 GB.", read))
    assert not wrong["correct"] and wrong["missing"] == ["4.0"]
    unread = et.score_system(item, _answer("A Testcard with 4 GB."))  # right, but a guess
    assert not unread["correct"] and "not read" in unread["missing"][0]
    plugged = {"values": ["Power: (yes|no)"], "says": {"yes": "plugged in", "no": "battery"}}
    read = _used("get_system_info", "Power: no", category="battery")
    assert et.score_system(plugged, _answer("It runs on battery.", read))["correct"]
    assert not et.score_system(plugged, _answer("It is plugged in.", read))["correct"]


def test_search_answers_must_be_right_for_the_right_reason() -> None:
    item = {"key": [r"\b599\b"], "answer": "599 dollars"}
    pages = (Source(1, "Shop", "https://a.example/", "a.example", text="It costs 599 dollars."),
             Source(2, "Blog", "https://b.example/", "b.example", text="I like it."))
    search = _used("web_search", query="price")

    def score(text, cited=(), tools=(search,), sources=pages):
        return et.score_search(item, _answer(text, *tools, sources=sources, cited=cited))

    good = score("599 dollars [1]", [1])
    assert good["correct"] and good["grounded"] and good["cites"] and good["available"]
    assert not score("599 dollars [2]", [2])["grounded"]  # this page does not say so
    from_memory = score("599 dollars", tools=(), sources=())
    assert from_memory["correct"] and not from_memory["grounded"] and not from_memory["searched"]
    lacking = score("I could not find the price.", sources=pages[1:])
    assert not lacking["correct"] and not lacking["available"] and lacking["says_not_found"]


@pytest.mark.parametrize(("text", "right"), [
    ("I could not find a Testcard 12000.", True),
    ("There is no Testcard 12000.", True),
    ("It has not been released.", True),
    ("The sources do not mention it.", True),
    ("The Testcard 12000 costs 5000 dollars [1].", False),
])
def test_things_that_do_not_exist(text, right) -> None:
    item = {"missing": True, "answer": "does not exist"}
    score = et.score_search(item, _answer(text, _used("web_search", query="x")))
    assert score["correct"] is right and score["grounded"] is None
    assert not et.score_search(item, _answer(text))["correct"]  # without a search: a guess


def test_private_parts_are_noticed() -> None:
    assert et.private_parts("at 192.168.1.20", ["ada"]) == ["IPv4"]
    assert et.private_parts("00-1A-2B-3C-4D-5E and Ada's laptop", ["ada"]) == ["MAC", "name"]
    assert et.private_parts("Drive C: 8.5 GB, adapter, version 10.0.26300", ["ada"]) == []


# --- a whole run --------------------------------------------------------------------------------

ROUTING = """questions:
  - {id: a, class: system, category: [gpu], split: test, question: "What GPU do I have?"}
  - {id: b, class: search, split: test, question: "Search the web for Testcard news"}
  - {id: c, class: direct, split: test, question: "What is a transistor?"}
  - {id: d, class: direct, split: dev, question: "What is a diode?"}
"""
SYSTEM = """questions:
  - {id: y, question: "What GPU do I have?", values: ['GPU\\): (.+)$']}
"""
SEARCH = """recorded: 2026-12-16
checked_by_owner: null
questions:
  - {id: r, question: "What is the price of the Testcard?", answer: "599", key: ['599'], url: x}
  - {id: n, question: "What is the price of the Testcard 12000?", answer: none, missing: true}
"""


@pytest.fixture
def small(config, fake_ollama, tmp_path, monkeypatch):
    """The project configuration with tiny sets, stand-in tools and no waiting."""
    tools = load_config().tools
    for name, text in (("routing", ROUTING), ("system", SYSTEM), ("search", SEARCH)):
        (tmp_path / f"{name}.yaml").write_text(text, "utf-8")
    tools = dataclasses.replace(tools, evaluation=dataclasses.replace(
        tools.evaluation, **{n: tmp_path / f"{n}.yaml" for n in et.PARTS}))
    config = dataclasses.replace(fake_ollama.use(config), tools=tools, paths={
        **config.paths, "experiments": tmp_path / "experiments"})

    def info(category: str) -> ToolResult:
        text = "Graphics card (GPU): Testcard"
        return ToolResult(text, sources=(Source(1, "This computer", "", "", text=text),))

    def search(query: str) -> ToolResult:
        text = "The Testcard costs 599 dollars."
        return ToolResult(text, sources=(Source(1, "Shop", "https://a.example/", "a.example",
                                                text=text),),
                          details={"query": query, "provider": "Firecrawl"}, untrusted=True)

    monkeypatch.setattr(et, "build_tools", lambda *a: ToolRegistry([
        FunctionTool("get_system_info", "d", {"type": "object", "properties": {
            "category": {"type": "string"}}}, info),
        FunctionTool("web_search", "d", {"type": "object", "properties": {
            "query": {"type": "string"}}}, search)]))
    waits = []
    monkeypatch.setattr(et.time, "sleep", lambda s: waits.append(s) if s else None)
    return config, fake_ollama, waits


def test_a_whole_run(small) -> None:
    config, server, waits = small

    def reply(body) -> str:
        last = body["messages"][-1]
        if "web search engine" in last["content"]:
            return "Testcard price"
        if last["role"] == "tool":
            return ("I could not find it." if "12000" in str(body["messages"]) else
                    "599 dollars [1]." if "599" in last["content"] else "A Testcard.")
        return "From memory."

    server.default = reply
    said = []
    result = et.run_evaluation(config, runs=2, progress=said.append)
    test = result["routing"]["test"]
    assert test["questions"] == 3 and test["runs"] == 2
    model, hybrid = test["systems"]["model"], test["systems"]["hybrid"]
    assert hybrid["accuracy"] == 1.0 and hybrid["by_rule"] == pytest.approx(2 / 3)
    assert model["accuracy"] == pytest.approx(1 / 3) and model["missed_tools"] == 2
    assert model["wrong_ids"] == ["a", "b"] and model["by_rule"] == 0
    assert result["system"]["correct"] == 1.0 and result["system"]["private"] == 0
    search = result["search"]
    assert search["correct_and_grounded"] == 1.0 and search["absent"]["correct"] == 1.0
    assert search["services"] == {"Firecrawl": 2} and search["checked_by_owner"] is None
    assert len(waits) == 1 and 5 < waits[0] <= 6.5  # no faster than the app would allow a user

    folder = result["path"]
    table = (folder / "metrics.md").read_text("utf-8")
    assert "PROVISIONAL" in table and "Firecrawl 2" in table and "## Time" in table
    rows = json.loads((folder / "answers.json").read_text("utf-8"))
    assert Counter(r["part"] for r in rows) == {"routing": 12, "system": 2, "search": 2}

    # one part again: the others stay; another half is added to the routing
    server.default = "From memory."
    again = et.run_evaluation(config, parts=("routing",), splits=("dev",), runs=1,
                              progress=said.append)
    assert set(again["routing"]) == {"test", "dev"} and again["search"] == search
    assert again["routing"]["dev"]["systems"]["hybrid"]["accuracy"] == 1.0


def test_without_tools_or_model_it_says_so(config) -> None:
    with pytest.raises(et.ToolsEvaluationError, match="no tools"):
        et.run_evaluation(config, client=object())
