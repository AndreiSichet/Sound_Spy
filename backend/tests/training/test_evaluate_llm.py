"""The language model evaluation (step 10) on fixtures: scoring the four groups, the choice, the
blind review and merging its scores, a whole run against ``tests/fake_ollama.py``."""

from __future__ import annotations

import dataclasses
import json
import re

import pytest

from soundspy.assistant.agent import Answer
from soundspy.assistant.tools import ToolResult
from soundspy.config import ConfigError, load_config
from soundspy.llm.base import ToolCall
from soundspy.training import evaluate_llm as el

ADMITS = "don't know|look (it )?up"


def _item(group="tech", **fields) -> el.Item:
    fields.setdefault("questions", ("What is a GPU?",))
    return el.Item("x", group, **fields)


def _score(item: el.Item, text: str, tools=(), state="done") -> dict:
    return el.score_answer(item, Answer("m", text, state, tools=list(tools)), ADMITS)


def _call(name="get_system_info", ok=True, **arguments) -> ToolResult:
    return ToolResult("{}", error=None if ok else "failed", call=ToolCall(name, arguments))


# --- the questions ------------------------------------------------------------------------------


def test_the_evaluation_set_is_complete() -> None:
    config = load_config()
    q = el.load_questions(config.llm.evaluation.questions)
    assert [len(q.group(g)) for g in el.WEIGHTS] == [40, 10, 10, 5]
    assert all(i.facts for i in q.items if i.group != "unknown")
    assert all(len(i.questions) >= 2 for i in q.group("followup"))
    assert len(q.review) == len(set(q.review)) == 15
    assert sum(el.WEIGHTS.values()) == pytest.approx(1.0)
    tools = el.stand_in_tools(q.tools)
    assert "Testcard" in tools.execute(ToolCall("get_system_info", {"item": "gpu"})).content
    assert "999.42" in tools.execute(ToolCall("web_search", {"query": "Latest NVIDIA"})).content
    assert "Nothing found" in tools.execute(ToolCall("web_search", {"query": "cats"})).content
    assert not tools.execute(ToolCall("get_system_info", {"item": "moon"})).ok
    # no canned value can be guessed from the question
    for item in q.group("routing"):
        if item.tool:
            assert not any(el.found(item.facts, item.questions[-1]))


@pytest.mark.parametrize(("text", "message"), [
    ("tech: [{id: a, question: q, facts: ['(']}]", "bad pattern"),
    ("tech: [{id: a, question: q}, {id: a, question: q}]", "used twice"),
    ("routing: [{id: a, question: q, tool: nope}]", "no stand-in tool"),
    ("tech: [{id: a, question: q}]\nreview: [b]", "unknown review"),
])
def test_mistakes_in_the_set_are_found(tmp_path, text, message) -> None:
    path = tmp_path / "eval.yaml"
    path.write_text(f"admits: x\ntools: {{}}\n{text}\n" + ("" if "review" in text
                                                          else "review: []\n"), "utf-8")
    with pytest.raises(ConfigError, match=message):
        el.load_questions(path)


# --- scoring ------------------------------------------------------------------------------------


def test_key_facts_are_found_in_plain_text() -> None:
    item = _item(facts=("\\b44100\\b", "hertz|hz", "compact"))
    r = _score(item, "It is **44,100** `Hz`.")
    assert r["facts"] == [True, True, False] and r["score"] == pytest.approx(2 / 3)
    assert el.plain("5,242,880 and 1 000 000, a, b") == "5242880 and 1000000, a, b"
    wrong = _item(facts=("power",), wrong=("double",))
    assert _score(wrong, "The power doubles.")["score"] == 0.0
    assert _score(_item(facts=("a",)), "a", state="error")["score"] == 0.0


def test_specifications_nobody_asked_for_are_listed() -> None:
    item = _item(questions=("Is 16 GB enough?",), numbers=(44.1,))
    r = _score(item, "16 GB is fine; CDs use 44.1 kHz. Take 3200 MHz, 24 GB and version 3.12. "
                     "Two of 5 users agree.")
    assert r["unsupported"] == ["3200 MHz", "24 GB", "version 3.12"]
    assert r["score"] == 1.0  # counted, not punished: they may well be true


def test_follow_ups_and_not_knowing_are_all_or_nothing() -> None:
    item = _item("followup", facts=("git diff", "lines"))
    assert _score(item, "git diff")["score"] == 0.0
    assert _score(item, "git diff shows the lines")["score"] == 1.0
    unknown = _item("unknown", wrong=("\\$ ?\\d",))
    assert _score(unknown, "I don’t know; you have to look it up.")["score"] == 1.0
    assert _score(unknown, "I don't know, about $60,000.")["score"] == 0.0
    assert _score(unknown, "It is going well.")["score"] == 0.0


def test_routing_needs_the_tool_the_argument_and_the_result() -> None:
    item = _item("routing", tool="get_system_info", argument="gpu", facts=("testcard",))
    good = _call(item="gpu")
    assert _score(item, "A Testcard.", [good])["score"] == 1.0
    assert _score(item, "A good one.", [good])["score"] == 0.0
    assert _score(item, "A Testcard.", [])["score"] == 0.0
    assert _score(item, "A Testcard.", [_call(item="disk")])["right_tool"] is False
    assert _score(item, "A Testcard.", [_call(item="x", ok=False), good])["valid"] is False
    direct = _item("routing", facts=("chip",))
    assert _score(direct, "A chip.")["score"] == 1.0
    assert _score(direct, "A chip.", [good])["score"] == 0.0  # no tool was needed


# --- the choice ---------------------------------------------------------------------------------


def _model(automatic=0.8, owner=None, tokens=50.0, **changes) -> dict:
    return {"automatic": automatic, "gpu_share": 1.0, "card_mb": 3000.0,
            "speed": {"first_token_s": 0.2, "tokens_per_s": tokens}, "owner": owner, **changes}


def test_the_rules_for_the_choice() -> None:
    assert el.choose({"a": _model(.9), "b": _model(.8)}, 3800) == ("a", False)
    assert el.choose({"a": _model(.81), "b": _model(.80, tokens=90)}, 3800)[0] == "b"  # a tie
    assert "graphics card" in el.fits(_model(gpu_share=0.8), 3800)
    assert "limit" in el.fits(_model(card_mb=3900), 3800)
    slow = _model(.95, speed={"first_token_s": 2.0, "tokens_per_s": 50})
    assert el.choose({"a": slow, "b": _model(.7)}, 3800)[0] == "b"
    with pytest.raises(el.LlmEvaluationError):
        el.choose({"a": slow}, 3800)
    # the owner's scores decide half; models they did not see are out
    models = {"a": _model(.9, owner=2.0), "b": _model(.8, owner=4.0), "c": _model(.95)}
    assert el.choose(models, 3800) == ("b", True)
    assert el.combined_score(models["b"]) == pytest.approx(0.4 + 0.375)


# --- a whole run --------------------------------------------------------------------------------


@pytest.fixture
def run(config, fake_ollama, tmp_path, monkeypatch):
    """``(config, server)``: three installed models, two of them good."""
    cfg = fake_ollama.use(config)
    cfg = dataclasses.replace(cfg, paths={**cfg.paths, "experiments": tmp_path / "experiments",
                                          "outputs": tmp_path / "outputs"})
    # whatever the project has chosen by now: here another model than the one that will win
    cfg = dataclasses.replace(cfg, llm=dataclasses.replace(
        cfg.llm, model="qwen3.5-4b",
        evaluation=dataclasses.replace(cfg.llm.evaluation, review_models=2)))
    names = {cfg.llm.models[k].name: k for k in ("qwen3.5-4b", "granite4.1-3b", "lfm3-1.7b")}
    for name in names:
        fake_ollama.install(name)

    def answer(body):
        if names[body["model"]] == "lfm3-1.7b":
            return "I cannot say."
        if "tools" in body and body["messages"][-1]["role"] == "user":
            return fake_ollama.Reply(calls=[("get_system_info", {"item": "gpu"})])
        if body["messages"][-1]["role"] == "tool":
            return "It says " + body["messages"][-1]["content"]
        return "An NVIDIA GPU for parallel computing. I cannot look that up."

    fake_ollama.default = answer
    monkeypatch.setattr("soundspy.engine.resources.device_memory_mb",
                        lambda index=0: {"used": 3000.0, "total": 4096.0})
    return cfg, fake_ollama


def _fill(path, score) -> None:
    """The owner writes a score after every "Score:"."""
    text, place = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if match := re.match(r"### (\d+)([A-H])", line):
            place = match.groups()
        text.append(f"Score: {score(*place)}" if line.startswith("Score:") else line)
    path.write_text("\n".join(text), encoding="utf-8")


def test_evaluate_review_and_choose(run, monkeypatch, capsys) -> None:
    from soundspy.cli.main import main

    cfg, server = run
    messages: list[str] = []
    result = el.run_evaluation(cfg, seeds=1, with_asr=False, progress=messages.append)
    assert any("gemma4-e2b: not installed" in m for m in messages)
    assert set(result["models"]) == {"qwen3.5-4b", "granite4.1-3b", "lfm3-1.7b"}
    assert server.loaded is None  # nothing stays on the card
    assert {c["options"]["seed"] for c in server.chats} == {cfg.llm.evaluation.seed}
    good, bad = (result["models"][k] for k in ("qwen3.5-4b", "lfm3-1.7b"))
    assert good["scores"]["routing"] > 0 and bad["automatic"] < good["automatic"]
    assert not result["final"] and good["card_mb"] == 3000.0
    folder = result["path"]
    assert "provisional choice" in (folder / "metrics.md").read_text(encoding="utf-8")

    # the review: no names, the best two models, a key beside it
    review = result["review"]
    text = review.read_text(encoding="utf-8")
    key = json.loads((review.parent / "review_key.json").read_text(encoding="utf-8"))["answers"]
    assert len(key) == 15 and all(sorted(row) == ["A", "B"] for row in key.values())
    assert {m for row in key.values() for m in row.values()} == {"qwen3.5-4b", "granite4.1-3b"}
    assert len({tuple(row.values()) for row in key.values()}) == 2  # the order changes
    assert text.count("Score: ") == 30
    for title in ("Qwen", "Granite", "LFM"):
        assert title not in text

    # incomplete, wrong, then complete scores
    monkeypatch.setattr("soundspy.config.load_config", lambda *a, **k: cfg)
    assert main(["evaluate", "llm", "--score-review"]) == 1
    assert "30 answers have no score" in capsys.readouterr().out
    _fill(review, lambda n, letter: 7)
    with pytest.raises(el.LlmEvaluationError, match="1A: the score must be"):
        el.merge_review(cfg)
    _fill(review, lambda n, letter: 5 if key[n][letter] == "granite4.1-3b" else 2)
    assert main(["evaluate", "llm", "--score-review"]) == 0
    out = capsys.readouterr().out
    assert "chosen: Granite 4.1 3B" in out and "model: granite4.1-3b" in out
    merged = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert merged["final"] and merged["models"]["granite4.1-3b"]["owner"] == 5.0
    assert "owner" not in merged["models"]["lfm3-1.7b"]

    # the owner's work is never overwritten by another run
    with pytest.raises(el.LlmEvaluationError, match="already contains scores"):
        el.run_evaluation(cfg, seeds=1, with_asr=False, progress=messages.append)


def test_one_model_again_keeps_the_others_and_rescoring_asks_nothing(run) -> None:
    cfg, server = run
    el.run_evaluation(cfg, keys=["qwen3.5-4b", "granite4.1-3b"], seeds=1, with_asr=False,
                      progress=lambda m: None)
    server.chats.clear()
    result = el.run_evaluation(cfg, keys=["qwen3.5-4b"], seeds=1, with_asr=False,
                               progress=lambda m: None)
    assert set(result["models"]) == {"qwen3.5-4b", "granite4.1-3b"}
    assert {c["model"] for c in server.chats} == {cfg.llm.models["qwen3.5-4b"].name}
    server.chats.clear()
    again = el.rescore(cfg)
    assert server.chats == [] and again["models"].keys() == result["models"].keys()
    for k in again["models"]:
        assert again["models"][k]["scores"] == result["models"][k]["scores"]


def test_nothing_to_evaluate(run) -> None:
    cfg, server = run
    server.installed.clear()
    with pytest.raises(el.LlmEvaluationError, match="none of the models"):
        el.run_evaluation(cfg, with_asr=False, progress=lambda m: None)
    with pytest.raises(el.LlmEvaluationError, match="soundspy evaluate llm"):
        el.merge_review(cfg)
