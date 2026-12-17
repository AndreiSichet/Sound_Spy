"""``soundspy assistant warm-cache`` (step 12): the demonstration's questions are asked once; asked
again, also in the middle of another conversation, they need no new search. With a fake language
model and a small internet on this computer."""

from __future__ import annotations

import pytest

from soundspy.assistant import warm
from soundspy.assistant.agent import Agent
from soundspy.assistant.memory import Conversation
from soundspy.assistant.router import Router
from soundspy.assistant.tools import FunctionTool, ToolRegistry, ToolResult
from soundspy.cli.main import main
from soundspy.config import ConfigError, load_config
from soundspy.llm.ollama import OllamaClient

PRICE = "What is the price of the Testcard 9000?"


@pytest.fixture
def kit(tools_config, make_search, fake_ollama, web):
    """``(config, client, registry)``; the registry's searches go to the fake internet."""
    config = fake_ollama.use(tools_config)
    web.add("/shop", "The Testcard 9000 has a price of 599 dollars.", title="Shop")
    system = FunctionTool("get_system_info", "State of the computer",
                          {"type": "object", "properties": {"category": {"type": "string"}}},
                          lambda category="": ToolResult("GPU: Testcard 9000"))
    return config, OllamaClient(config.llm), ToolRegistry([system, make_search()])


def _answers(body) -> str:
    return "Testcard 9000 price" if "web search engine" in body["messages"][-1]["content"] \
        else "It costs 599 dollars [1]."


def test_warmed_questions_need_no_new_search(kit, web, fake_ollama) -> None:
    config, client, tools = kit
    fake_ollama.default = _answers
    seen = []
    results = warm.warm_cache(config, [PRICE, "What is RAM?"], client, tools=tools, pause_s=0,
                              on_result=seen.append)
    assert seen == results and all(w.ok for w in results)
    assert results[0].query == "Testcard 9000 price" and results[0].service == "Firecrawl"
    assert results[1].query is None  # a question without a search
    assert web.queries == ["Testcard 9000 price"] and web.read == ["/shop"]

    # the demonstration: another conversation, other letters, and the model would now choose
    # other words for the search
    fake_ollama.default = lambda body: (
        "other words" if "web search engine" in body["messages"][-1]["content"]
        else "It costs 599 dollars [1].")
    conversation = Conversation(config.llm.system_prompt)
    agent = Agent(client, config.llm, tools, Router(config.tools.router), results_tokens=2000)
    agent.answer(conversation, "Hello")
    answer = agent.answer(conversation, "what is the price of the testcard 9000")
    assert answer.text == "It costs 599 dollars [1]."
    assert web.queries == ["Testcard 9000 price"] and web.read == ["/shop"]  # nothing new


def test_a_failed_search_is_reported(kit, web, fake_ollama) -> None:
    config, client, tools = kit
    fake_ollama.default = _answers
    web.search_page = web.Page("no", status=500)
    (result,) = warm.warm_cache(config, [PRICE], client, tools=tools, pause_s=0)
    assert not result.ok


def test_real_searches_are_spaced(kit, web, fake_ollama, monkeypatch) -> None:
    config, client, tools = kit
    fake_ollama.default = _answers
    slept, sleep = [], warm.time.sleep
    # (the fake servers sleep too, for moments)
    monkeypatch.setattr(warm.time, "sleep", lambda s: slept.append(s) if s > 5 else sleep(s))
    warm.warm_cache(config, [PRICE, PRICE, "What is RAM?"], client, tools=tools, pause_s=30)
    assert len(slept) == 1 and 20 < slept[0] <= 30  # after the only real search


def test_the_file_with_the_questions(tmp_path, configs_dir) -> None:
    path = tmp_path / "q.txt"
    path.write_text("# a comment\n\n  What is RAM?  \nAnd storage?\n", encoding="utf-8")
    assert warm.read_questions(path) == ["What is RAM?", "And storage?"]
    path.write_text("# nothing\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="no questions"):
        warm.read_questions(path)
    with pytest.raises(ConfigError, match="missing.txt"):
        warm.read_questions(tmp_path / "missing.txt")
    demo = load_config().tools.evaluation.demo
    assert demo == configs_dir / "assistant" / "demo_questions.txt"
    assert len(warm.read_questions(demo)) >= 5


def test_the_questions_are_those_of_the_demonstration(project_root) -> None:
    guide = (project_root / "docs" / "demo.md").read_text(encoding="utf-8").lower()
    for question in warm.read_questions(load_config().tools.evaluation.demo):
        assert question.lower().rstrip("?") in " ".join(guide.split()), question


def test_the_command(kit, fake_ollama, tmp_path, monkeypatch, capsys) -> None:
    from soundspy import config as config_module
    from soundspy.llm import models

    config, _, tools = kit
    fake_ollama.default = _answers
    path = tmp_path / "q.txt"
    path.write_text(PRICE + "\n", encoding="utf-8")
    monkeypatch.setattr(config_module, "load_config", lambda: config)
    monkeypatch.setattr(warm, "build_tools", lambda config: tools)
    monkeypatch.setattr(warm.time, "sleep", lambda s: None)
    freed = []
    monkeypatch.setattr(models, "unload_model", lambda config: freed.append(1))
    assert main(["assistant", "warm-cache", "--file", str(path)]) == 0
    out = capsys.readouterr().out
    assert PRICE in out and "Testcard 9000 price" in out and "1 searches stored" in out
    assert freed == [1]  # it was not loaded before
    assert main(["assistant", "warm-cache", "--file", str(tmp_path / "missing.txt")]) == 1
    assert "missing.txt" in capsys.readouterr().err
