"""The assistant's agent (step 10): tools, memory, question -> tools -> answer, stopping."""

from __future__ import annotations

import threading
import time

import pytest

from soundspy.assistant.agent import Agent, CancelToken
from soundspy.assistant.memory import LOW_WATER, Conversation, estimate_tokens
from soundspy.assistant.tools import FunctionTool, ToolRegistry, argument_error
from soundspy.llm.base import FAILED, NOT_RUNNING, ToolCall
from soundspy.llm.ollama import OllamaClient

PARAMETERS = {"type": "object", "required": ["item"], "properties": {
    "item": {"type": "string", "enum": ["gpu", "disk"]}, "n": {"type": "integer"}}}


def _tool(run=lambda **kw: {"name": "Testcard"}) -> FunctionTool:
    return FunctionTool("get_system_info", "Read a fact about this computer.", PARAMETERS, run)


@pytest.fixture
def server(fake_ollama):
    return fake_ollama


@pytest.fixture
def llm(config, server):
    return server.use(config).llm


# --- tools --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("arguments", "problem"), [
    ({"item": "gpu"}, None), ({"item": "gpu", "n": 2}, None),
    ({}, "missing"), ({"item": "moon"}, "one of: gpu, disk"), ({"item": 3}, "type string"),
    ({"item": "gpu", "n": True}, "type integer"), ({"item": "gpu", "x": 1}, "no argument 'x'")])
def test_arguments_are_checked(arguments, problem) -> None:
    found = argument_error(_tool(), arguments)
    assert found is None if problem is None else problem in found


def test_a_problem_becomes_a_text_for_the_model() -> None:
    def broken(**kw):
        raise OSError("no such sensor")

    registry = ToolRegistry([_tool()])
    good = registry.execute(ToolCall("get_system_info", {"item": "gpu"}))
    assert good.ok and good.content == '{"name": "Testcard"}'
    assert good.record()["name"] == "get_system_info"
    unknown = registry.execute(ToolCall("format_disk", {}))
    assert not unknown.ok and "no tool 'format_disk'" in unknown.content
    failed = ToolRegistry([_tool(broken)]).execute(ToolCall("get_system_info", {"item": "gpu"}))
    assert not failed.ok and "no such sensor" in failed.content
    assert len(ToolRegistry()) == 0 and ToolRegistry().described() == []


# --- memory -------------------------------------------------------------------------------------


def test_the_prompt_holds_the_conversation_in_order() -> None:
    c = Conversation("Be brief.")
    c.add("What is a GPU?", "A chip.")
    c.add("Stopped at once", "")  # nothing was answered: nothing to remember
    prompt = c.prompt("And a CPU?", num_ctx=4096, reserve=600)
    assert [(m.role, m.content) for m in prompt.messages] == [
        ("system", "Be brief."), ("user", "What is a GPU?"), ("assistant", "A chip."),
        ("user", "And a CPU?")]
    assert (prompt.remembered, prompt.dropped) == (1, 0)


def test_the_oldest_turns_are_dropped_and_the_beginning_stays_stable() -> None:
    c = Conversation("Be brief.")
    turn = estimate_tokens("q" * 100) + estimate_tokens("a" * 400)
    beginnings, lengths = [], []
    for i in range(60):
        prompt = c.prompt("q" * 100, num_ctx=2048, reserve=500)
        used = sum(estimate_tokens(m.content) for m in prompt.messages)
        assert used + 500 <= 2048 and prompt.messages[0].role == "system"
        assert prompt.remembered + prompt.dropped == i
        beginnings.append(prompt.dropped)
        lengths.append(prompt.remembered)
        c.add("q" * 100, "a" * 400)
    room = 2048 - 500 - estimate_tokens("Be brief.") - estimate_tokens("q" * 100)
    assert max(lengths) == room // turn
    drops = [b for a, b in zip(beginnings, beginnings[1:], strict=False) if b != a]
    assert 0 < len(drops) < 60 - max(lengths)  # several at a time, not one per question
    assert min(lengths[max(lengths) + 1:]) >= int(LOW_WATER * room / turn)


def test_a_question_that_leaves_no_room_is_still_asked() -> None:
    c = Conversation("Be brief.")
    c.add("a", "b")
    prompt = c.prompt("x" * 20_000, num_ctx=2048, reserve=500)
    assert [m.role for m in prompt.messages] == ["system", "user"] and prompt.dropped == 1


# --- the loop -----------------------------------------------------------------------------------


def test_an_answer_and_a_follow_up(llm, server) -> None:
    agent, conversation = Agent(OllamaClient(llm), llm), Conversation(llm.system_prompt)
    server.replies = ["  A GPU is a chip. ", "It has fewer cores."]
    pieces: list[str] = []
    answer = agent.answer(conversation, "What is a GPU?", pieces.append)
    assert answer.text == "A GPU is a chip." and answer.state == "done"
    assert "".join(pieces).strip() == answer.text and pieces[0] == "A"  # no leading blank
    assert 0 < answer.first_token_s <= answer.total_s
    agent.answer(conversation, "And a CPU?")
    sent = server.chats[1]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
    assert sent[2]["content"] == "A GPU is a chip." and "tools" not in server.chats[1]
    record = answer.record()
    assert record["model"] == llm.models[llm.model].title and record["interrupted"] is False
    assert record["timings"]["tokens_per_s"] == pytest.approx(50)
    assert record["tokens"] == {"prompt": 123, "answer": 5}
    assert record["tool_calls"] == [] and record["cut_off"] is False


def test_the_model_uses_a_tool(llm, server) -> None:
    agent = Agent(OllamaClient(llm), llm, ToolRegistry([_tool()]))
    server.replies = [server.Reply("Let me look.", calls=[("get_system_info", {"item": "gpu"})]),
                      "You have a Testcard."]
    conversation = Conversation(llm.system_prompt)
    answer = agent.answer(conversation, "Which GPU?")
    assert answer.text == "Let me look.\n\nYou have a Testcard."
    assert [(t.call.name, t.ok) for t in answer.tools] == [("get_system_info", True)]
    roles = [m["role"] for m in server.chats[1]["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert "Testcard" in server.chats[1]["messages"][-1]["content"]
    assert answer.record()["tool_calls"][0]["arguments"] == {"item": "gpu"}
    assert conversation.turns == [("Which GPU?", answer.text)]  # only text is remembered


def test_a_failing_tool_is_told_to_the_model(llm, server) -> None:
    agent = Agent(OllamaClient(llm), llm, ToolRegistry([_tool()]))
    server.replies = [server.Reply(calls=[("get_system_info", {"item": "moon"})]), "Sorry."]
    answer = agent.answer(Conversation(""), "Which moon?")
    assert answer.text == "Sorry." and not answer.tools[0].ok
    assert server.chats[1]["messages"][-1]["content"].startswith("Error:")


def test_the_rounds_are_limited(llm, server) -> None:
    agent = Agent(OllamaClient(llm), llm, ToolRegistry([_tool()]))

    def greedy(body):  # wants a tool as long as one is offered
        return (server.Reply(calls=[("get_system_info", {"item": "gpu"})]) if "tools" in body
                else "Enough.")

    server.default = greedy
    answer = agent.answer(Conversation(""), "Which GPU?")
    assert answer.text == "Enough." and len(answer.tools) == llm.max_tool_rounds
    assert len(server.chats) == llm.max_tool_rounds + 1


def test_errors_end_the_answer_and_are_not_remembered(llm, server) -> None:
    conversation = Conversation("")
    server.replies = [server.Reply(error="out of memory", status=500), "   "]
    agent = Agent(OllamaClient(llm), llm)
    answer = agent.answer(conversation, "a")
    assert (answer.state, answer.error_code) == ("error", FAILED) and "memory" in answer.error
    answer = agent.answer(conversation, "b")  # an empty answer is none
    assert answer.state == "error" and "empty answer" in answer.error
    server.stop()
    assert agent.answer(conversation, "c").error_code == NOT_RUNNING
    assert conversation.turns == []


def test_a_stopped_answer_keeps_what_was_written(llm, server) -> None:
    server.default = server.Reply("word " * 100, gap_s=0.02)
    agent, conversation, cancel = Agent(OllamaClient(llm), llm), Conversation(""), CancelToken()
    threading.Timer(0.3, cancel.cancel).start()
    started = time.perf_counter()
    answer = agent.answer(conversation, "Tell me a story", cancel=cancel)
    assert time.perf_counter() - started < 1.0
    assert answer.state == "interrupted" and answer.interrupted and answer.error is None
    assert answer.text.startswith("word word") and len(answer.text) < 400
    assert conversation.turns == [("Tell me a story", answer.text)]
    # stopped before it began: nothing is asked, nothing remembered
    asked = len(server.chats)
    answer = agent.answer(conversation, "Again", cancel=cancel)
    assert answer.state == "interrupted" and answer.text == ""
    assert len(server.chats) == asked and len(conversation.turns) == 1
