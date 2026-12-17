"""The assistant over the API (step 09) with a stand-in recogniser: the WebSocket flow
``ptt_start`` -> ``ptt_stop`` -> ``transcript``, the REST twins, stored sessions and their index,
the turn audio, and the two modes sharing one microphone. Step 10: the answers of a stand-in
language model (``tests/fake_ollama.py``). Step 11: what is being done for an answer, its
sources and the user's choice about the web."""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from soundspy.api.app import create_app

START = {"mode": "assistant", "source": {"type": "file", "path": "audio/voice.wav"}}


@pytest.fixture
def project(app_config, tmp_path):
    (tmp_path / "audio").mkdir()
    t = np.arange(48000) / 48000
    tone = np.stack([0.2 * np.sin(2 * np.pi * 300 * t)] * 2, axis=1).astype(np.float32)
    sf.write(str(tmp_path / "audio" / "voice.wav"), tone, 48000)
    return dataclasses.replace(app_config, project_root=tmp_path)


@pytest.fixture
def client(project, stub_asr):
    with TestClient(create_app(project)) as c:
        yield c


@pytest.fixture
def answering(project, stub_asr, fake_ollama):
    with TestClient(create_app(fake_ollama.use(project))) as c:
        yield c, fake_ollama


def _send(ws, kind: str, **payload) -> None:
    ws.send_json({"type": kind, "t": 0, "payload": payload})


def _until(ws, kind: str, accept=lambda payload: True, limit: int = 2000) -> dict:
    for _ in range(limit):
        message = ws.receive_json()
        if message["type"] == kind and accept(message["payload"]):
            return message["payload"]
    raise AssertionError(f"no {kind} message")


def test_push_to_talk_over_the_websocket(client, start_running, stub_asr, no_leaked_threads
                                         ) -> None:
    stub_asr.text = "What GPU does this machine have?"
    status = start_running(client, START)
    assert status["mode"] == "assistant" and status["output_device"] is None  # nothing is played
    assert status["assistant"]["state"] == "idle"
    assert status["assistant"]["asr_model"] == "stub"
    with client.websocket_connect("/ws/session") as ws:
        _send(ws, "ptt_start")
        _until(ws, "ptt", lambda p: p["state"] == "listening")
        _until(ws, "levels")  # the level meter keeps moving
        time.sleep(0.2)
        _send(ws, "ptt_stop")
        _until(ws, "ptt", lambda p: p["state"] == "transcribing")
        turn = _until(ws, "transcript")
        assert turn["text"] == stub_asr.text and turn["rejected"] is None
        assert turn["asr"]["latency_s"] >= 0.2  # includes the post-roll
        _until(ws, "ptt", lambda p: p["state"] == "idle")

        stub_asr.text = ""
        _send(ws, "ptt_start")
        _send(ws, "ptt_stop")
        assert _until(ws, "transcript")["rejected"] == "empty"

        _send(ws, "ask", text="How much RAM?")
        typed = _until(ws, "transcript")
        assert typed["input"] == "text" and typed["index"] == 3 and typed["audio"] is None

        _send(ws, "set_enhancement", enabled=False)
        _until(ws, "status", lambda p: p["assistant"]["enhancement"] is False)
        _send(ws, "ask", text="")
        assert "invalid ask message" in _until(ws, "error")["message"]

    session_id = status["assistant"]["session_id"]
    listed = client.get("/api/assistant/sessions").json()
    assert [(s["id"], s["turns"]) for s in listed] == [(session_id, 3)]
    detail = client.get(f"/api/assistant/sessions/{session_id}").json()
    assert [t["text"] for t in detail["items"]] == ["What GPU does this machine have?", "",
                                                    "How much RAM?"]
    for kind in ("enhanced", "raw"):
        audio = client.get(f"/api/assistant/turns/{turn['id']}/audio", params={"kind": kind})
        assert audio.status_code == 200 and audio.headers["content-type"] == "audio/wav"
    assert client.get(f"/api/assistant/turns/{typed['id']}/audio").status_code == 404
    assert client.get(f"/api/assistant/turns/{turn['id']}/audio?kind=x").status_code == 422
    client.post("/api/session/stop")


def test_the_rest_twins_and_requests_without_a_session(client, start_running, stub_asr) -> None:
    for path, body in (("ptt/start", {}), ("ptt/stop", {}), ("ask", {"text": "hi"})):
        response = client.post(f"/api/assistant/{path}", json=body)
        assert response.status_code == 409 and "start the assistant" in response.json()["detail"]
    with client.websocket_connect("/ws/session") as ws:
        _send(ws, "ptt_start")
        assert "start the assistant" in _until(ws, "error")["message"]
    assert client.put("/api/assistant/enhancement", json={"enabled": False}).status_code == 200
    status = start_running(client, START)
    assert status["assistant"]["enhancement"] is False  # remembered for the next session
    body = client.post("/api/assistant/ptt/start").json()
    assert body["assistant"]["state"] == "listening"
    client.post("/api/assistant/ptt/stop")
    client.post("/api/assistant/ask", json={"text": "typed"})
    deadline = time.monotonic() + 5
    url = f"/api/assistant/sessions/{status['assistant']['session_id']}"
    while time.monotonic() < deadline:
        found = client.get(url)
        if found.status_code == 200 and found.json()["turns"] == 2:
            break
        time.sleep(0.02)
    assert {t["input"] for t in client.get(url).json()["items"]} == {"speech", "text"}
    client.post("/api/session/stop")
    assert client.get("/api/assistant/sessions/20200101-000000-dead").status_code == 404
    assert client.get("/api/assistant/sessions/..%2F..").status_code == 404


def test_the_two_modes_share_one_microphone(client, start_running, stub_asr) -> None:
    start_running(client, START)
    again = client.post("/api/session/start", json={"mode": "semantic"})
    assert again.status_code == 409
    # Sound Focus's settings are kept, but do not touch the assistant's chain
    manager = client.app.state.session_manager
    chain = manager.session._chain
    target = client.put("/api/session/target", json={"labels": ["music"], "attenuation_db": 40})
    assert target.status_code == 200
    client.put("/api/session/bypass", json={"enabled": True})
    assert client.put("/api/session/monitor", json={"enabled": True}).status_code == 200
    time.sleep(0.1)
    assert chain.target.labels == {"speech"} and not manager.session.bypass
    assert not manager.session.monitoring
    assert manager.residency.mode == "assistant"
    client.post("/api/session/stop")
    status = start_running(client, {**START, "mode": "semantic"})
    assert status["mode"] == "semantic" and status["assistant"] is None
    assert status["bypass"] is True and status["monitoring"] is True  # now they apply
    assert manager.residency.mode == "semantic" and stub_asr.unloads >= 1
    client.post("/api/session/stop")


def test_offline_jobs_leave_the_graphics_card_to_the_assistant(client, start_running) -> None:
    runs = client.app.state.run_manager
    assert not runs._assistant_active()
    start_running(client, START)
    assert runs._assistant_active()
    client.post("/api/session/stop")


def test_without_the_model_the_page_learns_why(app_config) -> None:
    with TestClient(create_app(app_config)) as client:
        modes = {m["mode"]: m for m in client.get("/api/config").json()["modes"]}
        assert "soundspy data download whisper" in modes["assistant"]["reason"]
        response = client.post("/api/session/start", json={"mode": "assistant"})
        assert response.status_code == 400
        assert "soundspy data download whisper" in response.json()["detail"]


def test_the_index_follows_the_folders(client, app_config, tmp_path) -> None:
    import shutil

    from soundspy.assistant.store import SessionStore

    store = SessionStore(app_config.paths["assistant"])
    turn, index = store.next_turn()
    store.append({"id": turn, "session_id": store.session_id, "index": index,
                  "created": "2026-12-15T10:00:00+02:00", "input": "text", "text": "hi"})
    assert [s["turns"] for s in client.get("/api/assistant/sessions").json()] == [1]
    shutil.rmtree(store.folder)
    assert client.get("/api/assistant/sessions").json() == []


# --- answers (step 10) --------------------------------------------------------------------------


def test_answers_over_the_websocket(answering, start_running, no_leaked_threads) -> None:
    client, server = answering
    model = client.app.state.session_manager.config.llm
    status = start_running(client, START)
    assert status["assistant"]["llm"] == {"state": "ready", "message": "", "remembered": 0,
                                          "dropped": 0, "web_search": False,
                                          "model": model.models[model.model].title}
    assert server.loaded is not None  # before the first question
    with client.websocket_connect("/ws/session") as ws:
        server.replies = [server.Reply("A **GPU** draws pictures.", gap_s=0.06),
                          server.Reply("word " * 200, gap_s=0.02), "Yes."]
        _send(ws, "ask", text="What is a GPU?")
        turn = _until(ws, "transcript")
        assert turn["answer"] is None
        start = _until(ws, "answer_start")
        assert start["turn_id"] == turn["id"] and start["model"]
        text = ""
        while text != "A **GPU** draws pictures.":
            piece = _until(ws, "answer_delta")
            assert piece["offset"] == len(text) and piece["turn_id"] == turn["id"]
            text += piece["text"]
        done = _until(ws, "answer_done")
        assert done["answer"]["text"] == text and done["answer"]["state"] == "done"
        assert done["answer"]["timings"]["question_to_done_s"] > 0.15

        _send(ws, "ask", text="Tell me a story")
        _until(ws, "answer_delta")
        _send(ws, "cancel")
        assert _until(ws, "answer_done")["answer"]["interrupted"] is True

        _send(ws, "new_conversation")
        fresh = _until(ws, "status", lambda p: p["assistant"]["session_id"] != start["session_id"])
        assert fresh["assistant"]["turns"] == 0 and fresh["assistant"]["llm"]["remembered"] == 0
        _send(ws, "ask", text="Do you remember?")
        again = _until(ws, "answer_done")
        assert again["session_id"] == fresh["assistant"]["session_id"]
        assert len(server.chats[-1]["messages"]) == 2

    detail = client.get(f"/api/assistant/sessions/{start['session_id']}").json()
    assert [t["answer"]["state"] for t in detail["items"]] == ["done", "interrupted"]
    assert len(client.get("/api/assistant/sessions").json()) == 2
    # Sound Focus gets the graphics card back
    client.post("/api/session/stop")
    start_running(client, {**START, "mode": "semantic"})
    assert server.loaded is None
    client.post("/api/session/stop")


def test_pressing_the_button_interrupts_the_answer(answering, start_running) -> None:
    client, server = answering
    start_running(client, START)
    server.replies = [server.Reply("word " * 200, gap_s=0.02)]
    with client.websocket_connect("/ws/session") as ws:
        _send(ws, "ask", text="Tell me a story")
        _until(ws, "answer_delta")
        _send(ws, "ptt_start")
        assert _until(ws, "answer_done")["answer"]["interrupted"] is True
        time.sleep(0.2)
        _send(ws, "ptt_stop")
        assert _until(ws, "answer_done")["answer"]["state"] == "done"  # the spoken one
    client.post("/api/session/stop")


def test_the_session_runs_without_ollama(answering, start_running) -> None:
    client, server = answering
    server.installed.clear()
    status = start_running(client, START)
    llm = status["assistant"]["llm"]
    assert llm["state"] == "missing" and "soundspy llm pull" in llm["message"]
    with client.websocket_connect("/ws/session") as ws:
        _send(ws, "ask", text="What is a GPU?")
        assert _until(ws, "transcript")["text"] == "What is a GPU?"  # written down all the same
        error = _until(ws, "answer_error")
        assert "soundspy llm pull" in error["message"]
        assert error["answer"]["state"] == "error"
    client.post("/api/session/stop")


def test_the_rest_twins_of_cancel_and_new_conversation(answering, start_running) -> None:
    client, server = answering
    for path in ("cancel", "new-conversation"):
        assert client.post(f"/api/assistant/{path}").status_code == 409  # no session
    before = start_running(client, START)["assistant"]["session_id"]
    assert client.post("/api/assistant/cancel").status_code == 200  # nothing to stop: no error
    after = client.post("/api/assistant/new-conversation").json()["assistant"]["session_id"]
    assert after != before
    client.post("/api/session/stop")


def test_stopping_the_app_frees_the_language_model(project, stub_asr, fake_ollama, start_running
                                                   ) -> None:
    with TestClient(create_app(fake_ollama.use(project))) as client:
        start_running(client, START)
        assert fake_ollama.loaded is not None
        client.post("/api/session/stop")
        assert fake_ollama.loaded is not None  # the next session starts at once
    assert fake_ollama.loaded is None


# --- tools (step 11) ----------------------------------------------------------------------------


@pytest.fixture
def with_tools(project, stub_asr, fake_ollama, monkeypatch):
    """The app with the real rules and two stand-in tools."""
    from soundspy.assistant.tools import FunctionTool, Source, Step, Tool, ToolRegistry, ToolResult
    from soundspy.config import load_config

    class Search(Tool):
        name, description, read_only = "web_search", "Search.", True
        parameters = {"type": "object", "properties": {"query": {"type": "string"}}}

        def run(self, args, context):
            context.on_step(Step("search", "search", f"Searching the web: {args['query']}…"))
            context.on_step(Step("search", "search", "Searched", "done", 0.1))
            source = Source(1, "Shop", "https://shop.example/a", "shop.example", text="599 dollars")
            return ToolResult("599 dollars", f"Searched: {args['query']}", (source,),
                              details={"query": args["query"], "search_s": 0.1, "read_s": 0.2},
                              untrusted=True)

    info = FunctionTool("get_system_info", "Read.", {"type": "object", "properties": {
        "category": {"type": "string"}}}, lambda category: ToolResult(
            "GPU: Testcard", details={"category": category},
            sources=(Source(1, "This computer", "", ""),)))
    monkeypatch.setattr("soundspy.assistant.session.build_tools",
                        lambda config, describe: ToolRegistry([info, Search()]))
    config = dataclasses.replace(fake_ollama.use(project), tools=load_config().tools)
    with TestClient(create_app(config)) as c:
        yield c, fake_ollama


def test_steps_and_sources_over_the_websocket(with_tools, start_running) -> None:
    client, server = with_tools
    status = start_running(client, START)
    assert status["assistant"]["llm"]["web_search"] is True
    with client.websocket_connect("/ws/session") as ws:
        server.replies = ["Testcard price", "It costs 599 dollars [1]."]
        _send(ws, "ask", text="What is the price of the Testcard?")
        steps = []
        while not steps or not steps[-1]["sources"]:
            steps.append(_until(ws, "answer_step"))
        assert [(s["step"]["kind"], s["step"]["state"]) for s in steps] == [
            ("search", "running"), ("search", "running"), ("search", "done"), ("sources", "done")]
        assert steps[1]["step"]["text"] == "Searching the web: Testcard price…"
        source = {"number": 1, "title": "Shop", "url": "https://shop.example/a",
                  "domain": "shop.example", "date": None}
        assert steps[-1]["sources"] == [{**source, "cited": False}]
        answer = _until(ws, "answer_done")["answer"]
        assert answer["text"] == "It costs 599 dollars [1]."
        assert answer["sources"] == [{**source, "cited": True}]
        assert answer["route"] == {"by": "rule", "rule": "price", "web": "auto",
                                   "planned": ["search"], "used": ["search"]}
        assert answer["search_query"] == "Testcard price" and answer["citations"] == "model"
        assert answer["timings"]["stages"]["search_s"] == 0.1
        assert answer["tool_calls"][0]["display"] == "Searched: Testcard price"
    client.post("/api/session/stop")


def test_the_choice_about_the_web_goes_with_every_question(with_tools, start_running, stub_asr
                                                           ) -> None:
    client, server = with_tools
    start_running(client, START)
    stub_asr.text = "What is a GPU?"
    with client.websocket_connect("/ws/session") as ws:
        _send(ws, "ask", text="What is a GPU?", web="on")
        assert _until(ws, "answer_done")["answer"]["route"]["web"] == "on"
        _send(ws, "ask", text="What is the latest GPU?", web="off")
        off = _until(ws, "answer_done")["answer"]["route"]
        assert (off["by"], off["web"], off["used"]) == ("user", "off", [])
        _send(ws, "ask", text="What is the latest GPU?")
        assert _until(ws, "answer_done")["answer"]["route"]["web"] == "auto"
        # spoken: the choice at the moment of letting go counts
        _send(ws, "ptt_start", web="off")
        time.sleep(0.4)
        _send(ws, "ptt_stop", web="on")
        assert _until(ws, "answer_done")["answer"]["route"]["web"] == "on"
        _send(ws, "ptt_start")
        time.sleep(0.4)
        _send(ws, "ptt_stop")
        assert _until(ws, "answer_done")["answer"]["route"]["web"] == "auto"
        _send(ws, "ask", text="a", web="sometimes")
        assert "invalid ask message" in _until(ws, "error")["message"]
    assert client.post("/api/assistant/ask", json={"text": "a", "web": "x"}).status_code == 422
    assert client.post("/api/assistant/ptt/start", json={"web": "on"}).status_code == 200
    assert client.post("/api/assistant/ptt/stop").status_code == 200
    client.post("/api/session/stop")
