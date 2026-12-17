"""Spoken answers, transcripts and stored conversations over the API (step 12), with a stand-in
voice, recogniser and language model: the choices with and without a session, ``tts`` messages,
Play and Stop, the downloads, and deleting only what was confirmed."""

from __future__ import annotations

import dataclasses
import time
from datetime import datetime

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from soundspy.api.app import create_app

START = {"mode": "assistant", "source": {"type": "file", "path": "audio/voice.wav"}}
SPEECH, TRANSCRIPT = "/api/assistant/speech", "/api/assistant/transcript"


@pytest.fixture
def project(app_config, tmp_path):
    (tmp_path / "audio").mkdir()
    tone = 0.2 * np.sin(2 * np.pi * 300 * np.arange(48000) / 48000)
    sf.write(str(tmp_path / "audio" / "voice.wav"), np.stack([tone] * 2, axis=1), 48000)
    return dataclasses.replace(app_config, project_root=tmp_path)


@pytest.fixture
def client(project, stub_asr, fake_ollama, stub_voice):
    with TestClient(create_app(stub_voice.use(fake_ollama.use(project)))) as c:
        yield c


def _send(ws, kind: str, **payload) -> None:
    ws.send_json({"type": kind, "t": 0, "payload": payload})


def _until(ws, kind: str, accept=lambda payload: True, limit: int = 2000) -> dict:
    for _ in range(limit):
        message = ws.receive_json()
        if message["type"] == kind and accept(message["payload"]):
            return message["payload"]
    raise AssertionError(f"no {kind} message")


def _wait(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return bool(condition())


def _ask(client, session_id: str, text: str) -> dict:
    """Asks over REST and returns the stored, answered turn."""
    url = f"/api/assistant/sessions/{session_id}"
    before = client.get(url)
    count = before.json()["turns"] if before.status_code == 200 else 0
    assert client.post("/api/assistant/ask", json={"text": text}).status_code == 200

    def last() -> dict | None:
        found = client.get(url)
        items = found.json()["items"] if found.status_code == 200 else []
        return items[-1] if len(items) > count and items[-1]["answer"] else None

    assert _wait(lambda: last() is not None)
    return last()


# --- speech -------------------------------------------------------------------------------------


def test_the_choices_exist_without_a_session(client, start_running, stub_voice) -> None:
    offered = client.get(SPEECH).json()
    assert offered["available"] and offered["enabled"] is False  # off unless switched on
    assert offered["voice"] == "heart" and 2 <= len(offered["voices"]) <= 3
    low, high = offered["speed_range"]
    assert client.put(SPEECH, json={"voice": "nobody"}).status_code == 409
    assert client.put(SPEECH, json={"speed": high + 1}).status_code == 409
    chosen = client.put(SPEECH, json={"enabled": True, "voice": "emma", "speed": 1.2}).json()
    assert (chosen["enabled"], chosen["voice"], chosen["speed"]) == (True, "emma", 1.2)
    assert stub_voice.loads == 0  # nothing is loaded before the assistant is started
    speech = start_running(client, START)["assistant"]["speech"]
    assert (speech["enabled"], speech["voice"], speech["speed"]) == (True, "emma", 1.2)
    assert stub_voice.loads == 1  # ... and then before the first question
    client.post("/api/session/stop")


def test_an_answer_is_spoken_over_the_websocket(client, start_running, stub_voice, fake_ollama,
                                                no_leaked_threads) -> None:
    session = start_running(client, START)["assistant"]["session_id"]
    fake_ollama.default = "RAM is fast. It forgets."
    with client.websocket_connect("/ws/session") as ws:
        _send(ws, "ask", text="What is RAM?")
        _until(ws, "answer_done")
        assert stub_voice.said == []  # still off
        _send(ws, "set_speech", enabled=True)
        _until(ws, "status", lambda p: p["assistant"]["speech"]["enabled"])
        _send(ws, "ask", text="Again?")
        turn = _until(ws, "transcript")["id"]
        speaking = _until(ws, "tts", lambda p: p["state"] == "speaking")
        assert speaking["turn_id"] == turn and speaking["sentence"] >= 1
        _until(ws, "tts", lambda p: p["state"] == "idle")
        assert stub_voice.texts == ["RAM is fast.", "It forgets."]

        stub_voice.seconds = 30.0  # "Play" on it, and "Stop speaking"; another speed: not kept
        _send(ws, "set_speech", speed=0.9)
        _send(ws, "speak", turn_id=turn)
        _until(ws, "tts", lambda p: p["state"] == "speaking")
        _send(ws, "stop_speech")
        assert _until(ws, "tts", lambda p: p["state"] == "idle")["message"] == ""
        _send(ws, "speak", turn_id="nonsense")
        assert "no stored answer" in _until(ws, "error")["message"]
    items = client.get(f"/api/assistant/sessions/{session}").json()["items"]
    assert [t["spoken"] for t in items] == [False, True]
    assert items[1]["speech"]["first_sound_s"] > 0
    client.post("/api/session/stop")


def test_the_button_stops_the_voice(client, start_running, stub_voice, fake_ollama) -> None:
    client.put(SPEECH, json={"enabled": True})
    start_running(client, START)
    stub_voice.seconds = 30.0
    fake_ollama.default = "A long answer."
    with client.websocket_connect("/ws/session") as ws:
        _send(ws, "ask", text="What is RAM?")
        _until(ws, "tts", lambda p: p["state"] == "speaking")
        _send(ws, "ptt_start")
        _until(ws, "tts", lambda p: p["state"] == "idle")
        _send(ws, "ptt_stop")
        _until(ws, "transcript", lambda p: p["input"] == "speech")
    client.post("/api/session/stop")


def test_the_rest_twins_of_play_and_stop(client, start_running, stub_voice, fake_ollama) -> None:
    for path, body in (("speak", {"turn_id": "x"}), ("speech/stop", {})):
        assert client.post(f"/api/assistant/{path}", json=body).status_code == 409
    session = start_running(client, START)["assistant"]["session_id"]
    turn = _ask(client, session, "What is RAM?")
    stub_voice.seconds = 30.0
    assert client.post("/api/assistant/speak", json={"turn_id": turn["id"]}).status_code == 200

    def state() -> str:
        return client.get("/api/session").json()["assistant"]["speech"]["state"]

    assert _wait(lambda: state() == "speaking")
    assert client.post("/api/assistant/speech/stop").status_code == 200 and state() == "idle"
    client.post("/api/session/stop")


def test_a_session_runs_without_a_voice(project, stub_asr, start_running) -> None:
    with TestClient(create_app(project)) as client:  # tts: None, as when it is not set up
        offered = client.get(SPEECH).json()
        assert not offered["available"] and offered["message"] and offered["voices"] == []
        assert client.put(SPEECH, json={"enabled": True}).status_code == 409
        assert start_running(client, START)["assistant"]["speech"] is None
        client.post("/api/session/stop")


def test_a_voice_that_fails_is_a_warning_not_an_error(client, start_running, stub_voice,
                                                      fake_ollama) -> None:
    stub_voice.load_error = RuntimeError("the file is damaged")
    client.put(SPEECH, json={"enabled": True})
    status = start_running(client, START)
    assert "damaged" in status["assistant"]["speech"]["message"]
    turn = _ask(client, status["assistant"]["session_id"], "What is RAM?")
    assert turn["answer"]["state"] == "done" and turn["spoken"] is False
    client.post("/api/session/stop")


# --- transcripts --------------------------------------------------------------------------------


def test_transcript_mode_and_the_downloads(client, start_running, fake_ollama) -> None:
    status = start_running(client, START)["assistant"]
    session, url = status["session_id"], f"/api/assistant/sessions/{status['session_id']}"
    assert status["transcript"] == {"enabled": False, "first": 1}
    fake_ollama.default = "RAM is **fast** memory."
    _ask(client, session, "What is RAM?")
    listed = client.get("/api/assistant/sessions").json()
    assert [(s["questions"], s["transcript"]) for s in listed] == [(1, False)]
    times = [datetime.fromisoformat(d["created"]) for d in (listed[0], client.get(url).json())]
    assert times[0].tzinfo and times[0] == times[1]  # the list showed two hours less
    with client.websocket_connect("/ws/session") as ws:
        _send(ws, "set_transcript", enabled=True, include_earlier=False)
        now = _until(ws, "status", lambda p: p["assistant"]["transcript"]["enabled"])
        assert now["assistant"]["transcript"]["first"] == 2
    _ask(client, session, "And storage?")

    def markdown() -> str:
        return client.get(f"{url}/transcript.md").text

    assert _wait(lambda: "storage" in markdown() and "**fast**" in markdown())
    assert "What is RAM?" not in markdown()
    assert client.put(TRANSCRIPT, json={"enabled": True, "include_earlier": True}
                      ).status_code == 200
    response = client.get(f"{url}/transcript.md")
    assert response.headers["content-type"] == "text/markdown; charset=utf-8"
    assert f'filename="sound-spy-conversation-{session[:15]}.md"' in response.headers[
        "content-disposition"]
    assert "What is RAM?" in response.text and "(" in response.text
    pdf = client.get(f"{url}/transcript.pdf")
    assert pdf.headers["content-type"] == "application/pdf" and pdf.content[:5] == b"%PDF-"
    assert client.get("/api/assistant/sessions").json()[0]["transcript"] is True
    client.post("/api/session/stop")
    for ending in ("md", "pdf"):
        assert client.get(f"/api/assistant/sessions/20200101-000000-dead/transcript.{ending}"
                          ).status_code == 404


def test_the_choice_holds_for_the_next_session(client, start_running) -> None:
    assert client.put(TRANSCRIPT, json={"enabled": True}).status_code == 200
    status = start_running(client, START)["assistant"]
    assert status["transcript"] == {"enabled": True, "first": 1}
    client.post("/api/session/stop")


def test_a_missing_pdf_package_names_the_command(client, start_running, monkeypatch) -> None:
    from soundspy.assistant import pdf

    session = start_running(client, START)["assistant"]["session_id"]
    _ask(client, session, "What is RAM?")

    def missing(*args):
        raise pdf.PdfUnavailable('pip install -e ".[api]"')

    monkeypatch.setattr(pdf, "make_pdf", missing)
    response = client.get(f"/api/assistant/sessions/{session}/transcript.pdf")
    assert response.status_code == 503 and "pip install" in response.json()["detail"]
    client.post("/api/session/stop")


# --- deleting -----------------------------------------------------------------------------------


def test_deleting_a_conversation(client, start_running, tmp_path) -> None:
    session = start_running(client, START)["assistant"]["session_id"]
    turn = _ask(client, session, "What is RAM?")
    url = f"/api/assistant/sessions/{session}"
    assert client.delete(f"{url}?confirm=true").status_code == 409  # it is still open
    client.post("/api/assistant/new-conversation")
    assert client.delete(url).status_code == 400  # not confirmed
    assert client.get(url).status_code == 200
    other = client.get("/api/session").json()["assistant"]["session_id"]
    _ask(client, other, "And storage?")
    assert client.delete(f"{url}?confirm=true").status_code == 204
    assert client.get(url).status_code == 404 and client.delete(
        f"{url}?confirm=true").status_code == 404
    assert [s["id"] for s in client.get("/api/assistant/sessions").json()] == [other]
    assert [p.name for p in (tmp_path / "assistant").iterdir()] == [other]
    assert client.post("/api/assistant/speak", json={"turn_id": turn["id"]}).status_code == 409
    for wrong in ("..", "%2e%2e", "..%2F..", "20200101-000000-dead"):
        assert client.delete(f"/api/assistant/sessions/{wrong}?confirm=true").status_code in (
            404, 405)
    assert (tmp_path / "audio" / "voice.wav").is_file()
    client.post("/api/session/stop")
