"""The long runs of the whole app (step 13), short: a real server on a free port with fake devices,
a fake recogniser and a fake Ollama."""

from __future__ import annotations

import dataclasses
import os
import socket
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from soundspy.training import evaluate_app as ea

PROMPTS = ea.Prompts("x.wav", 100.0, [
    {"prompt": 1, "text": "a", "start_s": 10.0, "stop_s": 12.0},
    {"prompt": 2, "text": "b", "start_s": 14.0, "stop_s": 16.0},
    {"prompt": 3, "text": "c", "start_s": 60.0, "stop_s": 62.0}])


def test_the_next_prompt_follows_the_files_position() -> None:
    def choose(position, earliest, used=None):
        m = ea.next_prompt(PROMPTS, position, earliest, used or {})
        return m["prompt"], round(m["in_s"], 1)

    assert choose(0.0, 0.0) == (1, 10.0)
    assert choose(0.0, 0.0, {1: 1}) == (2, 14.0)  # close by and not yet asked
    assert choose(0.0, 0.0, {1: 1, 2: 1}) == (1, 10.0)  # the third is too far away
    assert choose(20.0, 30.0) == (3, 40.0)
    assert choose(70.0, 5.0) == (1, 40.0)  # the file begins again


def test_the_summary_reads_the_ends_of_the_periods() -> None:
    def row(period, mode, t, ram):
        return {"t_s": t, "period": period, "mode": mode, "state": "running", "rtf_p95": 0.3,
                "cpu_percent": 50.0, "ram_mb": ram, "ollama_mb": 900.0, "computer_mb": 9000.0,
                "card_mb": 400.0, "card_peak_mb": 450.0}

    def period(number, mode, underruns):
        return {"number": number, "mode": mode, "start_s": 2.0, "output_underruns": underruns,
                "dropped_chunks": 0}

    speech = {"first_sound_s": 2.4, "first_sentence_s": 1.6, "synthesis_s": 1.0, "audio_s": 2.0,
              "pieces": 3, "late": 1}
    asked = {"rejected": None, "state": "done", "recognition_s": 0.4, "text_s": 0.7,
             "first_word_s": 0.9, "done_s": 1.5, "tokens_per_s": 50.0, "speech": speech}
    s = ea.summarise({
        "periods": [period(0, "semantic", 1), period(1, "assistant", 0), period(2, "semantic", 0)],
        "samples": [row(0, "semantic", 1, 1000), row(0, "semantic", 2, 1100),
                    row(1, "assistant", 3, 2000), row(2, "semantic", 4, 1110)],
        "questions": [asked, {**asked, "rejected": "no_speech", "state": None, "speech": None}],
        "problems": []})
    assert s["semantic"]["ram_mb"] == [1100, 1110] and s["semantic"]["underruns"] == 1
    assert s["questions"]["asked"] == 2 and s["questions"]["refused"] == 1
    assert s["questions"]["first_spoken_word_s"]["median"] == 2.4
    assert s["questions"]["sentence_to_sound_s"]["median"] == pytest.approx(0.8)
    assert (s["questions"]["pieces"], s["questions"]["late_pieces"]) == (3, 1)


@pytest.fixture
def running(app_config, fake_ollama, stub_asr, stub_voice, tmp_path):
    """A client of a real server; the assistant answers "Canberra."."""
    import uvicorn

    from soundspy.api.app import create_app

    fake_ollama.default = "It is Canberra."
    stub_asr.text = "What is the capital of Australia?"
    config = stub_voice.use(fake_ollama.use(
        dataclasses.replace(app_config, project_root=tmp_path)))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    api = uvicorn.Server(uvicorn.Config(create_app(config), host="127.0.0.1", port=port,
                                        log_level="warning"))
    thread = threading.Thread(target=api.run, daemon=True)
    thread.start()
    while not api.started:
        time.sleep(0.01)
    app = ea.App(port, os.getpid())
    yield app, config
    app.close()
    api.should_exit = True
    thread.join(15.0)


def test_switching_and_a_conversation(running, monkeypatch) -> None:
    app, _ = running
    monkeypatch.setattr(ea, "_settled", lambda app: app.memory() | {"threads": 1})
    result = ea.run_switches(app, 4, seed=3, progress=lambda m: None)
    assert result["then"]["answer"] == "It is Canberra." and result["count"] == 4
    assert all(p["type"] == "warning" for p in result["problems"])  # models that tests lack
    turns = ea.run_turns(app, ["What is the capital of Australia?"] * 3, progress=lambda m: None)
    assert (turns["turns"], turns["stored"], turns["not_done"]) == (3, 3, 0)
    assert turns["files"]["pdf"]["bytes"] > 1000 and turns["files"]["md"]["bytes"] > 100


def test_a_short_soak(running, monkeypatch) -> None:
    app, config = running
    rate, seconds = 48_000, 4
    folder = config.paths["raw"].parent / "benchmark_asr" / "s"
    folder.mkdir(parents=True)
    tone = 0.1 * np.sin(np.arange(rate * seconds) * 0.05).astype(np.float32)
    sf.write(folder / "quiet.wav", tone, rate, subtype="FLOAT")
    (folder / "quiet.json").write_text(
        '{"marks": [{"prompt": 22, "text": "What is the capital of Australia?", "start": 48000, '
        '"stop": 72000}, {"prompt": 9, "text": "not wanted", "start": 1, "stop": 2}]}', "utf-8")
    prompts = ea.load_prompts(config.project_root, folder, "quiet", [22])
    assert [m["prompt"] for m in prompts.marks] == [22]
    monkeypatch.setattr(ea, "ANSWER_MARGIN_S", 0.5)
    saved = []
    result = ea.run_soak(app, prompts, minutes=0.16, turn_minutes=0.08, every_s=2.0, sample_s=0.3,
                         save=lambda r: saved.append(len(r["periods"])), progress=lambda m: None)
    assert [p["mode"] for p in result["periods"]] == ["semantic", "assistant"]
    assert saved == [1, 2]
    (question, *_) = result["questions"]
    assert question["answer"] == "It is Canberra." and question["done_s"] >= question["text_s"]
    assert result["summary"]["semantic"]["periods"] == 1


def test_the_server_says_no(running) -> None:
    app, _ = running
    with pytest.raises(ea.AppError) as caught:
        app.start("spatial")
    assert caught.value.status == 400
    with pytest.raises(ea.AppError, match="no answer within"):
        app.wait("answer", lambda: None, 0.2)
