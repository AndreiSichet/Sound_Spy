"""The assistant's speech input (step 09), without models: the utterance recorder (pre-roll,
post-roll, maximum length, enhanced and raw in step), the recognition worker beside the audio
thread, the files of a session, one mode's models in memory, the assistant's chain. Step 10:
answers, interruptions, new conversations (the language model is ``tests/fake_ollama.py``)."""

from __future__ import annotations

import dataclasses
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from soundspy.assistant.session import AssistantError, AssistantSession
from soundspy.assistant.store import (
    SESSION_FILE,
    SessionStore,
    audio_path,
    iter_sessions,
    read_session,
    read_turns,
)
from soundspy.assistant.utterance import Utterance, UtteranceRecorder
from soundspy.assistant.worker import JobWorker
from soundspy.core.audio import AudioBuffer
from soundspy.core.events import (
    AnswerDeltaEvent,
    AnswerDoneEvent,
    AnswerErrorEvent,
    AnswerStartEvent,
    PushToTalkEvent,
    TranscriptEvent,
    WarningEvent,
)
from soundspy.engine.factory import build_chain
from soundspy.engine.preload import ModelResidency

SR = 48_000
CHUNK = 960  # 20 ms


def _wait(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return bool(condition())


class Feeder:
    """Feeds a recorder chunks whose samples are their own index (raw: the negative index)."""

    def __init__(self, config, **changes) -> None:
        self.done: list[Utterance] = []
        self.changes = 0
        settings = dataclasses.replace(config.assistant, preroll_ms=100, postroll_ms=60,
                                       max_utterance_s=1.0)
        self.recorder = UtteranceRecorder(dataclasses.replace(settings, **changes),
                                          self.done.append, self._changed)
        self.recorder.configure(SR, 1)
        self.recorder.raw = lambda: self._raw
        self.position = 0

    def _changed(self) -> None:
        self.changes += 1

    def feed(self, chunks: int, frames: int = CHUNK) -> None:
        for _ in range(chunks):
            x = np.arange(self.position, self.position + frames, dtype=np.float32).reshape(-1, 1)
            self._raw = AudioBuffer(-x, SR)
            self.recorder.observe(AudioBuffer(x, SR))
            self.position += frames


# --- the recorder -------------------------------------------------------------------------------


@pytest.mark.parametrize("frames", [CHUNK, 441, 5000])
def test_preroll_and_postroll_surround_the_press(config, frames) -> None:
    f = Feeder(config)
    f.feed(12, frames)
    pressed_at = f.position
    assert f.recorder.press() and not f.recorder.press()  # held: a second press does nothing
    f.feed(4, frames)
    released_at = f.position
    assert f.recorder.release() and not f.recorder.release()
    f.feed(12, frames)
    (u,) = f.done
    x = u.enhanced.samples.ravel()
    assert x[0] == pressed_at - 0.1 * SR  # exactly the pre-roll, sample for sample
    assert np.array_equal(x, np.arange(x[0], x[0] + x.size))  # no gap, nothing twice
    end = x[-1] + 1
    assert released_at + 0.06 * SR <= end < released_at + 0.06 * SR + frames
    assert np.array_equal(u.raw.samples, -u.enhanced.samples)  # in step
    assert u.end == "released" and u.preroll_s == pytest.approx(0.1)


def test_a_press_at_the_very_start_has_the_preroll_that_exists(config) -> None:
    f = Feeder(config)
    f.feed(1)
    f.recorder.press()
    f.feed(3)
    f.recorder.release()
    f.feed(10)
    assert f.done[0].enhanced.samples[0, 0] == 0 and f.done[0].preroll_s == pytest.approx(0.02)


def test_the_recording_stops_at_the_maximum_length(config) -> None:
    f = Feeder(config)
    f.feed(10)
    f.recorder.press()
    f.feed(80)  # 1.6 s held, 1.0 s allowed
    (u,) = f.done
    assert u.end == "max_length" and u.duration_s == pytest.approx(1.1)  # + the pre-roll
    assert not f.recorder.held and f.changes == 1
    assert not f.recorder.release()  # letting go later does nothing ...
    f.feed(5)
    assert f.recorder.press()  # ... and the button works again
    f.feed(5)
    f.recorder.release()
    f.feed(5)
    assert len(f.done) == 2


def test_pressing_again_during_the_postroll_starts_the_next_utterance(config) -> None:
    f = Feeder(config)
    f.feed(10)
    f.recorder.press()
    f.feed(5)
    f.recorder.release()
    f.feed(1)
    f.recorder.press()
    f.feed(5)
    f.recorder.release()
    f.feed(5)
    assert [u.end for u in f.done] == ["released", "released"]
    first, second = (u.enhanced.samples.ravel() for u in f.done)
    assert second[0] == first[-1] + 1 - 0.1 * SR  # its pre-roll reaches back as usual


def test_press_and_release_within_one_chunk_are_not_lost(config) -> None:
    f = Feeder(config)
    f.feed(10)
    f.recorder.press()
    f.recorder.release()
    f.feed(5)
    assert len(f.done) == 1


# --- the worker ---------------------------------------------------------------------------------


def test_jobs_run_in_order_and_one_failure_does_not_stop_the_worker(no_leaked_threads) -> None:
    done = []

    def handle(job) -> None:
        if job == "bad":
            raise RuntimeError("broken")
        done.append(job)

    worker = JobWorker(handle)
    worker.start()
    for job in ("a", "bad", "b", "c"):
        assert worker.submit(job)
    assert _wait(lambda: worker.pending == 0)
    worker.stop()
    assert done == ["a", "b", "c"] and not worker.submit("d")


def test_recognition_never_holds_up_the_audio_thread(config, stub_asr, tmp_path,
                                                     no_leaked_threads) -> None:
    stub_asr.delay_s = 0.3
    events = []
    s = AssistantSession(config, events.append, root=tmp_path)
    s.recorder.configure(SR, 1)
    s.open(stub_asr)
    chunk = AudioBuffer(np.zeros((CHUNK, 1), np.float32), SR)
    slowest = 0.0

    def feed(n: int) -> None:
        nonlocal slowest
        for _ in range(n):
            started = time.perf_counter()
            s.recorder.observe(chunk)
            slowest = max(slowest, time.perf_counter() - started)

    for _ in range(3):  # three questions faster than they can be recognised: queued
        s.ptt_start()
        feed(5)
        s.ptt_stop()
        feed(20)
    assert s.worker.pending >= 2 and s.state == "transcribing"
    assert slowest < 0.1
    assert _wait(lambda: s.state == "idle")
    s.close()
    assert stub_asr.threads == {"soundspy-asr"}
    turns = [e.turn for e in events if isinstance(e, TranscriptEvent)]
    assert [t["index"] for t in turns] == [1, 2, 3]


# --- the session --------------------------------------------------------------------------------


def _session(config, stub, root, client=None, **changes):
    cfg = dataclasses.replace(config, assistant=dataclasses.replace(
        config.assistant, preroll_ms=100, postroll_ms=60, **changes))
    events: list = []
    s = AssistantSession(cfg, events.append, root=root)
    s.recorder.configure(SR, 1)
    ones = AudioBuffer(np.ones((CHUNK, 1), np.float32), SR)
    s.recorder.raw = lambda: AudioBuffer(-ones.samples, SR)
    s.open(stub, client)

    def say(chunks: int = 10) -> dict:
        before = sum(isinstance(e, TranscriptEvent) for e in events)
        for _ in range(8):
            s.recorder.observe(ones)
        s.ptt_start()
        for _ in range(chunks):
            s.recorder.observe(ones)
        s.ptt_stop()
        for _ in range(8):
            s.recorder.observe(ones)
        assert _wait(lambda: sum(isinstance(e, TranscriptEvent) for e in events) > before)
        assert _wait(lambda: s.state == "idle")
        return [e.turn for e in events if isinstance(e, TranscriptEvent)][-1]

    return s, events, say


def test_a_question_becomes_a_stored_turn(config, stub_asr, tmp_path, no_leaked_threads) -> None:
    s, events, say = _session(config, stub_asr, tmp_path)
    assert list(tmp_path.iterdir()) == []  # nothing on disk before something was said
    turn = say()
    assert turn["text"] == "what time is it" and turn["rejected"] is None
    assert turn["input"] == "speech" and turn["enhanced"] is True
    assert turn["asr"]["latency_s"] >= turn["asr"]["wait_s"] >= 0
    assert float(stub_asr.heard[-1].samples.mean()) == 1.0  # the enhanced version
    s.set_enhancement(False)
    assert say()["enhanced"] is False
    assert float(stub_asr.heard[-1].samples.mean()) == -1.0  # the raw one
    s.ask("  how   much RAM? ")
    assert _wait(lambda: s.store.turns == 3 and s.state == "idle")
    s.close()

    folder = tmp_path / s.session_id
    turns = read_turns(folder)
    assert [t["index"] for t in turns] == [1, 2, 3]
    assert turns[2]["input"] == "text" and turns[2]["text"] == "how much RAM?"
    assert turns[2]["audio"] is None and turns[2]["asr"] is None
    assert read_session(folder)["asr_model"] == config.asr.model
    for kind in ("enhanced", "raw"):
        assert audio_path(tmp_path, turns[0]["id"], kind).name == f"turn_001_{kind}.wav"
    states = [e.state for e in events if isinstance(e, PushToTalkEvent)]
    order = [s for i, s in enumerate(states) if i == 0 or s != states[i - 1]]
    assert order[:3] == ["listening", "transcribing", "idle"]


def test_ollama_may_not_fill_the_memory(config, stub_asr, fake_ollama, tmp_path, monkeypatch
                                        ) -> None:
    """Step 13: Ollama keeps old questions, up to 8 GB. Above the limit the model is loaded again
    after the answer; a failure of that is no failure of the answer."""
    from soundspy.core.events import AnswerDoneEvent, AnswerErrorEvent
    from soundspy.llm import models
    from soundspy.llm.ollama import OllamaClient

    used = [3900.0]
    monkeypatch.setattr(models, "ollama_memory_mb", lambda: used[0])
    cfg = fake_ollama.use(config)
    models.load_model(cfg)
    fake_ollama.log.clear()
    s, events, _ = _session(cfg, stub_asr, tmp_path, OllamaClient(cfg.llm))

    def ask() -> list[str]:
        fake_ollama.log.clear()
        done = sum(isinstance(e, AnswerDoneEvent) for e in events)
        s.ask("What is RAM?")
        assert _wait(lambda: sum(isinstance(e, AnswerDoneEvent) for e in events) > done)
        assert _wait(lambda: s.answers.pending == 0)
        return [entry.split()[0] for entry in fake_ollama.log]

    assert ask() == ["chat"]
    used[0] = 4200.0
    assert ask() == ["chat", "unload", "load", "warm-up"]
    used[0] = 1200.0
    assert ask() == ["chat"]
    s.close()
    assert not any(isinstance(e, AnswerErrorEvent) for e in events)


def test_audio_is_not_kept_when_switched_off(config, stub_asr, tmp_path) -> None:
    s, _, say = _session(config, stub_asr, tmp_path, keep_audio=False)
    assert say()["audio"] is None
    s.close()
    assert sorted(p.name for p in (tmp_path / s.session_id).iterdir()) == [
        "session.json", "turns.jsonl"]


def test_noise_is_rejected_and_a_failure_is_reported(config, stub_asr, tmp_path) -> None:
    s, _, say = _session(config, stub_asr, tmp_path)
    stub_asr.text = ""
    assert say()["rejected"] == "empty"
    stub_asr.text, stub_asr.no_speech_prob = "Thank you.", 0.9
    assert say()["rejected"] == "noise_phrase"
    stub_asr.error = RuntimeError("out of memory")
    assert "out of memory" in say()["error"]
    stub_asr.error, stub_asr.text, stub_asr.no_speech_prob = None, "hello", 0.0
    assert say()["text"] == "hello"  # and it goes on
    s.close()


def test_the_maximum_length_is_told_to_the_user(config, stub_asr, tmp_path) -> None:
    s, events, _ = _session(config, stub_asr, tmp_path, max_utterance_s=0.2)
    chunk = AudioBuffer(np.ones((CHUNK, 1), np.float32), SR)
    s.ptt_start()
    for _ in range(15):
        s.recorder.observe(chunk)
    assert _wait(lambda: any(isinstance(e, TranscriptEvent) for e in events))
    s.close()
    assert any("stopped after" in e.message for e in events if isinstance(e, PushToTalkEvent))


def test_requests_that_do_not_fit(config, stub_asr, tmp_path) -> None:
    s = AssistantSession(config, lambda e: None, root=tmp_path)
    with pytest.raises(AssistantError, match="not ready"):
        s.ptt_start()  # the model is still loading
    s.open(stub_asr)
    with pytest.raises(AssistantError, match="empty"):
        s.ask("   ")
    with pytest.raises(AssistantError, match="longer"):
        s.ask("x" * 3000)
    s.close()
    with pytest.raises(AssistantError, match="not ready"):
        s.ask("too late")


# --- answers (step 10) --------------------------------------------------------------------------


@pytest.fixture
def answering(config, stub_asr, fake_ollama, tmp_path):
    """``(session, events, say, server)`` with a language model."""
    from soundspy.llm.ollama import OllamaClient

    cfg = fake_ollama.use(config)
    s, events, say = _session(cfg, stub_asr, tmp_path, OllamaClient(cfg.llm))
    yield s, events, say, fake_ollama
    s.close()


def _of(events, kind) -> list:
    return [e for e in events if isinstance(e, kind)]


def test_a_spoken_question_is_answered_and_stored(answering, no_leaked_threads) -> None:
    s, events, say, server = answering
    server.default = server.Reply("It is **four** o'clock.", first_s=0.05, gap_s=0.01)
    turn = say()
    assert turn["answer"] is None  # the question is shown at once
    assert _wait(lambda: _of(events, AnswerDoneEvent))
    (start,), (done,) = _of(events, AnswerStartEvent), _of(events, AnswerDoneEvent)
    assert start.turn_id == done.turn_id == turn["id"] and start.session_id == s.session_id
    deltas = _of(events, AnswerDeltaEvent)
    text = ""
    for d in deltas:
        assert d.turn_id == turn["id"] and d.offset == len(text)
        text += d.text
    assert text == done.answer["text"] == "It is **four** o'clock."
    timings = done.answer["timings"]
    assert (timings["question_to_done_s"] > timings["question_to_first_token_s"]
            >= timings["first_token_s"] > 0)
    assert _wait(lambda: s.status()["llm"]["state"] == "ready")
    assert s.status()["llm"]["remembered"] == 1
    s.close()
    (stored,) = read_turns(s.store.folder)
    assert stored["text"] == "what time is it" and stored["answer"] == done.answer
    assert read_session(s.store.folder)["llm_model"] == start.model
    assert server.chats[0]["messages"][-1]["content"] == "what time is it"


def test_noise_is_not_answered(answering, stub_asr) -> None:
    s, events, say, server = answering
    stub_asr.text = ""
    assert say()["rejected"] == "empty"
    time.sleep(0.05)
    assert server.chats == [] and not _of(events, AnswerStartEvent)


def test_a_full_drive_does_not_cost_the_answer(answering, monkeypatch) -> None:
    """Step 13: the conversation goes on, the user is told once that it is not stored."""
    s, events, say, server = answering
    server.default = server.Reply("It is four.")
    monkeypatch.setattr("soundspy.io.disk.free_bytes", lambda path: 0.5e9)
    turn = say()
    assert turn["text"] == "what time is it" and turn["audio"] is None

    def full(turn) -> None:
        raise OSError(28, "No space left on device")

    s.store.append = full
    say()
    assert _wait(lambda: len(_of(events, AnswerDoneEvent)) == 2)
    assert _of(events, AnswerDoneEvent)[-1].answer["text"] == "It is four."
    (warning,) = _of(events, WarningEvent)
    assert warning.code == "not_stored" and "only 0.5 GB are free" in warning.message


@pytest.mark.parametrize("interrupt", ["press", "ask", "stop"])
def test_new_input_and_stop_interrupt_the_answer(answering, interrupt) -> None:
    s, events, _, server = answering
    server.replies = [server.Reply("word " * 200, gap_s=0.02)]
    s.ask("Tell me a story")
    assert _wait(lambda: _of(events, AnswerDeltaEvent))
    assert s.status()["llm"]["state"] == "generating"
    started = time.monotonic()
    {"press": s.ptt_start, "ask": lambda: s.ask("How much RAM?"),
     "stop": s.cancel_answer}[interrupt]()
    assert _wait(lambda: _of(events, AnswerDoneEvent)) and time.monotonic() - started < 1.0
    first = _of(events, AnswerDoneEvent)[0]
    assert first.answer["state"] == "interrupted" and first.answer["text"].startswith("word")
    if interrupt == "ask":
        assert _wait(lambda: len(_of(events, AnswerDoneEvent)) == 2)
        assert _of(events, AnswerDoneEvent)[1].answer["state"] == "done"
        # the model sees what was written before the interruption
        assert [m["role"] for m in server.chats[1]["messages"]] == [
            "system", "user", "assistant", "user"]
    assert read_turns(s.store.folder)[0]["answer"]["interrupted"] is True


def test_only_the_newest_of_several_questions_is_answered(answering, stub_asr) -> None:
    s, events, _, server = answering
    stub_asr.delay_s = 0.15
    chunk = AudioBuffer(np.ones((CHUNK, 1), np.float32), SR)
    for _ in range(2):  # the second one is spoken while the first is being transcribed
        s.ptt_start()
        for _ in range(5):
            s.recorder.observe(chunk)
        s.ptt_stop()
        for _ in range(8):
            s.recorder.observe(chunk)
    assert _wait(lambda: len(_of(events, AnswerDoneEvent)) == 2)
    states = [e.answer["state"] for e in _of(events, AnswerDoneEvent)]
    assert states == ["interrupted", "done"] and len(server.chats) == 1


def test_without_ollama_questions_are_written_down_and_it_recovers(answering) -> None:
    s, events, _, server = answering
    name = next(iter(server.installed))
    shown = server.installed.pop(name)
    s.ask("What is a GPU?")
    assert _wait(lambda: _of(events, AnswerErrorEvent))
    (error,) = _of(events, AnswerErrorEvent)
    assert "soundspy llm pull" in error.message and error.answer["state"] == "error"
    assert _wait(lambda: s.status()["llm"]["state"] == "missing")
    assert read_turns(s.store.folder)[0]["answer"]["error"] == error.message
    server.installed[name] = shown  # installed meanwhile: the next question just works
    s.ask("What is a GPU?")
    assert _wait(lambda: _of(events, AnswerDoneEvent))
    assert _wait(lambda: s.status()["llm"]["state"] == "ready")
    assert s.status()["llm"]["message"] == ""


def test_a_new_conversation_remembers_nothing(answering) -> None:
    s, events, _, server = answering
    s.ask("My laptop is called Falcon.")
    assert _wait(lambda: _of(events, AnswerDoneEvent))
    server.replies = [server.Reply("word " * 200, gap_s=0.02)]
    s.ask("Tell me a story")
    assert _wait(lambda: len(_of(events, AnswerStartEvent)) == 2)
    old = s.session_id
    new = s.new_conversation()
    assert new != old and s.session_id == new and s.store.turns == 0
    assert _wait(lambda: len(_of(events, AnswerDoneEvent)) == 2)  # the story is stopped ...
    assert len(read_turns(s._root / old)) == 2  # ... and stays in its own conversation
    s.ask("What is it called?")
    assert _wait(lambda: len(_of(events, AnswerDoneEvent)) == 3)
    assert [m["role"] for m in server.chats[-1]["messages"]] == ["system", "user"]
    assert s.status()["llm"]["remembered"] == 1 and s.store.turns == 1


def test_closing_stops_the_answer(answering, no_leaked_threads) -> None:
    s, events, _, server = answering
    server.default = server.Reply("word " * 200, gap_s=0.05)
    s.ask("Tell me a story")
    assert _wait(lambda: _of(events, AnswerDeltaEvent))
    started = time.monotonic()
    s.close()
    assert time.monotonic() - started < 2.0
    assert read_turns(s.store.folder)[0]["answer"]["state"] == "interrupted"


# --- the files ----------------------------------------------------------------------------------


def test_a_new_session_file_appears_complete(tmp_path, monkeypatch) -> None:
    """The page may ask for the session while its first turn is being stored: the file gets its
    name only when it is whole."""
    appeared = []
    rename = Path.rename

    def watched(part: Path, name: Path) -> Path:
        assert name.name == SESSION_FILE and not name.exists()
        appeared.append(json.loads(part.read_text(encoding="utf-8"))["id"])
        return rename(part, name)

    monkeypatch.setattr(Path, "rename", watched)
    store = SessionStore(tmp_path)
    store.append({"id": "a", "index": 1})
    assert appeared == [store.session_id] == [read_session(store.folder)["id"]]
    assert sorted(f.name for f in store.folder.iterdir()) == [SESSION_FILE, "turns.jsonl"]


def test_turns_survive_a_cut_line_and_later_lines_win(tmp_path) -> None:
    store = SessionStore(tmp_path)
    (first, one), (second, two) = store.next_turn(), store.next_turn()
    store.append({"id": first, "index": one, "text": "a"})
    store.append({"id": second, "index": two, "text": "b"})
    store.append({"id": first, "index": one, "text": "a", "answer": "later"})  # as step 10 will
    with (store.folder / "turns.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"id": "x", "ind')  # the power went out
    turns = read_turns(store.folder)
    assert [t["text"] for t in turns] == ["a", "b"] and turns[0]["answer"] == "later"
    assert [data["id"] for _, data in iter_sessions(tmp_path)] == [store.session_id]
    assert json.loads((store.folder / "session.json").read_text("utf-8"))["id"]


def test_audio_paths_cannot_leave_the_folder(tmp_path) -> None:
    store = SessionStore(tmp_path)
    turn, index = store.next_turn()
    store.save_audio(index, "raw", AudioBuffer(np.zeros((10, 1), np.float32), SR))
    assert audio_path(tmp_path, turn, "raw") is not None
    assert audio_path(tmp_path, turn, "enhanced") is None  # not stored
    for bad in ("../../secrets-t001", f"{turn}/..", "..", "", f"{turn}\n"):
        assert audio_path(tmp_path, bad, "raw") is None
    assert audio_path(tmp_path, turn, "../raw") is None
    with pytest.raises(FileExistsError):
        store.save_audio(index, "raw", AudioBuffer(np.zeros((10, 1), np.float32), SR))


# --- the chain and the models -------------------------------------------------------------------


@pytest.mark.parametrize("gate", [False, True])
def test_the_chain_is_the_speech_route_without_waveformer_or_detector(
        config, speech_kit, tmp_path, monkeypatch, gate) -> None:
    from soundspy.extraction import neural_tse
    from soundspy.training import evaluate_asr as ea

    def never(*args, **kwargs):
        raise AssertionError("the assistant loaded the Waveformer")

    monkeypatch.setattr(neural_tse, "load_neural_core", never)
    cfg = speech_kit.make(config, tmp_path)
    cfg = dataclasses.replace(cfg, assistant=dataclasses.replace(cfg.assistant, gate=gate))
    done: list[Utterance] = []
    recorder = UtteranceRecorder(cfg.assistant, done.append)
    chain = build_chain("assistant", cfg, cfg.labels, recorder=recorder)
    assert not chain.has("detector") and chain.warnings == []
    extractor = chain.stage("extractor")
    assert extractor.route_for({"speech"}) == "speech_enhancer"
    assert extractor.target.attenuation_db == cfg.assistant.attenuation_db
    assert extractor.speech_gate_config.enabled is gate
    assert chain.configure(SR, 2) == 1
    chain.start()
    rng = np.random.default_rng(0)
    kinds = set()
    noise = (0.05 * rng.standard_normal((SR, 2))).astype(np.float32)
    for i in range(50):
        if i == 20:
            recorder.press()
        if i == 30:
            recorder.release()
        _, events = chain.process(AudioBuffer(noise[i * CHUNK:(i + 1) * CHUNK], SR))
        kinds |= {type(e).__name__ for e in events}
    chain.close()
    assert kinds == {"LevelFrame"}  # no spectrogram, no waveform, no detections
    (u,) = done
    # raw = the microphone's mean, delayed exactly like the enhancement (1919 samples)
    mean = noise @ np.full(2, 0.5, np.float32)
    start = 20 * CHUNK - round(cfg.assistant.preroll_ms * SR / 1000) - extractor.latency_samples
    n = u.raw.num_frames
    assert np.allclose(u.raw.samples.ravel(), mean[start:start + n], atol=1e-6)
    assert not np.allclose(u.enhanced.samples, u.raw.samples, atol=1e-4)
    # what the evaluation calls by this name is what the app recognises
    name = ea.configured_enhancement(cfg)
    assert name.endswith("_gate") is gate
    offline = ea.Systems(cfg, (name,), baseline=False).enhanced(mean)[name]
    assert np.allclose(u.enhanced.samples.ravel(), offline[start:start + n], atol=1e-4)


def test_without_the_enhancer_the_voice_passes_with_a_warning(config) -> None:
    recorder = UtteranceRecorder(config.assistant, lambda u: None)
    chain = build_chain("assistant", config, config.labels, recorder=recorder)
    assert [code for code, _ in chain.warnings] == ["enhancement_unavailable"]
    chain.configure(SR, 2)
    out, _ = chain.process(AudioBuffer(np.ones((CHUNK, 2), np.float32), SR))
    assert float(out.samples.min()) == 1.0
    with pytest.raises(ValueError, match="recorder"):
        build_chain("assistant", config, config.labels)


def test_one_modes_models_in_memory_at_a_time(tiny_neural, stub_asr) -> None:
    from soundspy.extraction import neural_tse

    neural_tse.unload_neural_cores()
    residency = ModelResidency(dataclasses.replace(tiny_neural, extraction=dataclasses.replace(
        tiny_neural.extraction, method="neural_tse")))
    assert residency.status() is None and residency.mode is None
    residency.prepare("semantic")
    assert neural_tse._CORES and stub_asr.loads == 0
    messages: list[str] = []
    residency.prepare("assistant", messages.append)
    assert not neural_tse._CORES  # the Waveformer is gone ...
    assert (stub_asr.loads, stub_asr.warmed) == (1, 1) and residency.mode == "assistant"
    status = residency.status()
    assert status["mode"] == "assistant" and status["state"] == "ready"
    assert [s["name"] for s in status["steps"]] == ["the speech enhancer",
                                                    "the speech recogniser"]
    residency.prepare("assistant")
    assert stub_asr.loads == 1  # already there
    before = stub_asr.unloads
    residency.prepare("semantic")
    assert neural_tse._CORES and stub_asr.unloads == before + 1  # ... and back
    neural_tse.unload_neural_cores()


def test_switching_waits_for_preloading_that_is_under_way(config, monkeypatch) -> None:
    from soundspy.engine import preload

    gate, order = threading.Event(), []
    monkeypatch.setattr(preload, "release_models",
                        lambda mode, config: order.append(f"free {mode}"))

    def plan(self):
        def load() -> None:
            if self.mode == "semantic":
                gate.wait(5)
            order.append(f"load {self.mode}")
        return [preload.Step("a model", load)]

    monkeypatch.setattr(preload.ModelPreloader, "_plan", plan)
    residency = ModelResidency(config)
    residency.switch("semantic")
    second = residency.switch("assistant")
    time.sleep(0.05)
    assert "load assistant" not in order
    gate.set()
    assert second.wait(timeout=5)
    assert order == ["free assistant", "load semantic", "free semantic", "load assistant"]


def test_many_quick_changes_load_only_what_is_wanted_in_the_end(config, monkeypatch) -> None:
    """Step 13: thirty changes had queued thirty complete loads, minutes of work."""
    from soundspy.engine import preload

    gate, loaded = threading.Event(), []
    monkeypatch.setattr(preload, "release_models", lambda mode, config: None)

    def plan(self):
        def load(name: str) -> None:
            gate.wait(5)
            loaded.append(f"{self.mode} {name}")
        return [preload.Step(n, lambda n=n: load(n)) for n in ("first", "second")]

    monkeypatch.setattr(preload.ModelPreloader, "_plan", plan)
    residency = ModelResidency(config)
    chain = [residency.switch(m) for m in ("semantic", "assistant") * 15]
    time.sleep(0.05)
    gate.set()
    assert chain[-1].wait(timeout=5)
    # what was being loaded is finished; everything in between is skipped
    assert loaded == ["semantic first", "assistant first", "assistant second"]
    assert residency.mode == "assistant" and all(p.before is None for p in chain)


def test_the_language_model_goes_first_and_comes_back_last(tiny_neural, stub_asr, fake_ollama,
                                                           monkeypatch) -> None:
    """Switching to Sound Focus: the graphics card is free before the Waveformer is loaded."""
    from soundspy.extraction import neural_tse

    neural_tse.unload_neural_cores()
    cfg = fake_ollama.use(dataclasses.replace(tiny_neural, extraction=dataclasses.replace(
        tiny_neural.extraction, method="neural_tse")))
    name = cfg.llm.models[cfg.llm.model].name
    order = fake_ollama.log
    load = neural_tse.load_neural_core
    monkeypatch.setattr(neural_tse, "load_neural_core", lambda *a, **k: (
        order.append(f"Waveformer (loaded: {fake_ollama.loaded})"), load(*a, **k))[1])
    residency = ModelResidency(cfg)
    messages: list[str] = []
    residency.prepare("assistant", messages.append)
    assert order == [f"load {name}", "warm-up"] and stub_asr.loads == 1
    assert residency.status()["steps"][-1] == {
        "name": "the language model", "seconds": residency.status()["steps"][-1]["seconds"],
        "error": None}
    residency.prepare("semantic")
    assert order[2:] == [f"unload {name}", "Waveformer (loaded: None)"]
    residency.prepare("assistant")
    assert order[4:] == [f"load {name}", "warm-up"] and fake_ollama.loaded == name
    residency.close()  # the app stops: Ollama would keep it
    assert fake_ollama.loaded is None
    neural_tse.unload_neural_cores()


def test_the_assistant_starts_without_ollama(config, stub_asr, fake_ollama) -> None:
    cfg = fake_ollama.use(config)
    fake_ollama.installed.clear()
    residency = ModelResidency(cfg)
    residency.prepare("assistant")
    status = residency.status()
    assert status["state"] == "ready" and "soundspy llm pull" in status["steps"][-1]["error"]
    residency.close()
