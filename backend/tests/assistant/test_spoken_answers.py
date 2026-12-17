"""Spoken answers in the assistant's session (step 12), with a stand-in voice, recogniser and
language model: an answer is said while it is written, the button interrupts it, the assistant's
own voice never becomes a question, and with speech off nothing is computed."""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import pytest

from soundspy.assistant.session import AssistantError, AssistantSession
from soundspy.assistant.store import read_turns
from soundspy.assistant.utterance import Utterance, UtteranceRecorder
from soundspy.core.audio import AudioBuffer
from soundspy.core.events import AnswerDoneEvent, TranscriptEvent, TtsEvent
from soundspy.io.devices import resolve_output
from soundspy.io.speaker_sink import SpeakerSink
from soundspy.llm.ollama import OllamaClient
from soundspy.tts.speech import Speaker, speech_output

SR, CHUNK = 48_000, 960


def _wait(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.002)
    return bool(condition())


class Talker:
    """An open session with a language model and a voice; the fake sound card runs by itself."""

    def __init__(self, config, stub_asr, stub_voice, server, root, *, enabled: bool) -> None:
        cfg = stub_voice.use(server.use(config))
        cfg = dataclasses.replace(cfg, assistant=dataclasses.replace(
            cfg.assistant, preroll_ms=100, postroll_ms=60))
        self.events: list = []
        self.root = root
        self.session = AssistantSession(cfg, self.events.append, root=root)
        self.session.recorder.configure(SR, 1)
        self.ones = AudioBuffer(np.ones((CHUNK, 1), np.float32), SR)
        self.session.recorder.raw = lambda: self.ones
        sink = SpeakerSink(resolve_output(None), speech_output(cfg.output))
        sink.open(SR, 1)
        self.speaker = Speaker(cfg, sink, self.session.on_speech, enabled=enabled)
        self.session.attach_speaker(self.speaker)
        self.speaker.start()
        self.session.open(stub_asr, OllamaClient(cfg.llm))

    def feed(self, chunks: int) -> None:
        for _ in range(chunks):
            self.session.recorder.observe(self.ones)

    def of(self, kind) -> list:
        return [e for e in self.events if isinstance(e, kind)]

    def ask(self, text: str = "What is RAM?") -> dict:
        """Asks and waits for the written answer; returns the stored turn."""
        before = len(self.of(AnswerDoneEvent))
        self.session.ask(text)
        assert _wait(lambda: len(self.of(AnswerDoneEvent)) > before)
        return self.stored()

    def stored(self) -> dict:
        return read_turns(self.root / self.session.session_id)[-1]

    @property
    def speaking(self) -> bool:
        return self.speaker.status()["state"] == "speaking"


@pytest.fixture
def talker(config, stub_asr, stub_voice, fake_ollama, tmp_path, no_leaked_threads):
    made = []

    def make(enabled: bool = True) -> Talker:
        made.append(Talker(config, stub_asr, stub_voice, fake_ollama, tmp_path, enabled=enabled))
        return made[-1]

    yield make
    for t in made:
        t.session.close()


def test_an_answer_is_said_while_it_is_written(talker, stub_voice, fake_ollama) -> None:
    t = talker()
    fake_ollama.replies = [fake_ollama.Reply(
        "RAM is **fast** memory. " + "It forgets everything when the power is gone. " * 3,
        gap_s=0.04)]
    t.session.ask("What is RAM?")
    assert _wait(lambda: t.speaking)
    assert t.of(AnswerDoneEvent) == []  # the model is still writing
    assert stub_voice.texts[0] == "RAM is fast memory."
    assert _wait(lambda: t.stored().get("spoken") is True)  # after the last sentence
    turn = t.stored()
    assert turn["answer"]["state"] == "done"
    assert turn["answer"]["text"].startswith("RAM is **fast**")  # stored as it was written
    speech = turn["speech"]
    assert speech["state"] == "done" and speech["voice"] == "heart"
    assert speech["pieces"] >= 4 and speech["first_piece_s"] <= speech["first_sentence_s"]
    assert stub_voice.threads == {"soundspy-tts"}


def test_with_speech_off_nothing_is_computed(talker, stub_voice, fake_ollama) -> None:
    t = talker(enabled=False)
    fake_ollama.default = "RAM is fast. It forgets."
    turn = t.ask()
    time.sleep(0.05)
    assert stub_voice.loads == 0 and stub_voice.said == [] and t.of(TtsEvent) == []
    assert turn["spoken"] is False and turn.get("speech") is None
    assert not t.speaker.audible


def test_the_button_interrupts_speech_and_answer(talker, stub_voice, fake_ollama) -> None:
    t = talker()
    stub_voice.seconds = 30.0  # longer than this test
    fake_ollama.replies = [fake_ollama.Reply("One is here. Two is here. " * 100, gap_s=0.02)]
    t.session.ask("Tell me a story")
    assert _wait(lambda: t.speaking)
    started = time.perf_counter()
    t.session.ptt_start()
    assert time.perf_counter() - started < 0.1
    assert t.speaker.status()["state"] == "idle"
    assert _wait(lambda: t.speaker.sink.queued_frames == 0, 1.0)
    assert _wait(lambda: t.of(AnswerDoneEvent))
    said = len(stub_voice.said)
    t.feed(5)
    t.session.ptt_stop()
    time.sleep(0.1)
    assert len(stub_voice.said) == said  # the queued sentences are forgotten
    story = read_turns(t.root / t.session.session_id)[0]
    assert story["answer"]["state"] == "interrupted"
    assert story["spoken"] is True and story["speech"]["state"] == "stopped"


@pytest.mark.parametrize("action", ["ask", "new_conversation", "stop_speech", "close"])
def test_what_else_ends_speaking(talker, stub_voice, fake_ollama, action) -> None:
    t = talker()
    stub_voice.seconds = 30.0
    fake_ollama.default = "A long answer."
    t.session.ask("First")
    assert _wait(lambda: t.speaking)
    if action == "ask":
        fake_ollama.default = ""
        t.session.ask("Second")
    else:
        getattr(t.session, action)()
    assert not t.speaking


def test_an_old_answer_can_be_played(talker, stub_voice, fake_ollama) -> None:
    t = talker(enabled=False)
    fake_ollama.default = "RAM is fast."
    turn = t.ask()
    t.session.new_conversation()
    t.session.speak(turn["id"])  # also one of an earlier conversation
    assert _wait(lambda: t.speaking) and stub_voice.texts == ["RAM is fast."]
    with pytest.raises(AssistantError, match="no stored answer"):
        t.session.speak(turn["id"][:-1] + "9")
    t.session.ptt_start()
    with pytest.raises(AssistantError, match="while you are speaking"):
        t.session.speak(turn["id"])
    t.session.ptt_stop()


def test_a_broken_voice_does_not_harm_the_answer(talker, stub_voice, fake_ollama) -> None:
    t = talker()
    stub_voice.error = RuntimeError("no sound")
    fake_ollama.default = "RAM is fast. It forgets."
    turn = t.ask()
    assert turn["answer"]["state"] == "done" and not turn["spoken"]
    assert _wait(lambda: any("no sound" in e.message for e in t.of(TtsEvent)))


# --- the assistant's own voice ------------------------------------------------------------------


def test_the_assistants_voice_never_becomes_a_question(config) -> None:
    """The microphone hears the loudspeakers while ``deaf`` is true, here with the value 7; the
    user's own voice is 1. Nothing of the 7 may be in the recording."""
    done: list[Utterance] = []
    settings = dataclasses.replace(config.assistant, preroll_ms=100, postroll_ms=60)
    recorder = UtteranceRecorder(settings, done.append, lambda: None)
    recorder.configure(SR, 1)
    deaf = False
    recorder.deaf = lambda: deaf

    def hear(value: float, chunks: int) -> None:
        sound = AudioBuffer(np.full((CHUNK, 1), value, np.float32), SR)
        recorder.raw = lambda: sound
        for _ in range(chunks):
            recorder.observe(sound)

    hear(2.0, 10)  # before the assistant spoke
    deaf = True
    hear(7.0, 20)
    recorder.press()  # the button stops the voice; its sound is still on the way
    hear(7.0, 4)
    deaf = False
    hear(1.0, 20)
    recorder.release()
    hear(1.0, 10)
    (u,) = done
    for heard in (u.enhanced.samples.ravel(), u.raw.samples.ravel()):
        assert set(np.unique(heard)) == {0.0, 1.0}  # neither the voice nor what was before it
        assert np.count_nonzero(heard == 0.0) == 4 * CHUNK  # silence, so that the times are right
    assert u.preroll_s == 0.0

    hear(1.0, 10)  # quiet again: the pre-roll is back
    recorder.press()
    hear(1.0, 3)
    recorder.release()
    hear(1.0, 10)
    assert done[1].preroll_s == pytest.approx(0.1)


def test_the_session_tells_the_recorder_when_the_voice_is_heard(talker, stub_voice, fake_ollama
                                                                ) -> None:
    t = talker()
    stub_voice.seconds = 30.0
    fake_ollama.default = "A long answer."
    t.session.ask("First")
    assert _wait(lambda: t.speaking) and t.session.recorder.deaf()
    t.session.ptt_start()
    assert t.session.recorder.deaf()  # for guard_ms more
    assert _wait(lambda: not t.session.recorder.deaf(), 2.0)
    t.session.ptt_stop()
    t.feed(10)
    assert _wait(lambda: any(e.turn["input"] == "speech" for e in t.of(TranscriptEvent)))
