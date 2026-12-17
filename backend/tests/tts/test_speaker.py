"""``Speaker`` (step 12) with a stand-in voice and the fake sound card: speaking begins after the
first sentence, talking stops it at once, the microphone knows what it hears, and no failure
reaches the answer. The sound card is stepped by hand, so every sample is accounted for."""

from __future__ import annotations

import time

import numpy as np
import pytest

from soundspy.io.devices import resolve_output
from soundspy.io.speaker_sink import SpeakerSink
from soundspy.tts.speech import Speaker, speech_output

SR = 48_000


def _wait(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.002)
    return bool(condition())


@pytest.fixture
def make(config, stub_voice, fake_sounddevice, no_leaked_threads):
    """``make(**settings)`` -> (speaker, the sound card's stream, what was reported)."""
    fake_sounddevice.output_autorun = False
    made = []

    def make(enabled: bool = True, **changes):
        settings = {"pause_ms": 100.0, "clause_pause_ms": 50.0, "gain_db": 0.0, **changes}
        cfg = stub_voice.use(config, **settings)
        sink = SpeakerSink(resolve_output(cfg.output.device), speech_output(cfg.output))
        sink.open(SR, 1)
        events: list[tuple] = []
        speaker = Speaker(cfg, sink, lambda *e: events.append(e), enabled=enabled)
        made.append(speaker)
        speaker.start()
        return speaker, fake_sounddevice.output_streams()[-1], events

    yield make
    for speaker in made:
        speaker.close()


def _queued(speaker, pieces: int) -> bool:
    return _wait(lambda: speaker._talk is not None and speaker._talk.given == pieces
                 and not speaker._talk.computing)


def test_speaking_begins_after_the_first_sentence(make, stub_voice) -> None:
    speaker, stream, events = make()
    records = []
    talk = speaker.begin("t1", on_done=records.append)
    talk.add("RAM is fast. ")
    assert stub_voice.said == [] and not speaker.audible
    talk.add("Storage is")  # the answer goes on; its first sentence is already computed
    assert _queued(speaker, 1)
    assert stub_voice.texts == ["RAM is fast."] and speaker.audible
    heard = stream.pull(4800)
    assert np.allclose(heard[1000:4000], 0.5, atol=0.01)
    assert _wait(lambda: ("speaking", "t1", 1, "") in events)
    talk.add(" slow [1].")
    talk.finish()
    assert _queued(speaker, 2)
    assert stub_voice.texts == ["RAM is fast.", "Storage is slow."]
    assert stub_voice.threads == {"soundspy-tts"}  # never on the thread that writes the answer
    while speaker.status()["state"] != "idle":
        stream.pull(4800)
        time.sleep(0.04)  # what is being heard is looked at every 30 ms
    assert [e[:3] for e in events][-3:] == [("speaking", "t1", 1), ("speaking", "t1", 2),
                                            ("idle", "t1", 0)]
    (record,) = records
    assert record["state"] == "done" and record["pieces"] == 2 and record["late"] == 0
    assert record["audio_s"] == pytest.approx(0.6, abs=0.01)  # 2 x (0.2 s + the pause)
    assert 0 <= record["first_piece_s"] <= record["first_sentence_s"] <= record["first_sound_s"]


def test_stopping_is_silence_at_once_and_forgets_the_rest(make, stub_voice) -> None:
    speaker, stream, events = make()
    talk = speaker.say("t1", "One is here. Two is here. Three is here. Four is here.")
    assert _queued(speaker, 4)
    stream.pull(2400)
    assert speaker.stop()
    after = stream.pull(4800)[:, 0]
    fade = round(0.008 * SR)
    assert after[0] == pytest.approx(0.5, abs=0.03)  # no click ...
    assert np.all(np.diff(after[:fade]) <= 1e-6)
    assert np.all(after[fade:] == 0)  # ... and after 8 ms nothing, of any sentence
    assert talk.ended == "stopped" and speaker.status()["state"] == "idle"
    assert events[-1][:2] == ("idle", "t1")
    talk.add(" Five.")  # the model may still be writing: nobody listens
    talk.finish()
    time.sleep(0.05)
    assert len(stub_voice.said) == 4 and stream.pull(4800).max() == 0
    assert not speaker.stop()  # nothing left to stop


def test_stopping_interrupts_the_sentence_being_computed(make, stub_voice) -> None:
    speaker, stream, _ = make()
    stub_voice.hold = True
    speaker.say("t1", "A long sentence. Another one.")
    assert _wait(lambda: len(stub_voice.said) == 1)
    started = time.perf_counter()
    speaker.stop()
    assert time.perf_counter() - started < 0.1  # the caller does not wait for the voice
    assert _wait(lambda: stub_voice.cancelled == 1)
    stub_voice.hold = False
    speaker.say("t2", "Something else.")  # and the next answer is spoken
    assert _queued(speaker, 1)
    assert stub_voice.texts == ["A long sentence.", "Something else."]
    assert stream.pull(960).max() > 0.4


def test_the_newest_answer_wins(make, stub_voice) -> None:
    speaker, stream, events = make()
    first = speaker.say("t1", "The first answer. It is long.")
    assert _queued(speaker, 2)
    speaker.say("t2", "The second answer.")
    assert first.ended == "stopped"
    assert _queued(speaker, 1)
    stream.pull(4800)
    assert _wait(lambda: events[-1] == ("speaking", "t2", 1, ""))
    assert not any(e[0] == "idle" and e[1] == "t1" for e in events)  # no flicker in between
    first.stop()  # an old talk cannot stop the new one
    assert speaker.status()["turn_id"] == "t2"


def test_the_microphone_is_warned_until_the_sound_is_gone(make) -> None:
    speaker, stream, _ = make(guard_ms=200.0)
    assert not speaker.audible
    speaker.say("t1", "Hello there.")
    assert _queued(speaker, 1) and speaker.audible
    speaker.stop()
    stream.pull(4800)
    assert speaker.audible  # it is still in the air and in the sound cards' buffers
    started = time.monotonic()
    assert _wait(lambda: not speaker.audible, 2.0)
    assert 0.15 < time.monotonic() - started < 0.5


def test_playing_again_needs_no_computation(make, stub_voice) -> None:
    speaker, stream, _ = make()
    for _ in range(2):
        speaker.say("t1", "The same answer.")
        assert _queued(speaker, 1)
        stream.pull(960)
        speaker.stop()
    assert len(stub_voice.said) == 1
    speaker.configure(voice="emma", speed=1.2)
    speaker.say("t1", "The same answer.")  # another voice: not the same audio
    assert _queued(speaker, 1)
    assert stub_voice.said[-1] == ("The same answer.", "emma", 1.2) and len(stub_voice.said) == 2


def test_the_voice_is_loaded_when_it_is_needed(make, stub_voice) -> None:
    speaker, _, _ = make(enabled=False)
    time.sleep(0.05)
    assert stub_voice.loads == 0  # speech off: no model, no memory
    speaker.configure(enabled=True)
    assert speaker.loaded.wait(5) and stub_voice.loads == 1
    speaker.say("t1", "Hello there.")
    assert _queued(speaker, 1)
    speaker.configure(enabled=False)  # switching off silences
    assert speaker.status()["state"] == "idle" and stub_voice.loads == 1


def test_play_works_with_speech_switched_off(make, stub_voice) -> None:
    speaker, stream, _ = make(enabled=False)
    speaker.say("t1", "An old answer.")
    assert _queued(speaker, 1) and stub_voice.loads == 1
    assert stream.pull(960).max() > 0.4


def test_a_voice_that_cannot_be_loaded_is_told_once(make, stub_voice) -> None:
    stub_voice.load_error = RuntimeError("the file is damaged")
    speaker, _, events = make()
    assert speaker.loaded.wait(5)
    assert _wait(lambda: events and "the file is damaged" in events[-1][3])
    assert not speaker.available and "damaged" in speaker.status()["message"]


def test_a_sentence_that_cannot_be_computed_ends_only_the_speech(make, stub_voice) -> None:
    speaker, stream, events = make()
    stub_voice.error = RuntimeError("no sound came out")
    talk = speaker.say("t1", "Hello there. And more.")
    assert _wait(lambda: talk.ended == "error")
    assert events[-1][0] == "idle" and "no sound came out" in events[-1][3]
    stub_voice.error = None
    speaker.say("t2", "The next answer works.")
    assert _queued(speaker, 1) and stream.pull(960).max() > 0.4


def test_an_answer_without_a_word_is_silent(make, stub_voice) -> None:
    speaker, _, events = make()
    assert speaker.loaded.wait(5)
    talk = speaker.say("t1", "---\n\n[1]")
    assert _wait(lambda: talk.ended == "done")
    assert stub_voice.said == [] and not speaker.audible
    assert all(e[0] != "speaking" for e in events)


def test_loud_voices_stay_below_the_limiter(make) -> None:
    speaker, stream, _ = make(gain_db=20.0)
    speaker.say("t1", "Hello there.")
    assert _queued(speaker, 1)
    assert 0.8 < stream.pull(4800).max() <= 0.86


def test_without_an_output_there_is_a_reason(config, stub_voice) -> None:
    speaker = Speaker(stub_voice.use(config), None, lambda *e: None, problem="no speaker found")
    speaker.start()
    assert not speaker.available and speaker.status()["message"] == "no speaker found"
    assert not speaker.audible and not speaker.stop()
    speaker.close()
    assert stub_voice.loads == 0
