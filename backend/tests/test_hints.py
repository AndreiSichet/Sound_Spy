"""Names for the speech recogniser (``asr/hints.py``, step 12): the second look."""

from __future__ import annotations

import dataclasses
import types

import numpy as np
import pytest

from soundspy.asr import hints, whisper
from soundspy.config import load_config
from soundspy.core.audio import AudioBuffer

NAMES = ("Cluj", "Cluj-Napoca", "UTCN", "Sound Spy", "Ollama", "Qwen", "Firecrawl")


def both_looks(first: str, second: str, threshold: float = 0.6) -> str:
    words = [w for w in hints.spelled(first.split(), NAMES) if w]
    if hints.suspicious(" ".join(words), NAMES, threshold):
        words = hints.merged(words, second, NAMES, threshold)
    return " ".join(w for w in words if w)


@pytest.mark.parametrize(("first", "second", "expected"), [
    ("What is the weather in clues today?", "What is the weather in Cluj today?",
     "What is the weather in Cluj today?"),
    ("How many people live in clues Napoca?", "How many people live in Cluj-Napoca?",
     "How many people live in Cluj-Napoca?"),
    ("Is Quinn better than Gemma?", "Is Qwen better than Gemma", "Is Qwen better than Gemma?"),
    ("Is a llama running?", "Is Ollama running?", "Is Ollama running?"),
    ('Tell me about "you TCN".', "Tell me about UTCN.", 'Tell me about "UTCN".'),
    ("what is sound spy, exactly?", "", "what is Sound Spy, exactly?"),  # no second look needed
    ("What does fire crawl cost?", "", "What does Firecrawl cost?"),
    # the second look recites the list, or hears a name where there was an ordinary word
    ("When was the first computer built?", "Qwen was the first computer built?",
     "When was the first computer built?"),
    ("Thank you very much for the help.", "Cluj Cluj-Napoca UTCN Sound Spy Ollama Qwen Firecrawl",
     "Thank you very much for the help."),
    ("Which clubs are in Cluj?", "Which clubs are in Cluj?", "Which clubs are in Cluj?"),
    # everything else of the second look is ignored
    ("How far is clues from Bucharest?", "How fast is Cluj from Budapest?",
     "How far is Cluj from Bucharest?")])
def test_only_look_alikes_become_names(first, second, expected) -> None:
    assert both_looks(first, second) == expected


def test_most_questions_need_no_second_look() -> None:
    for text in ("How much memory does this computer have?", "How warm is it in Paris today?",
                 "What is the capital of Australia?", "Is Ollama better than Qwen?", "When?"):
        assert not hints.suspicious(text, NAMES, 0.6), text


def test_the_configured_names() -> None:
    asr = load_config().asr
    assert set(NAMES) <= set(asr.hotwords) and asr.initial_prompt is None
    assert 0.5 <= asr.hint_similarity <= 0.67  # "clues" is 0.67 from "Cluj"


class TwoLooks:
    """A recogniser that knows "Cluj" only when it is told, and recites the names for noise."""

    noise = False

    def __init__(self, *_, **__) -> None:
        self.calls: list[str | None] = []
        self.encoded = 0

    def encode(self, features):
        self.encoded += 1
        return "encoded"

    def transcribe(self, samples, *, hotwords=None, **_):
        self.calls.append(hotwords)
        self.encode(np.ones(3))
        text = ("Thank you." if self.noise else "Weather in clues?") if hotwords is None else \
            (hotwords if self.noise else "Weather in Cluj?")
        return iter([types.SimpleNamespace(start=0.0, end=1.0, text=text, avg_logprob=-0.2,
                                           no_speech_prob=0.5 if self.noise else 0.0)]), None


@pytest.fixture
def transcriber(config, tmp_path, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=TwoLooks))
    asr = dataclasses.replace(config.asr, hotwords=NAMES, hint_similarity=0.6)
    return whisper.WhisperTranscriber(tmp_path, asr, device="cpu")


def test_the_second_look_reuses_the_encoder(transcriber) -> None:
    result = transcriber.transcribe(AudioBuffer(np.zeros((1600, 1), np.float32), 16000))
    assert result.text == result.segments[0].text == "Weather in Cluj?"
    assert transcriber._model.calls == [None, " ".join(NAMES)]
    assert transcriber._model.encoded == 1 and transcriber._model.last is None


def test_noise_gets_no_second_look(transcriber) -> None:
    transcriber._model.noise = True
    result = transcriber.transcribe(AudioBuffer(np.zeros((1600, 1), np.float32), 16000))
    assert result.text == "Thank you." and transcriber._model.calls == [None]  # then rejected
