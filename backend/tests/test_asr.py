"""Speech recognition (step 09) without a model: the normaliser and the word error rate on known
pairs, the rejection rules, the pinned model files, the transcriber around a stand-in for
faster-whisper."""

from __future__ import annotations

import dataclasses
import sys
import types

import numpy as np
import pytest

from soundspy.asr import whisper
from soundspy.asr.base import AsrUnavailable, Transcript
from soundspy.asr.models import ensure_model, missing_files, model_folder
from soundspy.asr.reject import reject_reason, repeated_share
from soundspy.asr.wer import WordErrors, normalize, total, word_errors
from soundspy.config import ConfigError, load_asr_config, load_assistant_config, whisper_model_dir
from soundspy.core.audio import AudioBuffer


@pytest.mark.parametrize(("a", "b"), [
    ("What's 20 GB?", "what is twenty gb"),
    ("The colour of the GPU.", "the color of the gpu"),
    ("I won't, um, go", "I will not go"),
    ("MISTER QUILTER", "Mr. Quilter"),
    ("[noise] hello (laughs)", "hello"),
    ("", ""),
])
def test_normaliser_makes_equal_what_is_equal(a, b) -> None:
    assert normalize(a) == normalize(b)


@pytest.mark.parametrize(("ref", "hyp", "expected"), [
    ("what time is it", "what time is it", (0, 0, 0)),
    ("what time is it", "what dime is it", (1, 0, 0)),
    ("what time is it", "what is it", (0, 1, 0)),
    ("what time is it", "so what time is it now", (0, 0, 2)),
    ("what time is it", "", (0, 4, 0)),
    ("a b c d", "b c d e", (0, 1, 1)),
    ("", "thank you", (0, 0, 2)),
])
def test_word_errors_on_known_pairs(ref, hyp, expected) -> None:
    e = word_errors(ref, hyp, normalized=True)
    assert (e.substitutions, e.deletions, e.insertions) == expected
    assert e.words == len(ref.split())


@pytest.mark.parametrize(("ref", "hyp"), [
    ("Convert twenty-five megabytes to bits.", "convert 25 MB to bits"),  # numbers, units
    ("Convert five gigabytes to megabytes.", "Convert 5GB to MB."),
    ("It runs at three gigahertz.", "It runs at 3 GHz"),
    ("About 40 milliseconds later", "About 40ms later"),
    ("What is a back-end server?", "what is a backend server"),  # compounds, both directions
    ("Is the backend running?", "Is the back end running?"),
    ("some one is on line", "Someone is online."),
    ("a state-of-the-art laptop", "a state of the art laptop"),
])
def test_the_same_words_in_another_spelling_are_no_errors(ref, hyp) -> None:
    assert word_errors(ref, hyp).errors == 0
    assert word_errors(hyp, ref).errors == 0


@pytest.mark.parametrize(("ref", "hyp", "errors"), [
    ("take it a part", "take it apart", 2),  # single letters never join
    ("in 20 26", "in 2026", 2),  # nor digits
    ("what is git status", "what is get status", 1),
    ("5 gigabytes", "5 megabytes", 1),
    ("the back end", "the backed", 2),
])
def test_other_words_stay_errors(ref, hyp, errors) -> None:
    assert word_errors(ref, hyp).errors == errors


def test_the_old_counting_is_still_available() -> None:
    assert word_errors("five gigabytes", "5GB", strict=True).errors == 1
    assert word_errors("the backend", "the back end", strict=True).errors == 2


def test_wer_is_summed_over_words_not_averaged_over_utterances() -> None:
    errors = total([word_errors("a b c d e f g h i", "a b c d e f g h i", normalized=True),
                    word_errors("x", "y", normalized=True)])
    assert errors.wer == pytest.approx(0.1)
    assert WordErrors().wer is None
    assert word_errors("stop", "stop right there now", normalized=True).wer == 3.0  # above 100 %


def _result(text: str, no_speech: float = 0.01, logprob: float | None = -0.2) -> Transcript:
    return Transcript(text, avg_logprob=logprob, no_speech_prob=no_speech)


def test_rejection_rules(config) -> None:
    cfg = config.asr.reject
    assert reject_reason(_result("What time is it?"), cfg) is None
    assert reject_reason(_result(""), cfg) == "empty"
    assert reject_reason(_result(" ... !"), cfg) == "empty"
    sure, unsure = cfg.no_speech_prob + 0.1, cfg.avg_logprob - 0.1
    assert reject_reason(_result("mumble", sure, unsure), cfg) == "no_speech"
    assert reject_reason(_result("mumble", sure, -0.1), cfg) is None  # sure of its words
    assert reject_reason(_result("mumble", 0.1, unsure), cfg) is None  # there was speech
    doubt = cfg.doubt + 0.05
    assert reject_reason(_result("Thank you.", doubt), cfg) == "noise_phrase"
    assert reject_reason(_result("Thank you."), cfg) is None  # really said
    assert reject_reason(_result("Thank you for the help", doubt), cfg) is None


@pytest.mark.parametrize("text, share", [
    ("Okay. Okay. Okay. Okay.", 1.0),
    ("So, let's see what's going on. Let's see what's going on. Let's see what's going on.", 0.97),
    ("T-T-T-T-T-T", 1.0), ("Hahahahaha", 1.0),
    ("Yes, yes, what is the weather like?", 0.0),  # twice is how people talk
    ("What is the weather like today?", 0.0), ("", 0.0)])
def test_a_text_that_only_repeats_itself(config, text, share) -> None:
    cfg = config.asr.reject
    assert repeated_share(text) == pytest.approx(share, abs=0.02)
    doubt = 0.9  # and sure of its words, as Whisper is in such a loop
    expected = "repeated" if share > 0.5 else "empty" if not text else None
    assert reject_reason(_result(text, doubt, -0.1), cfg) == expected
    assert reject_reason(_result(text, 0.01, -0.1), cfg) in (None, "empty")  # really said


def test_models_are_pinned_and_a_missing_one_says_what_to_run(config, tmp_path) -> None:
    for model in config.asr.models.values():
        assert len(model.revision) == 40 and all(len(s) == 64 for s in model.files.values())
        assert "model.bin" in model.files and "config.json" in model.files
    with pytest.raises(AsrUnavailable, match="soundspy data download whisper"):
        model_folder(config)
    assert whisper.asr_available(config) is not None
    asr = dataclasses.replace(config.asr, model_dir=tmp_path)
    here = dataclasses.replace(config, asr=asr)
    for name in asr.models[asr.model].files:
        (tmp_path / name).write_bytes(b"x")
    assert missing_files(here) == [] and model_folder(here) == tmp_path
    other = next(n for n in asr.models if n != asr.model)
    assert whisper_model_dir(here, other).name == other  # model_dir is the configured model's


def test_download_checks_every_file(config, tmp_path, monkeypatch) -> None:
    from soundspy.data import download

    seen = []
    monkeypatch.setattr(download, "download_file",
                        lambda session, remote, folder, progress: seen.append(remote))
    cfg = dataclasses.replace(config, asr=dataclasses.replace(config.asr, model_dir=None),
                              paths={**config.paths, "model_cache": tmp_path})
    folder = ensure_model(cfg, "base.en", progress=False)
    assert folder == tmp_path / "whisper" / "base.en"
    model = cfg.asr.models["base.en"]
    assert {r.name: r.sha256 for r in seen} == model.files
    assert all(model.revision in r.url and r.url.startswith("https://") for r in seen)
    with pytest.raises(AsrUnavailable, match="unknown"):
        ensure_model(cfg, "gigantic.en")


class FakeWhisperModel:
    """Stands in for ``faster_whisper.WhisperModel``."""

    fail_on: tuple[str, ...] = ()
    calls: list[dict] = []

    def __init__(self, folder, device, compute_type, cpu_threads, num_workers) -> None:
        self.device, self.compute_type = device, compute_type
        if device in self.fail_on:
            raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")

    def transcribe(self, samples, **options):
        assert samples.dtype == np.float32 and samples.ndim == 1
        type(self).calls.append({"n": samples.size, **options})
        seg = lambda a, b, t, lp, ns: types.SimpleNamespace(  # noqa: E731
            start=a, end=b, text=t, avg_logprob=lp, no_speech_prob=ns)
        return iter([seg(0.0, 3.0, " What GPU", -0.1, 0.0), seg(3.0, 4.0, " is this?", -0.5, 0.4)]
                    ), None


@pytest.fixture
def fake_faster_whisper(monkeypatch):
    FakeWhisperModel.fail_on, FakeWhisperModel.calls = (), []
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        types.SimpleNamespace(WhisperModel=FakeWhisperModel))
    monkeypatch.setattr(whisper, "preload_cublas", lambda: None)
    return FakeWhisperModel


def test_transcriber_resamples_and_joins_the_segments(config, tmp_path, fake_faster_whisper
                                                      ) -> None:
    asr = dataclasses.replace(config.asr, hotwords=("GPU", "CUDA"), beam_size=3)
    t = whisper.WhisperTranscriber(tmp_path, asr, device="cpu")
    result = t.transcribe(AudioBuffer(np.zeros((4 * 48000, 1), np.float32), 48000))
    assert result.text == "What GPU is this?" and len(result.segments) == 2
    assert result.avg_logprob == pytest.approx(-0.2)  # weighted by length: (3 * -.1 + -.5) / 4
    assert result.no_speech_prob == pytest.approx(0.1)
    assert (result.duration_s, result.device, result.model) == (4.0, "cpu", asr.model)
    call = fake_faster_whisper.calls[-1]
    assert call["n"] == 4 * 16000 and call["beam_size"] == 3 and call["language"] == "en"
    assert call["hotwords"] == "GPU CUDA" and call["condition_on_previous_text"] is False
    with pytest.raises(ValueError, match="one channel"):
        t.transcribe(AudioBuffer(np.zeros((100, 2), np.float32), 48000))


def test_auto_falls_back_to_the_processor(config, tmp_path, fake_faster_whisper, monkeypatch
                                          ) -> None:
    monkeypatch.setattr(whisper, "cuda_available", lambda: True)
    fake_faster_whisper.fail_on = ("cuda",)
    asr = dataclasses.replace(config.asr, device="auto")
    t = whisper.WhisperTranscriber(tmp_path, asr)
    assert t.device == "cpu" and "cublas64_12.dll" in t.note
    with pytest.raises(AsrUnavailable, match="on cuda"):  # asked for explicitly: no silent CPU
        whisper.WhisperTranscriber(tmp_path, asr, device="cuda")


def test_one_model_in_memory(config, tmp_path, fake_faster_whisper) -> None:
    for name in config.asr.models[config.asr.model].files:
        (tmp_path / name).write_bytes(b"x")
    cfg = dataclasses.replace(config, asr=dataclasses.replace(config.asr, model_dir=tmp_path,
                                                              device="cpu"))
    whisper.unload_transcriber()
    first = whisper.load_transcriber(cfg)
    assert whisper.load_transcriber(cfg) is first
    assert whisper.unload_transcriber() and not whisper.unload_transcriber()
    assert whisper.load_transcriber(cfg) is not first
    whisper.unload_transcriber()


def test_configuration_errors_are_clear(configs_dir, tmp_path) -> None:
    text = (configs_dir / "asr" / "default.yaml").read_text(encoding="utf-8")
    current = load_asr_config(configs_dir / "asr" / "default.yaml").model
    path = tmp_path / "asr.yaml"
    for old, new, message in ((f"model: {current} ", "model: huge.en ", "'model' must be one of"),
                              ("device: auto ", "device: tpu ", "'device' must be"),
                              ("min_chars: 1 ", "min_chars: 0 ", "min_chars")):
        assert old in text
        path.write_text(text.replace(old, new), encoding="utf-8")
        with pytest.raises(ConfigError, match=message):
            load_asr_config(path)
    path.write_text("enhancement: true\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="missing"):
        load_assistant_config(path)


def test_the_prompts(configs_dir) -> None:
    from soundspy.training.real_asr import read_prompts, split_prompts

    prompts = read_prompts(configs_dir / "asr" / "prompts.txt")
    assert len(prompts) == 40 and len({p.text for p in prompts}) == 40
    tuning, held_out = split_prompts(prompts, "tuning"), split_prompts(prompts, "held-out")
    assert len(tuning) == len(held_out) == 20 and not set(tuning) & set(held_out)
