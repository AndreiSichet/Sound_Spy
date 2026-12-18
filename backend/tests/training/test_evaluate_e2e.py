"""The end-to-end experiment (step 13): the prompts' expectations, the noisy recordings, scoring and
summaries, a whole small run with stand-ins. No model, no data."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from soundspy.assistant.tools import FunctionTool, ToolResult
from soundspy.config import ConfigError, load_config
from soundspy.training import evaluate_e2e as e2e
from soundspy.training import evaluate_tools as et

SR = e2e.SR


def _db(power: float) -> float:
    return 10 * np.log10(power)


# --- what is expected ---------------------------------------------------------------------------


def test_the_expectations_fit_the_prompts() -> None:
    settings = e2e.load_settings(load_config())
    prompts = settings["prompts"]
    assert len(prompts) == 40 and prompts[1]["question"] == "What GPU does this machine have?"
    system = [p for p in prompts.values() if p.get("values")]
    direct = [p for p in prompts.values() if p.get("facts")]
    assert len(system) == 9 and len(direct) == 18
    assert all(p["category"] and p["route"] == ["system"] for p in system)
    for number, item in settings["web"]["prompts"].items():
        assert prompts[number]["route"] == ["search"] and item["key"]


@pytest.mark.parametrize(("change", "message"), [
    (lambda d: d["prompts"].pop(3), "numbered 1-40"),
    (lambda d: d["prompts"][3].update(route=["web"]), "unknown route"),
    (lambda d: d["prompts"][9].update(facts=["("]), "prompt 9")])
def test_mistakes_in_the_settings_are_found(tmp_path, change, message) -> None:
    import yaml

    config = load_config()
    data = yaml.safe_load(e2e.settings_path(config).read_text(encoding="utf-8"))
    change(data)
    (tmp_path / "assistant").mkdir()
    (tmp_path / "asr").mkdir()
    (tmp_path / "asr" / "prompts.txt").write_bytes(
        (config.configs_dir / "asr" / "prompts.txt").read_bytes())
    (tmp_path / "assistant" / "e2e_eval.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        e2e.load_settings(dataclasses.replace(config, configs_dir=tmp_path))


# --- the recordings -----------------------------------------------------------------------------


def test_babble_is_people_talking_without_anything_louder() -> None:
    index = pd.DataFrame([
        {"clip_id": i, "raw_labels": labels, "role": role, "split": split, "duration_s": s}
        for i, labels, role, split, s in [
            ("good", ["Chatter", "Dishes"], "bg", "test", 9.0),
            ("music", ["Chatter", "Music"], "bg", "test", 9.0),
            ("short", ["Chatter"], "bg", "test", 2.0),
            ("train", ["Chatter"], "bg", "train", 9.0),
            ("wanted", ["Chatter"], "fg:speech", "test", 9.0),
            ("rain", ["Rain"], "bg", "test", 9.0)]])
    assert e2e.babble_ids(index, {"any": "Chatter", "none": "Music|Sing"}) == ["good"]


def test_every_system_and_ratio_gets_the_same_noise() -> None:
    settings = {"seed": 1, "draws": 2, "snrs_db": [0, 10]}
    cases = e2e.make_cases(settings, [1, 2], {"music": ["a", "b", "c"], "babble": ["x"]})
    assert len(cases) == 2 * (1 + 2 * 2 * 2)
    assert cases == e2e.make_cases(settings, [1, 2], {"music": ["a", "b", "c"], "babble": ["x"]})
    by_draw = {}
    for c in cases:
        if c.noise:
            by_draw.setdefault((c.prompt, c.kind, c.draw), set()).add(c.noise)
    assert all(len(noises) == 1 for noises in by_draw.values())
    assert by_draw[1, "music", 0] != by_draw[1, "music", 1]  # two different ones
    assert cases[0].condition == "clean" and cases[1].condition == "music +0 dB"
    with pytest.raises(e2e.E2eError, match="no clips"):
        e2e.make_cases(settings, [1], {"music": []})


def test_the_question_follows_the_rooms_own_tone() -> None:
    rng = np.random.default_rng(0)
    take = (1e-3 * rng.standard_normal(20 * SR)).astype(np.float32)
    start, stop = 10 * SR, 12 * SR
    take[start:stop] += (0.1 * rng.standard_normal(stop - start)).astype(np.float32)
    x, a, b = e2e.question_with_lead(take, {"start": start, "stop": stop}, lead_s=2.0,
                                     preroll_s=0.4, postroll_s=0.3)
    assert a == 2 * SR and b - a == round(2.7 * SR)  # what push-to-talk records
    assert x.size == b + round(e2e.ea.TAIL_S * SR)
    assert _db(np.mean(x[:a] ** 2)) == pytest.approx(-60, abs=0.5)  # the room, not the question
    np.testing.assert_array_equal(x[a + SR // 2:b], take[start - round(0.4 * SR) + SR // 2:
                                                         stop + round(0.3 * SR)])


def test_noise_level_is_against_the_active_speech() -> None:
    rng = np.random.default_rng(0)
    speech = np.zeros(4 * SR, np.float32)
    speech[SR:2 * SR] = 0.1 * rng.standard_normal(SR)  # 1 s of speech in 4 s
    noise = (3.0 * rng.standard_normal(5 * SR)).astype(np.float32)
    y = e2e.add_noise(speech, 0, speech.size, noise, 5.0)
    assert _db(0.01 / np.mean((y - speech) ** 2)) == pytest.approx(5.0, abs=0.3)
    assert y.dtype == np.float32


# --- scoring ------------------------------------------------------------------------------------


def _answer(text="", *tools):
    return {"text": text, "tools": [{"name": n, "category": c, "ok": ok, "result": r}
                                    for n, c, ok, r in tools]}


def test_the_way_a_question_went() -> None:
    item = {"route": ["system"], "category": ["disks"]}
    system = lambda category, ok=True: _answer("", (et.SYSTEM, category, ok, ""))  # noqa: E731
    web = _answer("", (et.SEARCH, None, True, ""))
    assert e2e.score_way(item, system("disks")) and e2e.score_way(item, system("all"))
    assert not e2e.score_way(item, system("memory"))
    assert not e2e.score_way(item, system("disks", ok=False))
    assert not e2e.score_way(item, web) and not e2e.score_way(item, _answer("48 GB"))
    assert e2e.score_way({"route": ["direct", "search"]}, web)
    assert e2e.score_way({"route": ["direct"]}, _answer("Canberra."))


def test_the_answer_is_checked_against_what_the_tool_read() -> None:
    item = {"values": [r"Drive D: ([\d.]+) GB free"]}
    tool = (et.SYSTEM, "disks", True, "Drive D: 118 GB free of 330 GB")
    assert e2e.score_text(item, _answer("You have **118 GB** free.", tool)) is True
    assert e2e.score_text(item, _answer("You have 330 GB free.", tool)) is False
    assert e2e.score_text(item, _answer("118 GB, I guess.")) is False  # nothing was read
    fact = {"facts": [r"\b5000|5120\b"], "wrong": ["50000"]}
    assert e2e.score_text(fact, _answer("That is 5000 megabytes.")) is True
    assert e2e.score_text(fact, _answer("5000 or 50000.")) is False
    assert e2e.score_text({"route": ["direct"]}, _answer("A fun fact.")) is None


def _row(prompt=1, system="raw", kind="clean", snr=None, errors=0, rejected="", heard="q", **more):
    return {"prompt": prompt, "kind": kind, "snr_db": snr, "draw": 0, "noise": "", "system": system,
            "errors": errors, "words": 5, "rejected": rejected, "asr_s": 0.1, "heard": heard,
            **more}


def test_a_rejected_recording_is_neither_understood_nor_answered() -> None:
    settings = {"prompts": {1: {"route": ["direct"], "facts": ["canberra"]},
                            2: {"route": ["direct"]}}}
    rows = e2e.score_rows(settings, [_row(), _row(rejected="no_speech", heard=""), _row(2)],
                          {"q": _answer("Canberra")})
    assert [(r["understood"], r["correct"], r["class"]) for r in rows] == [
        (1, 1, "direct"), (0, 0, "direct"), (1, None, "")]


def test_the_interval_is_over_prompts() -> None:
    rows = [r for p in range(1, 21) for r in (
        _row(p, "raw", errors=2, understood=0, correct=0 if p % 2 else None),
        _row(p, "enh_10", errors=1, understood=1, correct=1 if p % 2 else None))]
    d = e2e.difference(rows, "wer", "enh_10", "raw")
    assert d["difference"] == pytest.approx(-0.2) and d["low"] == d["high"] == pytest.approx(-0.2)
    assert e2e.difference(rows, "correct", "enh_10", "raw")["prompts"] == 10
    mixed = [{**r, "errors": r["prompt"] % 3 if r["system"] == "raw" else 1} for r in rows]
    d = e2e.difference(mixed, "wer", "enh_10", "raw")
    assert d["low"] < d["difference"] < d["high"]


# --- a whole run --------------------------------------------------------------------------------


class _Pool:
    """Runs the work at once, in this process."""

    def __init__(self, workers, mp_context=None, initializer=None, initargs=()) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        pass

    def submit(self, function, *args):
        return type("Future", (), {"result": staticmethod(lambda: function(*args))})


def test_a_run_from_the_recordings_to_the_table(tools_run, tmp_path) -> None:
    config, client = tools_run
    result = e2e.run_evaluation(config, parts=("asr", "answers"), client=client,
                                progress=lambda m: None)
    cells = result["summary"]["conditions"]
    assert cells["clean"]["raw"]["wer"] == 0.0 and cells["clean"]["raw"]["correct"] == 1.0
    loud = cells["music +0 dB"]
    assert loud["raw"]["rejected"] == 1.0 and loud["raw"]["understood"] == 0.0
    assert loud["enh_10"]["understood"] == 1.0
    assert result["summary"]["differences"]["music +0 dB"]["enh_10"]["understood"][
        "difference"] == 1.0
    assert client.asked == 2  # every different text once
    text = (result["path"] / "metrics.md").read_text(encoding="utf-8")
    assert "the owner's music" in text and "enhanced, 10 dB" in text and "None" not in text
    rows = e2e.read_rows(result["path"] / "rows.csv")
    assert len(rows) == result["recordings"] * 2 and rows[0]["snr_db"] is None

    again = e2e.run_evaluation(config, parts=("answers",), client=client, progress=lambda m: None)
    assert client.asked == 2 and again["summary"] == result["summary"]  # stored answers are used


def test_answers_need_recordings(config, tmp_path) -> None:
    ready = dataclasses.replace(load_config(), paths={**config.paths, "experiments": tmp_path})
    with pytest.raises(e2e.E2eError, match="--part asr"):
        e2e.run_evaluation(ready, parts=("answers",), progress=lambda m: None)


@pytest.fixture
def tools_run(monkeypatch, tmp_path):
    """The real configuration with two prompts, stand-ins for the audio, the recognition and the
    language model."""
    import concurrent.futures

    import soundspy.asr.whisper
    import soundspy.assistant.tools as tools
    from soundspy.llm.base import ChatDone, ChatStats, TextDelta

    config = load_config()
    config = dataclasses.replace(config, paths={**config.paths, "experiments": tmp_path})
    settings = {"session": "s", "seed": 0, "draws": 1, "snrs_db": [0], "attenuations_db": [10],
                "noise": {"music": {}, "room_music": {}}, "prompts": {
                    1: {"id": "p01", "route": ["system"], "category": ["disks"],
                        "values": [r"Drive D: (\d+) GB"],
                        "question": "How much free space is left on drive D?"},
                    2: {"id": "p02", "route": ["direct"], "facts": ["canberra"],
                        "question": "What is the capital of Australia?"}}}
    monkeypatch.setattr(e2e, "load_settings", lambda c: settings)
    monkeypatch.setattr(e2e, "noise_pools", lambda c, s: {"music": ["m"], "room_music": ["r@0"]})
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(e2e, "_prepare", lambda case: (case, {
        system: np.full(10, case.prompt + (0.5 if case.noise and system == "raw" else 0.0))
        for system in ("raw", "enh_10")}))
    monkeypatch.setattr(soundspy.asr.whisper, "load_transcriber",
                        lambda c: type("T", (), {"start": lambda self: None})())

    def recognise(transcriber, config, utterance, condition, kind, snr, system, reference, samples):
        lost = samples[0] % 1 != 0
        return e2e.ea.Row(utterance, condition, kind, snr, system, reference, "" if lost else
                          reference, e2e.ea.word_errors(reference, "" if lost else reference),
                          0.1, 1.0, "no_speech" if lost else None, 0.0, None)

    monkeypatch.setattr(e2e.ea, "recognise", recognise)
    disks = FunctionTool(et.SYSTEM, "reads", {"type": "object", "properties": {
        "category": {"type": "string"}}}, lambda category: ToolResult("Drive D: 118 GB free"))
    monkeypatch.setattr(tools, "build_tools", lambda *a: tools.ToolRegistry([disks]))

    class Stream:
        cancelled = False

        def __init__(self, events) -> None:
            self.events = iter(events)

        def __iter__(self):
            return self.events

        def __next__(self):
            return next(self.events)

        def cancel(self) -> None: ...

    class Client:
        name, asked = "stub", 0

        def chat(self, messages, tools=None, *, options=None):
            Client.asked += 1
            question = [m for m in messages if m.role == "user"][-1].content
            text = "118 GB are free." if "drive D" in question else "Canberra."
            return Stream([TextDelta(text), ChatDone(text, (), ChatStats(answer_tokens=4))])

    return config, Client()
