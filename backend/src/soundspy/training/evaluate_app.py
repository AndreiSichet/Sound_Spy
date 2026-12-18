"""The whole app under load (step 13): what ``soundspy soak --app`` measures.

A client like the page (REST + WebSocket) drives a real server in its own process:

- :func:`run_soak`: the two modes in turn. Sound Focus listens to the microphone (Hybrid, Speech,
  *Listen* on but muted: the speaker stream runs, so underruns are real). The assistant hears the
  owner's recorded prompts at real-time speed; the button is pressed and released where the owner
  pressed it, one question every half minute, answers spoken. So the same run gives the response
  times of the whole chain and the memory and processor use of both modes.
- :func:`run_switches`: the modes are switched as fast as somebody could hit the buttons.
- :func:`run_turns`: one long conversation, typed, then its transcript and PDF.

The library starts no server: the caller (``cli/soak_cmd.py``) does, and passes its port and
process id.
"""

from __future__ import annotations

import json
import random
import statistics
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from soundspy.engine.resources import device_memory_mb, ollama_memory_mb

Progress = Callable[[str], None]
MODES = ("semantic", "assistant")
QUESTION_GUARD_S = 0.05  # the button goes down this long before the prompt, and up after it
ANSWER_TIMEOUT_S = 60.0
START_TIMEOUT_S = 120.0
ANSWER_MARGIN_S = 25.0  # no question is asked that close to the end of the assistant's turn


class AppError(RuntimeError):
    """The server refused something, or did not do it in time."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class App:
    """A client of the running server: what the page does, without a browser."""

    def __init__(self, port: int, pid: int) -> None:
        import psutil
        from websockets.sync.client import connect

        self.base = f"http://127.0.0.1:{port}"
        self.process = psutil.Process(pid)
        self.process.cpu_percent()
        self.status: dict[str, Any] = {}
        self.status_at = 0.0
        self.events: list[tuple[float, str, dict[str, Any]]] = []
        self.problems: list[dict[str, Any]] = []
        self._new = threading.Condition()
        self._connection = connect(f"ws://127.0.0.1:{port}/ws/session", max_size=None,
                                   origin="http://localhost:5173")
        self._ws = self._connection.__enter__()
        self._reader = threading.Thread(target=self._read, name="soundspy-test-client", daemon=True)
        self._reader.start()

    def _read(self) -> None:
        from websockets.exceptions import ConnectionClosed

        try:
            for raw in self._ws:
                now, message = time.perf_counter(), json.loads(raw)
                kind, payload = message["type"], message["payload"]
                with self._new:
                    if kind == "status":
                        self.status, self.status_at = payload, now
                    elif kind in ("warning", "error"):
                        self.problems.append({"time": datetime.now().isoformat(timespec="seconds"),
                                              "type": kind, **payload})
                    elif kind.startswith("answer") or kind in ("transcript", "tts", "ptt"):
                        self.events.append((now, kind, payload))
                    self._new.notify_all()
        except (ConnectionClosed, OSError):
            return

    def send(self, kind: str, **payload: Any) -> None:
        self._ws.send(json.dumps({"type": kind, "t": 0, "payload": payload}))

    def request(self, method: str, path: str, body: Any = None, timeout: float = 300.0) -> bytes:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.base + path, data=data, method=method,
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            raise AppError(exc.read().decode("utf-8", "replace")[:500], exc.code) from exc

    def json(self, method: str, path: str, body: Any = None) -> Any:
        return json.loads(self.request(method, path, body))

    def wait(self, what: str, test: Callable[[], Any], timeout: float) -> Any:
        end = time.perf_counter() + timeout
        with self._new:
            while not (found := test()):
                left = end - time.perf_counter()
                if left <= 0:
                    raise AppError(f"no {what} within {timeout:g} s")
                self._new.wait(min(left, 0.5))
        return found

    def event(self, kind: str, since: int, test: Callable[[dict], bool] = lambda p: True
              ) -> tuple[float, dict[str, Any]] | None:
        return next(((at, p) for at, k, p in self.events[since:] if k == kind and test(p)), None)

    def start(self, mode: str, source: dict[str, Any] | None = None) -> float:
        """Start a session; seconds until the first sound was processed."""
        asked = time.perf_counter()
        self.json("POST", "/api/session/start",
                  {"mode": mode, "source": source or {"type": "mic"}})

        def running() -> bool:
            s = self.status
            if s.get("state") == "error":
                raise AppError(f"the session failed: {s.get('message')}")
            return (self.status_at > asked and s.get("mode") == mode
                    and s.get("state") == "running" and s.get("chunks_processed", 0) > 0)

        self.wait(f"running {mode} session", running, START_TIMEOUT_S)
        return time.perf_counter() - asked

    def stop(self) -> dict[str, Any]:
        return self.json("POST", "/api/session/stop")

    def memory(self) -> dict[str, float | None]:
        """In MB: the server, Ollama's processes, the whole computer, the whole card."""
        import psutil

        card = device_memory_mb()
        return {"ram_mb": round(self.process.memory_info().rss / 2**20, 1),
                "ollama_mb": ollama_memory_mb(),
                "computer_mb": round(psutil.virtual_memory().used / 2**20, 1),
                "card_mb": card["used"] if card else None}

    def close(self) -> None:
        self._connection.__exit__(None, None, None)
        self._reader.join(5.0)


# --- the soak -----------------------------------------------------------------------------------


@dataclass
class Prompts:
    """The owner's recorded prompts: where each one is in the file, in seconds."""

    path: str  # relative to the project
    duration_s: float
    marks: list[dict[str, Any]]  # prompt, text, start_s, stop_s


def load_prompts(root: Path, folder: Path, take: str, wanted: Sequence[int]) -> Prompts:
    import soundfile as sf

    wav = folder / f"{take}.wav"
    info = sf.info(wav)
    marks = json.loads((folder / f"{take}.json").read_text(encoding="utf-8"))["marks"]
    return Prompts(wav.resolve().relative_to(root.resolve()).as_posix(), info.duration, [
        {"prompt": m["prompt"], "text": m["text"], "start_s": m["start"] / info.samplerate,
         "stop_s": m["stop"] / info.samplerate} for m in marks if m["prompt"] in set(wanted)])


def next_prompt(prompts: Prompts, position_s: float, earliest_s: float, used: dict[int, int],
                window_s: float = 12.0) -> dict[str, Any]:
    """The prompt to ask next: of those that come within ``window_s`` after ``earliest_s`` seconds
    from now, the one asked least often; ``in_s`` = seconds until it begins (the file loops)."""
    coming = [{**m, "in_s": (m["start_s"] - position_s) % prompts.duration_s}
              for m in prompts.marks]
    coming = sorted((m for m in coming if m["in_s"] >= earliest_s), key=lambda m: m["in_s"]) or \
        sorted(coming, key=lambda m: m["in_s"])
    near = [m for m in coming if m["in_s"] <= coming[0]["in_s"] + window_s]
    return min(near, key=lambda m: (used.get(m["prompt"], 0), m["in_s"]))


@dataclass
class _Watch:
    """Samples in the background: a row every ``every_s``, the card's peak in between, and the
    moment of every underrun."""

    app: App
    every_s: float
    started: float
    rows: list[dict[str, Any]] = field(default_factory=list)
    underruns: list[dict[str, Any]] = field(default_factory=list)
    period: int = 0

    def __post_init__(self) -> None:
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="soundspy-test-watch", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        peak, seen, next_row = 0.0, (0, 0), self.started
        while not self._stop.wait(0.1):
            now, status = time.perf_counter(), self.app.status
            card = device_memory_mb()
            peak = max(peak, card["used"] if card else 0.0)
            count = (self.period, status.get("output_underruns", 0))
            if count[0] == seen[0] and count[1] > seen[1]:
                self.underruns.append({"t_s": round(now - self.started, 1), "period": self.period,
                                       "mode": status.get("mode"), "count": count[1] - seen[1]})
            seen = count
            if now >= next_row:
                next_row = now + self.every_s
                self.rows.append({
                    "t_s": round(now - self.started, 1), "period": self.period,
                    "mode": status.get("mode"), "state": status.get("state"),
                    "underruns": status.get("output_underruns"),
                    "dropped": status.get("dropped_chunks"), "rtf_p95": status.get("rtf_p95"),
                    "cpu_percent": round(self.app.process.cpu_percent(), 1),
                    **self.app.memory(), "card_peak_mb": peak})
                peak = 0.0

    def close(self) -> None:
        self._stop.set()
        self._thread.join(5.0)


def ask_aloud(app: App, prompts: Prompts, mark: dict[str, Any], position: Callable[[], float]
              ) -> dict[str, Any]:
    """Hold the button during one recorded prompt and follow the answer. Seconds count from
    letting go of the button."""
    target = time.perf_counter() + (mark["start_s"] - QUESTION_GUARD_S - position()) \
        % prompts.duration_s
    while (left := target - time.perf_counter()) > 0:
        time.sleep(min(left, 0.05) if left > 0.02 else left / 2)
    since = len(app.events)
    app.send("ptt_start", web="off")
    time.sleep(mark["stop_s"] - mark["start_s"] + 2 * QUESTION_GUARD_S)
    app.send("ptt_stop", web="off")
    released = time.perf_counter()
    row: dict[str, Any] = {"prompt": mark["prompt"], "said": mark["text"]}

    def seconds(found) -> float | None:
        return None if found is None else round(found[0] - released, 3)

    heard = app.wait("transcript", lambda: app.event("transcript", since), ANSWER_TIMEOUT_S)
    text = heard[1]
    row |= {"heard": text.get("text"), "rejected": text.get("rejected") or None,
            "text_s": seconds(heard), "recognition_s": (text.get("asr") or {}).get("elapsed_s")}
    if row["rejected"]:
        return row
    end = app.wait("answer", lambda: app.event("answer_done", since)
                   or app.event("answer_error", since), ANSWER_TIMEOUT_S)
    answer = end[1]["answer"]
    row |= {"first_word_s": seconds(app.event("answer_delta", since)), "done_s": seconds(end),
            "state": answer["state"], "error": answer["error"], "answer": answer["text"],
            "route": answer["route"]["used"],
            "tokens_per_s": answer["timings"].get("tokens_per_s"), "id": text.get("id")}
    return row


def _speech_of(app: App, session_id: str) -> dict[str, dict[str, Any]]:
    """What the stored turns say about the voice, by turn."""
    items = app.json("GET", f"/api/assistant/sessions/{session_id}")["items"]
    return {t["id"]: t["speech"] for t in items if t.get("id") and t.get("speech")}


def run_soak(app: App, prompts: Prompts, *, minutes: float = 60.0, turn_minutes: float = 5.0,
             every_s: float = 30.0, sample_s: float = 10.0, attenuation_db: float = 40.0,
             save: Callable[[dict[str, Any]], None] = lambda result: None,
             progress: Progress = print) -> dict[str, Any]:
    app.json("PUT", "/api/session/target", {"labels": ["speech"],
                                            "attenuation_db": attenuation_db})
    app.json("PUT", "/api/session/monitor", {"enabled": True, "gain_db": 0.0, "muted": True})
    app.json("PUT", "/api/assistant/speech", {"enabled": True})
    started = time.perf_counter()
    watch = _Watch(app, sample_s, started)
    result: dict[str, Any] = {"time": datetime.now().isoformat(timespec="seconds"),
                              "kind": "app", "minutes": minutes, "turn_minutes": turn_minutes,
                              "question_every_s": every_s, "attenuation_db": attenuation_db,
                              "periods": [], "questions": []}
    used: dict[int, int] = {}
    try:
        while (elapsed := time.perf_counter() - started) < minutes * 60 - 1:
            number = len(result["periods"])
            mode = MODES[number % 2]
            watch.period = number
            period = {"number": number, "mode": mode, "t_s": round(elapsed, 1)}
            end = min(started + minutes * 60, time.perf_counter() + turn_minutes * 60)
            period["start_s"] = round(app.start(mode, None if mode == "semantic" else {
                "type": "file", "path": prompts.path, "loop": True}), 2)
            if mode == "semantic":
                while time.perf_counter() < end and app.status.get("state") == "running":
                    time.sleep(0.5)
            else:
                rows = _questions(app, prompts, end, every_s, used, progress)
                speech = _speech_of(app, app.status["assistant"]["session_id"])
                for row in rows:
                    row["period"], row["speech"] = number, speech.get(row.pop("id", None))
                result["questions"] += rows
            status = app.status
            stopping = time.perf_counter()
            final = app.stop()
            period |= {"stop_s": round(time.perf_counter() - stopping, 2),
                       "state_before_stop": status.get("state"), "message": status.get("message"),
                       **{k: final.get(k) for k in ("output_underruns", "dropped_chunks",
                                                    "output_dropped", "input_overflows",
                                                    "chunks_processed", "rtf_p95")},
                       **app.memory()}
            result["periods"].append(period)
            result |= {"samples": watch.rows, "underruns": watch.underruns,
                       "problems": app.problems}
            result["summary"] = summarise(result)
            save(result)
            progress(f"{number + 1}: {mode}, start {period['start_s']} s, underruns "
                     f"{period['output_underruns']}, dropped {period['dropped_chunks']}, server "
                     f"{period['ram_mb']:.0f} MB, card {period['card_mb']:.0f} MB")
            if status.get("state") == "error":
                raise AppError(f"the session failed: {status.get('message')}")
    finally:
        watch.close()
    return result


def _questions(app: App, prompts: Prompts, end: float, every_s: float, used: dict[int, int],
               progress: Progress) -> list[dict[str, Any]]:
    def position() -> float:
        s = app.status
        return s["chunks_processed"] * s["chunk_ms"] / 1000.0 + time.perf_counter() - app.status_at

    rows: list[dict[str, Any]] = []
    last = time.perf_counter() - every_s
    while True:
        mark = next_prompt(prompts, position() % prompts.duration_s,
                           max(0.5, last + every_s - time.perf_counter()), used)
        if time.perf_counter() + mark["in_s"] + ANSWER_MARGIN_S > end:
            break
        last = time.perf_counter() + mark["in_s"]
        used[mark["prompt"]] = used.get(mark["prompt"], 0) + 1
        row = ask_aloud(app, prompts, mark, lambda: position() % prompts.duration_s)
        rows.append(row)
        progress(f"  {row.get('heard')!r}: text {row['text_s']} s, done {row.get('done_s')} s "
                 f"{row.get('error') or row.get('rejected') or ''}")
    while time.perf_counter() < end and app.status.get("state") == "running":
        time.sleep(0.5)
    return rows


def _spread(values: Sequence[float | None]) -> dict[str, float] | None:
    known = sorted(v for v in values if v is not None)
    if not known:
        return None
    return {"n": len(known), "median": round(statistics.median(known), 3),
            "p95": round(known[min(len(known) - 1, int(0.95 * len(known)))], 3),
            "max": round(known[-1], 3)}


def summarise(result: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode in MODES:
        periods = [p for p in result["periods"] if p["mode"] == mode]
        rows = [r for r in result["samples"] if r["mode"] == mode and r["state"] == "running"]
        if not periods or not rows:
            continue
        last = {p["number"]: [r for r in rows if r["period"] == p["number"]] for p in periods}
        ends = [v[-1] for v in last.values() if v]
        out[mode] = {
            "periods": len(periods), "underruns": sum(p["output_underruns"] or 0 for p in periods),
            "dropped": sum(p["dropped_chunks"] or 0 for p in periods),
            "rtf_p95_max": max((r["rtf_p95"] for r in rows if r["rtf_p95"] is not None),
                               default=None),
            "start_s": _spread([p["start_s"] for p in periods]),
            "cpu_percent": _spread([r["cpu_percent"] for r in rows]),
            "ram_mb": [r["ram_mb"] for r in ends], "ollama_mb": [r["ollama_mb"] for r in ends],
            "computer_mb": [r["computer_mb"] for r in ends],
            "card_mb": [r["card_mb"] for r in ends],
            "card_peak_mb": max(r["card_peak_mb"] for r in rows)}
    asked = result["questions"]
    if asked:
        spoken = [q["speech"] for q in asked if q.get("speech")]
        sounded = [s for s in spoken if s["first_sound_s"] is not None]
        out["questions"] = {
            "asked": len(asked), "refused": sum(bool(q["rejected"]) for q in asked),
            "errors": sum(q.get("state") not in (None, "done") for q in asked),
            **{k: _spread([q.get(k) for q in asked]) for k in (
                "recognition_s", "text_s", "first_word_s", "done_s", "tokens_per_s")},
            "first_spoken_word_s": _spread([s["first_sound_s"] for s in sounded]),
            "sentence_to_sound_s": _spread([s["first_sound_s"] - s["first_sentence_s"]
                                            for s in sounded if s["first_sentence_s"] is not None]),
            "voice_rtf": _spread([s["synthesis_s"] / s["audio_s"] for s in spoken if s["audio_s"]]),
            "pieces": sum(s["pieces"] for s in spoken),
            "late_pieces": sum(s["late"] for s in spoken)}
    out["problems"] = len(result["problems"])
    return out


# --- switching as fast as possible ----------------------------------------------------------------


def run_switches(app: App, count: int = 30, *, seed: int = 0, progress: Progress = print
                 ) -> dict[str, Any]:
    """Start, stop and start the other mode without waiting; now and then Start is hit twice.
    Afterwards both modes must still work, and nothing may stay on the card."""
    rng = random.Random(seed)
    app.start("semantic")  # both modes' code is loaded before the figures are compared
    app.stop()
    app.start("assistant")
    app.stop()
    before = _settled(app)
    refused, slowest = 0, 0.0
    started = time.perf_counter()
    for i in range(count):
        at = time.perf_counter()
        app.json("POST", "/api/session/start", {"mode": MODES[i % 2], "source": {"type": "mic"}})
        if rng.random() < 0.3:
            try:
                app.json("POST", "/api/session/start", {"mode": MODES[(i + 1) % 2],
                                                        "source": {"type": "mic"}})
            except AppError as exc:
                if exc.status != 409:
                    raise
                refused += 1
        wait = rng.choice((0.0, 0.1, 0.5, 1.5, 3.0))
        time.sleep(wait)
        app.stop()
        slowest = max(slowest, time.perf_counter() - at - wait)
        progress(f"{i + 1}: {MODES[i % 2]}, {wait:g} s, {time.perf_counter() - at - wait:.2f} s "
                 "for starting and stopping")
    took = time.perf_counter() - started
    works = {"semantic_start_s": round(app.start("semantic"), 2)}
    app.stop()
    works["assistant_start_s"] = round(app.start("assistant"), 2)
    since = len(app.events)
    app.send("ask", text="What is the capital of Australia?", web="off")
    end = app.wait("answer", lambda: app.event("answer_done", since)
                   or app.event("answer_error", since), ANSWER_TIMEOUT_S)
    works["answer"] = end[1]["answer"]["text"] or end[1]["answer"]["error"]
    app.stop()
    after = _settled(app)
    return {"time": datetime.now().isoformat(timespec="seconds"), "kind": "switches",
            "count": count, "seconds": round(took, 1), "second_start_refused": refused,
            "slowest_s": round(slowest, 2), "before": before, "after": after, "then": works,
            "problems": app.problems}


def _settled(app: App, seconds: float = 3.0) -> dict[str, Any]:
    """Memory and threads once nothing runs any more (the last mode's models stay loaded)."""
    time.sleep(seconds)
    return {**app.memory(), "threads": app.process.num_threads(), "state": app.status["state"]}


# --- a long conversation --------------------------------------------------------------------------


def run_turns(app: App, questions: Sequence[str], *, progress: Progress = print) -> dict[str, Any]:
    app.json("PUT", "/api/assistant/transcript", {"enabled": True})
    app.json("PUT", "/api/assistant/speech", {"enabled": False})
    app.start("assistant")
    session, rows, before = app.status["assistant"]["session_id"], [], app.memory()
    for i, question in enumerate(questions, 1):
        since, at = len(app.events), time.perf_counter()
        app.send("ask", text=question, web="off")
        end = app.wait("answer", lambda n=since: app.event("answer_done", n)
                       or app.event("answer_error", n), ANSWER_TIMEOUT_S)
        first, answer = app.event("answer_delta", since), end[1]["answer"]
        rows.append({"turn": i, "first_word_s": None if first is None else round(first[0] - at, 3),
                     "done_s": round(end[0] - at, 3), "state": answer["state"],
                     "prompt_tokens": answer["tokens"].get("prompt"), "answer": answer["text"]})
        if i % 10 == 0:
            progress(f"  {i}: first word {rows[-1]['first_word_s']} s, "
                     f"{rows[-1]['prompt_tokens']} tokens read")
    after = app.memory()
    files = {}
    for ending in ("md", "pdf"):
        at = time.perf_counter()
        content = app.request("GET", f"/api/assistant/sessions/{session}/transcript.{ending}")
        files[ending] = {"seconds": round(time.perf_counter() - at, 2), "bytes": len(content)}
    stored = len(app.json("GET", f"/api/assistant/sessions/{session}")["items"])
    app.stop()
    tokens = [r["prompt_tokens"] for r in rows if r["prompt_tokens"]]
    return {"time": datetime.now().isoformat(timespec="seconds"), "kind": "turns",
            "turns": len(rows), "stored": stored,
            "not_done": sum(r["state"] != "done" for r in rows),
            "prompt_tokens_max": max(tokens, default=None),
            "first_word_s": _spread([r["first_word_s"] for r in rows]),
            "first_word_last_10_s": _spread([r["first_word_s"] for r in rows[-10:]]),
            "done_s": _spread([r["done_s"] for r in rows]), "files": files,
            "before": before, "after": after, "problems": app.problems, "rows": rows}
