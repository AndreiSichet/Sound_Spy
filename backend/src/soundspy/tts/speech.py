"""``Speaker``: says an answer while it is still being written (step 12).

::

    language model ─► Talk.add("RAM is fast. Sto")                     (thread soundspy-llm)
                           │ sentences.py: whole sentences, or the first part of a long one
                           ▼
        pieces ─► normalize.spoken ─► Synthesizer ─► 48 kHz, gain ─► queue of the output
                                        (thread soundspy-tts)            │
                                                                         ▼
                        loudspeakers ◄─────────────────────── the sound card's callback

* **One piece ahead of the listener.** The voice needs about 0.3 s for a second of speech, so while
  one piece is heard the next ones are computed. They are put into the output's queue as a whole:
  once there, playing does not depend on any of our threads being in time.
* **The newest talk wins.** :meth:`Speaker.begin` ends the one before. :meth:`Speaker.stop` fades
  out what is audible (8 ms), forgets what is queued and interrupts the computation.
* **The microphone hears the loudspeakers.** :attr:`Speaker.audible` is true while something is in
  the output's queue, until ``guard_ms`` after the last sound left the sound card; the recorder of
  push-to-talk leaves that time out (``assistant/utterance.py``).
* **Nothing here can break an answer.** Any failure (no device, no voice, a sentence that cannot be
  computed) ends the speech with a message; the text goes on.
* Pieces are kept for a while (``CACHE_S``): "Play" on the answer just heard starts at once.

The output stream is opened together with the session, also when nothing will be said: Windows only
lets the thread that opened the sound system start a stream. It then plays silence.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from soundspy.config import AppConfig, OutputConfig
from soundspy.core.audio import AudioBuffer
from soundspy.dsp.resample import resample
from soundspy.engine import cpu
from soundspy.io.speaker_sink import SpeakerSink, db_to_gain
from soundspy.tts.base import Cancelled, Synthesizer, TtsUnavailable
from soundspy.tts.normalize import spoken
from soundspy.tts.sentences import Piece, SentenceStream

log = logging.getLogger(__name__)

THREAD, WATCH_THREAD = "soundspy-tts", "soundspy-tts-watch"
AHEAD_S = 12.0  # so much may wait in the queue before the next piece is computed
CACHE_S = 240.0  # seconds of speech kept for "Play"
PEAK = 0.85  # the loudest sample: below the limiter, which would have to work sample by sample
POLL_S = 0.03


def speech_output(output: OutputConfig) -> OutputConfig:
    """The output's settings for speech: whole sentences wait in the queue, nothing is dropped."""
    return replace(output, prebuffer_chunks=1, max_queue_chunks=10_000, drain_after_s=1e9,
                   default_gain_db=0.0)


def voice_missing(config: AppConfig) -> str:
    """Why answers cannot be spoken ("" = they can). Loads nothing."""
    import importlib.util

    from soundspy.tts.models import model_folder

    if config.tts is None:
        return "spoken answers are not set up (configs/tts/default.yaml)"
    if any(importlib.util.find_spec(m) is None for m in ("misaki", "spacy", "onnxruntime")):
        return 'spoken answers are not installed (pip install -e ".[ml,tts]")'
    try:
        model_folder(config)
    except TtsUnavailable as exc:
        return str(exc)
    return ""


@dataclass(eq=False)
class Talk:
    """One answer being said. ``add`` and ``finish`` are called by whoever writes it."""

    speaker: Speaker
    turn_id: str
    voice: str
    speed: float
    sentences: SentenceStream
    asked_at: float  # time.monotonic()
    on_done: Callable[[dict[str, Any]], None] | None = None
    waiting: deque[Piece] = field(default_factory=deque)
    complete: bool = False  # no more text will come
    ended: str | None = None  # done | stopped | error
    computing: bool = False
    given: int = 0  # pieces so far
    spans: deque[tuple[int, int]] = field(default_factory=deque)  # (first frame, sentence number)
    last_frame: int = 0
    first_piece_at: float | None = None
    first_sentence_at: float | None = None  # complete; its first piece may have been given before
    first_sound_at: float | None = None
    late: int = 0  # pieces that were not ready when the one before had been heard
    synthesis_s: float = 0.0
    audio_s: float = 0.0

    def add(self, text: str) -> None:
        self.speaker._take(self, self.sentences.add(text))

    def finish(self) -> None:
        self.speaker._take(self, self.sentences.finish(), complete=True)

    def stop(self) -> None:
        self.speaker.stop(self)

    def record(self) -> dict[str, Any]:
        """For ``turns.jsonl``. Seconds count from letting go of the button (or Ask)."""
        def since(at: float | None) -> float | None:
            return None if at is None else round(at - self.asked_at, 3)

        return {"voice": self.voice, "speed": self.speed, "state": self.ended or "speaking",
                "pieces": self.given, "late": self.late,
                "first_piece_s": since(self.first_piece_at),
                "first_sentence_s": since(self.first_sentence_at),
                "first_sound_s": since(self.first_sound_at),
                "synthesis_s": round(self.synthesis_s, 3), "audio_s": round(self.audio_s, 3)}


class Speaker:
    """``on_change(state, turn_id, sentence, message)`` is called from any of the threads."""

    def __init__(self, config: AppConfig, sink: SpeakerSink | None,
                 on_change: Callable[[str, str | None, int, str], None], *, problem: str = "",
                 load: Callable[[AppConfig], Synthesizer] | None = None,
                 enabled: bool | None = None, voice: str | None = None,
                 speed: float | None = None) -> None:
        """``sink``: open, one channel in; None: there is no output (``problem`` says why)."""
        if load is None:
            from soundspy.tts.kokoro import load_synthesizer as load
        self.config, self.tts = config, config.tts
        self.sink, self.problem = sink, problem
        self.enabled = self.tts.speak if enabled is None else enabled
        self.voice = voice if voice in self.tts.voices else self.tts.voice
        self.speed = self.tts.speed if speed is None else speed
        self.loaded = threading.Event()  # or failed
        self._on_change, self._load = on_change, load
        self._synthesizer: Synthesizer | None = None
        self._talk: Talk | None = None
        self._shown: tuple[str, str | None, int] = ("idle", None, 0)
        self._changed = threading.Condition(threading.RLock())
        self._closing = self._wanted = False
        self._threads: list[threading.Thread] = []
        self._quiet_at = float("-inf")  # time.monotonic() when the last sound has left the card
        self._cache: OrderedDict[tuple, np.ndarray] = OrderedDict()

    # --- lifecycle -----------------------------------------------------------------------------

    @property
    def available(self) -> bool:
        return self.sink is not None and not self.problem

    def start(self) -> None:
        """Start the threads; with ``enabled`` the voice is loaded at once."""
        if not self.available or self._threads:
            return
        self._threads = [threading.Thread(target=run, name=name, daemon=True)
                         for run, name in ((self._run, THREAD), (self._watch, WATCH_THREAD))]
        for thread in self._threads:
            thread.start()
        if self.enabled:
            self.preload()

    def preload(self) -> None:
        with self._changed:
            self._wanted = True
            self._changed.notify_all()

    def close(self) -> None:
        self.stop()
        with self._changed:
            self._closing = True
            self._changed.notify_all()
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=10.0)
        sink, self.sink = self.sink, None
        if sink is not None:
            sink.close()
        self._synthesizer = None
        self._cache.clear()

    def configure(self, *, enabled: bool | None = None, voice: str | None = None,
                  speed: float | None = None) -> None:
        """The page's choices; voice and speed count from the next answer on."""
        if voice is not None:
            self.voice = voice
        if speed is not None:
            self.speed = speed
        if enabled is not None:
            self.enabled = enabled
            if not enabled:
                self.stop()
            elif self.available:
                self.preload()

    def status(self) -> dict[str, Any]:
        state, turn_id, sentence = self._shown
        return {"available": self.available, "message": self.problem, "enabled": self.enabled,
                "voice": self.voice, "speed": self.speed, "state": state, "turn_id": turn_id,
                "sentence": sentence}

    # --- talking (any thread) ------------------------------------------------------------------

    def begin(self, turn_id: str, *, asked_at: float | None = None,
              on_done: Callable[[dict[str, Any]], None] | None = None) -> Talk:
        """Start an answer; the one being said ends."""
        talk = Talk(self, turn_id, self.voice, self.speed,
                    SentenceStream(self.tts.first_chars, self.tts.max_chars),
                    time.monotonic() if asked_at is None else asked_at, on_done)
        self.stop(quietly=True)
        with self._changed:
            self._talk = talk
        return talk

    def say(self, turn_id: str, text: str) -> Talk:
        """A whole answer at once (the page's "Play")."""
        talk = self.begin(turn_id)
        talk.add(text)
        talk.finish()
        return talk

    def stop(self, talk: Talk | None = None, *, quietly: bool = False) -> bool:
        """Silence, at once. ``talk``: only if it is still the current one."""
        with self._changed:
            current = self._talk
            if current is None or (talk is not None and current is not talk):
                return False
            self._fade()
            synthesizer = self._synthesizer
            if synthesizer is not None and current.computing:
                synthesizer.cancel()
            self._end(current, "stopped", quietly=quietly)
        return True

    @property
    def audible(self) -> bool:
        """What the microphone hears now may be the assistant itself. Called on the audio thread
        for every chunk (20 ms)."""
        sink, now = self.sink, time.monotonic()
        if sink is not None and self._talk is not None and sink.queued_frames > 0:
            self._quiet_at = now + self._output_latency()
        return now < self._quiet_at + self.tts.guard_ms / 1000.0

    def _output_latency(self) -> float:
        """Seconds from the queue to the air: the sound card's own buffer."""
        sink = self.sink
        return 0.0 if sink is None else max(
            0.0, sink.latency_s - sink.queued_frames / (sink.sample_rate or 1))

    def _fade(self) -> None:
        if self.sink is not None:
            if self.sink.queued_frames > 0:
                self._quiet_at = (time.monotonic() + self._output_latency()
                                  + self.tts.fade_ms / 1000.0)
            self.sink.fade_out(self.tts.fade_ms)

    def _take(self, talk: Talk, pieces: list[Piece], *, complete: bool = False) -> None:
        with self._changed:
            if talk is not self._talk:
                return
            if pieces and talk.first_piece_at is None:
                talk.first_piece_at = time.monotonic()
                self._show("preparing", talk)
            if talk.first_sentence_at is None and any(p.ends for p in pieces):
                talk.first_sentence_at = time.monotonic()
            talk.waiting.extend(pieces)
            talk.complete = talk.complete or complete
            self._changed.notify_all()

    def _end(self, talk: Talk, how: str, message: str = "", *, quietly: bool = False) -> None:
        """Called with the lock held."""
        talk.ended = how
        talk.waiting.clear()
        self._talk = None
        if not quietly:
            self._show("idle", talk, message=message)
        if talk.on_done is not None and talk.first_sound_at is not None:
            try:
                talk.on_done(talk.record())
            except Exception:  # noqa: BLE001 - e.g. the disk is full: not the voice's problem
                log.exception("could not store how an answer was spoken")
        self._changed.notify_all()

    def _show(self, state: str, talk: Talk | None, sentence: int = 0, message: str = "") -> None:
        shown = (state, talk.turn_id if talk is not None else None, sentence)
        if shown != self._shown or message:
            self._shown = shown if state != "idle" else ("idle", None, 0)
            self._on_change(state, shown[1], sentence, message)

    # --- the voice's thread --------------------------------------------------------------------

    def _run(self) -> None:
        while True:
            with self._changed:
                while not self._closing and self._next() is None and not (
                        self._wanted and self._synthesizer is None):
                    self._changed.wait(0.2 if self._talk is not None else None)
                if self._closing:
                    return
                self._wanted = False
                talk = self._next()
            if self._synthesizer is None and not self._get_voice(talk):
                continue
            if talk is not None:
                self._speak_next(talk)

    def _next(self) -> Talk | None:
        """The current talk if a piece of it should be computed now."""
        talk, sink = self._talk, self.sink
        if talk is None or not talk.waiting or sink is None:
            return None
        ahead = sink.queued_frames / (sink.sample_rate or 1)
        return talk if ahead < AHEAD_S else None

    def _get_voice(self, talk: Talk | None) -> bool:
        with self._changed:
            self._show("loading", talk)
        started = time.perf_counter()
        try:
            with cpu.giving_way():  # seconds of importing, perhaps in the middle of a session
                self._synthesizer = self._load(self.config)
        except Exception as exc:  # noqa: BLE001 - the text of the answers does not need a voice
            log.warning("the voice cannot be loaded", exc_info=not isinstance(exc, TtsUnavailable))
            self._fail(f"answers cannot be spoken: {exc}", for_good=True)
            return False
        finally:
            self.loaded.set()
        log.info("the voice is ready after %.1f s", time.perf_counter() - started)
        with self._changed:
            if self._shown[0] == "loading":
                current = self._talk
                self._show("preparing" if current is not None and current.given + len(
                    current.waiting) else "idle", current)
        return True

    def _fail(self, message: str, *, for_good: bool = False) -> None:
        with self._changed:
            if for_good:
                self.problem = message
            if self._talk is not None:
                self._fade()
                self._end(self._talk, "error", message)
            else:
                self._show("idle", None, message=message)

    def _speak_next(self, talk: Talk) -> None:
        with self._changed:
            if talk is not self._talk or not talk.waiting:
                return
            piece = talk.waiting.popleft()
            talk.given += 1
            number, talk.computing = talk.given, True
        started = time.perf_counter()
        try:
            audio = self._audio(piece, talk)
        except Cancelled:
            talk.computing = False
            return
        except Exception as exc:  # noqa: BLE001
            log.exception("speaking failed")
            talk.computing = False
            self._fail(f"the answer could not be spoken: {exc}")
            return
        took = time.perf_counter() - started
        with self._changed:
            talk.computing, sink = False, self.sink
            if talk is not self._talk or sink is None or not audio.shape[0]:
                return
            talk.synthesis_s += took
            talk.audio_s += audio.shape[0] / sink.sample_rate
            start = sink.frames_played + sink.queued_frames
            talk.late += talk.first_sound_at is not None and sink.queued_frames == 0
            try:
                sink.write(AudioBuffer(audio, sink.sample_rate))
            except Exception as exc:  # noqa: BLE001 - the device is gone
                self._fail(str(exc), for_good=True)
                return
            if talk.first_sound_at is None:
                talk.first_sound_at = (time.monotonic() + self._output_latency()
                                       + self.tts.lead_ms / 1000.0)
            talk.spans.append((start, number))
            talk.last_frame = start + audio.shape[0]
            self._changed.notify_all()

    def _audio(self, piece: Piece, talk: Talk) -> np.ndarray:
        """A piece as the output wants it, with the pause behind it."""
        words, rate = spoken(piece.text), self.sink.sample_rate
        if not words:
            return np.zeros((0, 1), np.float32)
        key = (words, piece.after, talk.voice, talk.speed, rate)
        with self._changed:
            if (kept := self._cache.get(key)) is not None:
                self._cache.move_to_end(key)
                return kept
        x = resample(self._synthesizer.synthesize(words, voice=talk.voice, speed=talk.speed),
                     rate).samples
        peak = float(np.max(np.abs(x), initial=0.0))
        gain = min(db_to_gain(self.tts.gain_db), PEAK / max(peak, 1e-6))
        pause = {"sentence": self.tts.pause_ms, "clause": self.tts.clause_pause_ms}.get(
            piece.after, 0.0)
        silence = np.zeros((round(pause / 1000.0 / talk.speed * rate), 1), np.float32)
        out = np.concatenate([x * np.float32(gain), silence])
        with self._changed:
            self._cache[key] = out
            while sum(a.shape[0] for a in self._cache.values()) > CACHE_S * rate:
                self._cache.popitem(last=False)
        return out

    # --- the watcher's thread: what is being heard ---------------------------------------------

    def _watch(self) -> None:
        while True:
            with self._changed:
                while not self._closing and (self._talk is None or not (
                        self._talk.spans or self._talk.complete)):
                    self._changed.wait()
                if self._closing:
                    return
                self._look(self._talk)
            time.sleep(POLL_S)

    def _look(self, talk: Talk) -> None:
        """Called with the lock held."""
        sink = self.sink
        if sink is None:
            return
        if talk.spans and sink.stalled and sink.queued_frames > 0:
            self._fail(f"the output device {sink.device.name!r} stopped playing (unplugged?). To "
                       "hear answers again, stop and start the Assistant", for_good=True)
            return
        played, heard = sink.frames_played, None
        while talk.spans and talk.spans[0][0] <= played:
            heard = talk.spans.popleft()
        if heard is not None:
            talk.spans.appendleft(heard)  # the one being heard stays until the next begins
            if sink.queued_frames > 0:
                self._show("speaking", talk, heard[1])
        if talk.complete and not talk.waiting and not talk.computing and played >= talk.last_frame:
            self._end(talk, "done")
