"""``UtteranceRecorder``: what was said while push-to-talk was held (step 09).

A ``SideProcessor`` at the end of the assistant's chain. It sees every **enhanced** chunk and,
through ``raw``, the same moment **unprocessed** (the chain's delay-matched dry signal), so both
versions of an utterance cover exactly the same samples: the page can switch between them and
the evaluation can compare them::

                 press                        release
                   │                             │
    ───────────────┼─────────────────────────────┼──────────────►  time
        │◄pre-roll►│◄──────── held ─────────────►│◄post-roll►│
        └──────────────────── utterance ─────────────────────┘

* **Pre-roll.** People start talking as they press. The last ``preroll_ms`` before the press are
  always kept in a ring buffer and put in front, so the first syllable survives.
* **Post-roll.** The recording goes on for ``postroll_ms`` after the release: people let go
  during the last word, and the sound itself arrives late (sound card, one chunk, 40 ms of
  enhancement).
* **Maximum length.** Held longer than ``max_utterance_s``, the utterance ends by itself
  (``end = "max_length"``).
* **Pressing again** during the post-roll ends that utterance at once and starts the next one.
* **The assistant's own voice (step 12).** While an answer is spoken the microphone hears it.
  ``deaf()`` says so for every chunk: it is not kept for the pre-roll, and a question that is
  already being recorded (the button stops the speech, but its sound is still on the way through
  the air, the sound cards and the enhancement) has silence in its place.

``press`` and ``release`` may be called from any thread; they take effect at the next chunk
(20 ms). ``on_utterance`` is called on the audio thread: it must only hand the utterance on.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from soundspy.config import AssistantConfig
from soundspy.core.audio import AudioBuffer
from soundspy.core.events import Event
from soundspy.engine.processor import SideProcessor


@dataclass(frozen=True)
class Utterance:
    enhanced: AudioBuffer
    raw: AudioBuffer  # the same samples without the enhancement
    end: str  # "released" | "max_length"
    released_at: float  # time.monotonic() of the release (or of the automatic stop)
    preroll_s: float = 0.0  # how much of it is from before the press

    @property
    def duration_s(self) -> float:
        return self.enhanced.num_frames / self.enhanced.sample_rate


class UtteranceRecorder(SideProcessor):
    def __init__(self, config: AssistantConfig, on_utterance: Callable[[Utterance], None],
                 on_change: Callable[[], None] | None = None) -> None:
        """``on_change``: called whenever :attr:`held` changed by itself (maximum length)."""
        self.config = config
        self.raw: Callable[[], AudioBuffer | None] = lambda: None  # set by the chain factory
        self.deaf: Callable[[], bool] = lambda: False  # set by the session: the voice is audible
        self._on_utterance = on_utterance
        self._on_change = on_change or (lambda: None)
        self._lock = threading.Lock()
        self._requests: deque[tuple[str, float]] = deque()
        self._held = False  # as asked for by press / release (any thread)
        self._clear()

    def _clear(self) -> None:
        self._ring: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self._ring_frames = 0
        self._parts: list[tuple[np.ndarray, np.ndarray]] = []
        self._recording = False
        self._releasing = False  # in the post-roll
        self._released_at = 0.0
        self._frames = 0  # since the press
        self._pre_frames = 0
        self._left = 0  # post-roll samples still to come

    # --- any thread ----------------------------------------------------------------------------

    @property
    def held(self) -> bool:
        return self._held

    def press(self) -> bool:
        """Start an utterance; False if the button already is down."""
        with self._lock:
            if self._held:
                return False
            self._held = True
            self._requests.append(("press", time.monotonic()))
        return True

    def release(self) -> bool:
        with self._lock:
            if not self._held:
                return False
            self._held = False
            self._requests.append(("release", time.monotonic()))
        return True

    # --- audio thread --------------------------------------------------------------------------

    def configure(self, sample_rate: int, num_channels: int) -> None:
        super().configure(sample_rate, num_channels)
        ms = sample_rate / 1000.0
        self._pre = int(round(self.config.preroll_ms * ms))
        self._post = int(round(self.config.postroll_ms * ms))
        self._max = int(round(self.config.max_utterance_s * sample_rate))
        self._clear()

    def reset(self) -> None:
        self._clear()

    def observe(self, chunk: AudioBuffer) -> list[Event]:
        raw = self.raw()
        enhanced = chunk.samples
        plain = raw.samples if raw is not None else enhanced
        if plain.shape != enhanced.shape:
            raise ValueError(f"raw {plain.shape} and enhanced {enhanced.shape} chunks differ")
        deaf = self.deaf()
        if deaf:
            enhanced, plain = np.zeros_like(enhanced), np.zeros_like(plain)
            self._ring.clear()
            self._ring_frames = 0
        with self._lock:
            requests, self._requests = self._requests, deque()
        for kind, at in requests:
            if kind == "press":
                if self._recording:  # pressed again during the post-roll
                    self._finish("released")
                self._begin()
            elif self._recording and not self._releasing:
                self._releasing, self._left, self._released_at = True, self._post, at
        if self._recording:
            self._parts.append((enhanced.copy(), plain.copy()))
            n = chunk.num_frames
            self._frames += n
            if self._releasing:
                self._left -= n
                if self._left <= 0:
                    self._finish("released")
            elif self._frames >= self._max:
                with self._lock:
                    self._held = False
                self._released_at = time.monotonic()
                self._finish("max_length")
                self._on_change()
        if not deaf:
            self._remember(enhanced, plain)
        return []

    def _remember(self, enhanced: np.ndarray, plain: np.ndarray) -> None:
        self._ring.append((enhanced.copy(), plain.copy()))
        self._ring_frames += enhanced.shape[0]
        while self._ring and self._ring_frames - self._ring[0][0].shape[0] >= self._pre:
            self._ring_frames -= self._ring.popleft()[0].shape[0]

    def _begin(self) -> None:
        self._parts = []
        self._pre_frames = min(self._pre, self._ring_frames)
        if self._pre_frames:
            e = np.concatenate([p[0] for p in self._ring])
            r = np.concatenate([p[1] for p in self._ring])
            self._parts.append((e[-self._pre_frames:], r[-self._pre_frames:]))
        self._recording, self._releasing, self._frames = True, False, 0

    def _finish(self, end: str) -> None:
        parts, self._parts = self._parts, []
        self._recording = self._releasing = False
        rate = int(self.sample_rate or 0)
        utterance = Utterance(
            AudioBuffer(np.concatenate([p[0] for p in parts]), rate),
            AudioBuffer(np.concatenate([p[1] for p in parts]), rate),
            end, self._released_at, self._pre_frames / rate)
        self._on_utterance(utterance)
