"""The interface of every voice (step 12): text in, audio out. Another engine = another subclass."""

from __future__ import annotations

from abc import ABC, abstractmethod

from soundspy.core.audio import AudioBuffer


class TtsUnavailable(RuntimeError):
    """There is no voice (not installed, not downloaded). Message for the user."""


class Cancelled(RuntimeError):
    """``Synthesizer.cancel`` was called."""


class Synthesizer(ABC):
    name: str
    sample_rate: int

    def start(self) -> None:  # noqa: B027 - an engine without anything to warm up
        """Compute something short: the first call of most engines is slower."""

    def cancel(self) -> None:  # noqa: B027 - an engine that cannot be interrupted
        """Make a running ``synthesize`` in another thread end soon, with :class:`Cancelled`."""

    @abstractmethod
    def synthesize(self, text: str, *, voice: str | None = None, speed: float = 1.0
                   ) -> AudioBuffer:
        """One sentence or a part of one, already in words (``normalize.spoken``), as audio with
        one channel and without silence around it. Empty audio when there is nothing to say."""
