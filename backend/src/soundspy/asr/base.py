"""What speech recognition is for the rest of Sound Spy: ``Transcriber`` and ``Transcript``.

A ``Transcriber`` turns one utterance (an ``AudioBuffer``, one channel, any rate) into a
``Transcript``. It is **not** a ``Processor``: it works on a finished utterance, on its own
thread (``assistant/worker.py``), never on the audio thread.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

from soundspy.core.audio import AudioBuffer


class AsrUnavailable(RuntimeError):
    """Speech recognition cannot run (package or model missing). Message for the user."""


@dataclass(frozen=True)
class Segment:
    start: float  # seconds from the start of the utterance
    end: float
    text: str


@dataclass(frozen=True)
class Transcript:
    """The recognised text and how sure the model is.

    ``avg_logprob``: mean log probability of the words' tokens (0 = certain; below about -1 =
    guessing). ``no_speech_prob``: the model's own estimate that there was no speech at all.
    Both are means over the segments, weighted by their length; with no segment (nothing
    recognised) ``avg_logprob`` is ``None`` and ``no_speech_prob`` 1.
    """

    text: str
    segments: tuple[Segment, ...] = field(default_factory=tuple)
    avg_logprob: float | None = None
    no_speech_prob: float = 1.0
    duration_s: float = 0.0  # of the utterance
    model: str = ""
    device: str = ""
    elapsed_s: float = 0.0  # recognition time

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["segments"] = [asdict(s) for s in self.segments]
        return out


class Transcriber(ABC):
    name: str = ""
    device: str = ""

    def start(self) -> None:  # noqa: B027 - optional hook
        """Warm up (the first call of a model is slow); called before the first utterance."""

    @abstractmethod
    def transcribe(self, audio: AudioBuffer) -> Transcript: ...
