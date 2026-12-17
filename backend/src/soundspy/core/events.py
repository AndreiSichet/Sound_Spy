"""Events emitted by side processors and the engine.

The visual frames (``LevelFrame``, ``WaveformFrame``, ``SpectrogramFrame``) carry ``source``:
``"input"`` for what the microphone heard, ``"output"`` for the chain's output (step 06).

Every event carries ``t``: seconds since the session started (0.0 when no session is running).
Events are plain dataclasses; the API layer converts them to Pydantic models and wraps them in
the WebSocket message envelope.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

EngineState = Literal["idle", "warming", "running", "error"]  # warming: step 08


@dataclass(frozen=True)
class Event:
    """Base class of all events."""

    t: float


@dataclass(frozen=True)
class Detection(Event):
    """A class detected in the time span [t_start, t_end] (seconds since session start)."""

    label: str
    probability: float
    t_start: float
    t_end: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError(f"probability must be in [0, 1], got {self.probability}")
        if self.t_end < self.t_start:
            raise ValueError("t_end must be >= t_start")


@dataclass(frozen=True)
class DetectionFrame(Event):
    """Live detection at time ``t`` (end of the analysed window, seconds since session start).

    ``probabilities``: smoothed probability per class (every class of the ``LabelSet``);
    ``active``: the classes currently switched on (threshold + hysteresis), in class order.
    """

    probabilities: dict[str, float]
    active: list[str]

    def __post_init__(self) -> None:
        for label, p in self.probabilities.items():
            if not 0.0 <= p <= 1.0:
                raise ValueError(f"probability of {label!r} must be in [0, 1], got {p}")
        unknown = [a for a in self.active if a not in self.probabilities]
        if unknown:
            raise ValueError(f"active labels without a probability: {unknown}")


@dataclass(frozen=True)
class LevelFrame(Event):
    """Per-channel levels over one analysis interval."""

    rms_dbfs: list[float]
    peak_dbfs: list[float]
    clipping: list[bool]
    source: str = "input"  # "input" (what the microphone heard) | "output" (after the chain)


@dataclass(frozen=True)
class WaveformFrame(Event):
    """Min/max envelope of the mono mix over one interval (``waveform_points`` pairs)."""

    mins: list[float]
    maxs: list[float]
    source: str = "input"


@dataclass(frozen=True)
class SpectrogramFrame(Event):
    """One spectrogram column: mel-band magnitudes in dB between ``freq_min_hz`` and
    ``freq_max_hz`` (bands equally spaced on the mel scale, lowest first)."""

    magnitudes_db: list[float]
    freq_max_hz: float
    freq_min_hz: float = 0.0
    source: str = "input"


@dataclass(frozen=True)
class WarningEvent(Event):
    """Something the user should know that is not a failure (e.g. processing too slow).

    Named ``WarningEvent`` rather than ``Warning`` so it does not shadow Python's built-in."""

    code: str
    message: str


@dataclass(frozen=True)
class PushToTalkEvent(Event):
    """The assistant's button and queue changed (step 09).

    ``state``: ``listening`` while the button is held, ``transcribing`` while an utterance is
    being finished, waiting or recognised, else ``idle``. ``pending``: utterances waiting or
    being recognised. ``message``: for the user (e.g. the maximum length was reached)."""

    state: str
    pending: int = 0
    message: str = ""


@dataclass(frozen=True)
class TranscriptEvent(Event):
    """A finished turn of the assistant: the stored record (``assistant/session.py``)."""

    turn: dict[str, Any]


@dataclass(frozen=True)
class AnswerStartEvent(Event):
    """The language model was given a question (step 10); its first word is still to come."""

    turn_id: str
    session_id: str
    model: str


@dataclass(frozen=True)
class AnswerStepEvent(Event):
    """What is being done for an answer (step 11): ``step`` = {id, kind, text, state, elapsed_s}
    of ``assistant/tools/base.py``; the same id again replaces the line. ``sources``: as soon as
    they are known (then ``kind`` is "sources")."""

    turn_id: str
    step: dict[str, Any]
    sources: list[dict[str, Any]]


@dataclass(frozen=True)
class AnswerDeltaEvent(Event):
    """The next piece of an answer. ``offset``: characters sent before it, so that a page that
    joined in the middle notices that it misses the beginning."""

    turn_id: str
    offset: int
    text: str


@dataclass(frozen=True)
class AnswerDoneEvent(Event):
    """The answer is complete or was stopped: the stored record (``assistant/agent.py``)."""

    turn_id: str
    session_id: str
    answer: dict[str, Any]


@dataclass(frozen=True)
class AnswerErrorEvent(Event):
    """There is no (complete) answer. ``message`` is for the user."""

    turn_id: str
    session_id: str
    message: str
    answer: dict[str, Any]


@dataclass(frozen=True)
class TtsEvent(Event):
    """The voice (step 12). ``state``: ``loading`` (the model), ``preparing`` (the first sentence is
    being computed), ``speaking`` (``sentence``: the number of the one being heard, from 1) or
    ``idle``. ``turn_id``: whose answer. ``message``: why nothing is heard, for the user."""

    state: str
    turn_id: str | None = None
    sentence: int = 0
    message: str = ""


@dataclass(frozen=True)
class EngineStatus(Event):
    """State of the engine/session."""

    state: EngineState
    mode: str | None = None
    device: str | None = None
    sample_rate: int | None = None
    channels: int | None = None
    message: str = ""
    source: str | None = None  # "mic" | "file"
    output_device: str | None = None
    monitoring: bool = False
    muted: bool = False
    gain_db: float = 0.0
    recording: bool = False
    recording_seconds: float = 0.0
    latency_ms: float | None = None
    chunk_ms: float | None = None
    chunks_processed: int = 0
    proc_ms_mean: float | None = None
    proc_ms_p95: float | None = None
    rtf_p95: float | None = None
    input_overflows: int = 0
    output_underruns: int = 0
    dropped_chunks: int = 0  # input queue (consumer too slow)
    output_dropped: int = 0  # output queue (clock drift / bursts)
    output_drained: int = 0  # times the output queue was emptied back to its cushion (07b)
    # {model, device, hop_s, latency_ms, skipped} while a detector runs, else None (step 05)
    detector: dict[str, Any] | None = None
    # step 06: the speaker gets the unprocessed (delay-matched) signal instead of the output
    bypass: bool = False
    # {method, latency_ms, gating, target_active} of the chain's extractor, else None (step 06);
    # the neural extractor adds {device, model, model_ms, model_ms_p95} (step 07)
    extraction: dict[str, Any] | None = None
    # the method chosen for sessions (the next one, when idle); `extraction.method` is what the
    # running session really uses, which differs after a fallback (step 07)
    extraction_method: str | None = None
    extraction_gate: bool | None = None  # the neural output gate chosen for sessions (07b)
    # step 08: seconds from Start to the first processed chunk (models loaded and warm); while
    # warming, `message` says what is being prepared
    warmup_s: float | None = None
    # step 09: the assistant's session (id, push-to-talk state, recognition model; step 10: the
    # language model's state), else None
    assistant: dict[str, Any] | None = None
