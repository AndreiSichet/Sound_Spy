"""Pydantic models mirroring the core types, REST responses and the WebSocket envelope.

WebSocket message envelope (both directions)::

    {"type": "status" | "levels" | "waveform" | "spectrogram" | "detections" | "run"
             | "ptt" | "transcript" | "answer_start" | "answer_step" | "answer_delta"
             | "answer_done" | "answer_error" | "warning" | "error"
             | "set_target" | "set_bypass" | "set_method" | "set_gate"
             | "ptt_start" | "ptt_stop" | "ask" | "cancel" | "new_conversation"
             | "set_enhancement",
     "t": float,          # seconds since session start (0.0 when idle)
     "payload": {...}}

Server -> client payloads are the event models below without their ``t`` (it is in the
envelope). ``levels`` / ``waveform`` / ``spectrogram`` carry ``source``: ``"input"`` or
``"output"`` (step 06). ``detections`` carries a ``DetectionFrameModel`` (step 05:
``probabilities`` per class and the ``active`` classes, at the detector's hop rate);
``run`` carries a ``RunModel`` whenever an offline processing run
changes state (step 06). Client -> server: ``set_target`` with a ``TargetSpecModel`` payload,
``set_bypass`` with ``{"enabled": bool}``, ``set_method`` with ``{"method": "neural_tse" |
"mask_baseline"}`` (step 07; only while no session runs).

**Assistant (step 09).** Client -> server: ``ptt_start`` / ``ptt_stop`` (push-to-talk, empty
payload), ``ask`` with ``{"text": str}`` (a typed question), ``set_enhancement`` with
``{"enabled": bool}``. Server -> client: ``ptt`` (``{"state": "idle" | "listening" |
"transcribing", "pending": int, "message": str}``) and ``transcript`` (a recognised question,
``TurnModel``); neither is ever dropped.

**Answers (step 10).** After a ``transcript`` that is a question: ``answer_start`` (``{"turn_id",
"session_id", "model"}``), then ``answer_delta`` (``{"turn_id", "offset", "text"}``: the next piece;
``offset`` = characters sent before it) and at the end either ``answer_done`` (``{"turn_id",
"session_id", "answer"}``, ``AnswerModel``; also for a stopped answer, ``answer.interrupted``) or
``answer_error`` (the same with ``message``). None of them is ever dropped. Client -> server:
``cancel`` (stop the answer) and ``new_conversation`` (empty payloads).

**Tools (step 11).** Between ``answer_start`` and the text: ``answer_step`` (``{"turn_id", "step",
"sources"}``): what is being done ("Searching the web: ..."); the same ``step.id`` again replaces
the line. ``sources`` is filled as soon as they are known, so that the numbers in the text can be
links while it is being written. Client -> server: ``ptt_start``, ``ptt_stop`` and ``ask`` may carry
``web``: ``"auto"`` (default) | ``"on"`` (search) | ``"off"`` (do not search).

Step 12: ``tts`` {state, turn_id, sentence, message} says what the voice is doing; the page sends
``set_speech`` {enabled?, voice?, speed?}, ``speak`` {turn_id}, ``stop_speech`` and
``set_transcript`` {enabled, include_earlier}.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from soundspy.core import events as core_events
from soundspy.core.target import TargetSpec
from soundspy.engine.modes import Mode

MessageType = Literal[
    "status",
    "levels",
    "waveform",
    "spectrogram",
    "detections",
    "run",
    "ptt",
    "transcript",
    "answer_start",
    "answer_step",
    "answer_delta",
    "answer_done",
    "answer_error",
    "tts",
    "warning",
    "error",
    "set_target",
    "set_bypass",
    "set_method",
    "set_gate",
    "ptt_start",
    "ptt_stop",
    "ask",
    "cancel",
    "new_conversation",
    "set_enhancement",
    "set_speech",
    "speak",
    "stop_speech",
    "set_transcript",
]
MESSAGE_TYPES: tuple[str, ...] = MessageType.__args__  # type: ignore[attr-defined]
ASSISTANT_MESSAGE_TYPES: tuple[str, ...] = ("ptt_start", "ptt_stop", "ask", "cancel",
                                            "new_conversation", "set_enhancement",
                                            "set_speech", "speak", "stop_speech",
                                            "set_transcript")
CLIENT_MESSAGE_TYPES: tuple[str, ...] = ("set_target", "set_bypass", "set_method", "set_gate",
                                         *ASSISTANT_MESSAGE_TYPES)
# High-rate visual messages a slow client may lose (oldest first); everything else is kept.
DROPPABLE_TYPES: frozenset[str] = frozenset({"levels", "waveform", "spectrogram"})


class _FromCore(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# --- core mirrors -----------------------------------------------------------------------------


class TargetSpecModel(_FromCore):
    labels: list[str] = Field(default_factory=list)
    # None = the configured default (extraction.default_attenuation_db, 15 dB)
    attenuation_db: float | None = Field(default=None, ge=0.0)

    def to_core(self, default_attenuation_db: float = 30.0) -> TargetSpec:
        attenuation = (default_attenuation_db if self.attenuation_db is None
                       else self.attenuation_db)
        return TargetSpec(
            labels=frozenset(self.labels),
            attenuation_db=attenuation,
        )


class DetectionModel(_FromCore):
    label: str
    probability: float
    t_start: float
    t_end: float


class DetectionFrameModel(_FromCore):
    probabilities: dict[str, float]
    active: list[str]


class DetectorStatusModel(BaseModel):
    model: str
    device: str
    hop_s: float
    latency_ms: float | None = None
    skipped: int = 0


class DetectionTimelineModel(BaseModel):
    """Offline detection of a recording (``POST /api/recordings/{id}/detect``)."""

    duration_s: float
    hop_s: float
    window_s: float
    labels: list[str]
    times: list[float]
    probabilities: dict[str, list[float]]
    segments: list[DetectionModel]


Source = Literal["input", "output"]  # which side of the chain a visual frame observes


class LevelFrameModel(_FromCore):
    rms_dbfs: list[float]
    peak_dbfs: list[float]
    clipping: list[bool]
    source: Source = "input"


class WaveformFrameModel(_FromCore):
    mins: list[float]
    maxs: list[float]
    source: Source = "input"


class SpectrogramFrameModel(_FromCore):
    magnitudes_db: list[float]
    freq_max_hz: float
    freq_min_hz: float = 0.0
    source: Source = "input"


class ExtractionStatusModel(BaseModel):
    """The session's extractor (step 06)."""

    method: str
    latency_ms: float = 0.0  # its algorithmic delay (part of ``latency_ms`` of the status)
    gating: bool = False  # True when a detector tells it whether the selected sounds are present
    target_active: bool = False  # the selected sounds are currently considered present
    # neural extractor only (step 07)
    device: str | None = None
    model: str | None = None
    model_ms: float | None = None  # mean time of one model call (one per chunk)
    model_ms_p95: float | None = None
    compiled: bool | None = None  # the streaming step runs as a traced (TorchScript) module
    gate: bool | None = None  # the neural extractor's output gate is on (step 07b)
    gate_closed: float | None = None  # share of model steps with the gate mostly closed
    # hybrid extractor only (step 07c)
    route: str | None = None  # off | speech_enhancer | waveformer | cascade
    routes: list[str] | None = None  # the routes this session can use
    gate_state: str | None = None  # open | closed | off (the hybrid gate right now)
    gate_reopened: int | None = None  # times the gate reopened
    gate_kind: str | None = None  # speech_route (step 07d) | detector (step 07c): the gate in use
    speech_enhancer: dict[str, Any] | None = None  # model, device, latency_ms, model_ms(_p95)
    waveformer: dict[str, Any] | None = None  # the same for the Waveformer route
    performance_cores: bool | None = None  # the audio thread is kept on the fast CPU cores
    notes: list[str] | None = None  # routes that are missing, and why


class WarningModel(_FromCore):
    code: str
    message: str


class LlmStatusModel(BaseModel):
    """The language model of the running assistant session (step 10)."""

    # off: none configured; loading; ready; generating; the rest: why there are no answers
    state: Literal["off", "loading", "ready", "generating", "not_running", "missing", "timeout",
                   "failed"]
    message: str = ""  # for the user, when something is wrong
    model: str | None = None
    web_search: bool = False  # the web can be searched (step 11)
    remembered: int = 0  # earlier turns of the conversation the model still sees
    dropped: int = 0  # ... and those that no longer fit


class SpeechStatusModel(BaseModel):
    """Spoken answers (step 12)."""

    available: bool = False
    message: str = ""  # why not
    enabled: bool = False  # "Speak answers"
    voice: str = ""
    speed: float = 1.0
    state: Literal["idle", "loading", "preparing", "speaking"] = "idle"
    turn_id: str | None = None  # whose answer is being said
    sentence: int = 0


class VoiceModel(BaseModel):
    key: str
    title: str


class SpeechSettingsModel(BaseModel):
    """``GET /api/assistant/speech``: the choices; they also exist without a session."""

    available: bool
    message: str = ""
    enabled: bool = False
    voice: str = ""
    speed: float = 1.0
    voices: list[VoiceModel] = []
    speed_range: tuple[float, float] = (1.0, 1.0)


class TranscriptStatusModel(BaseModel):
    enabled: bool = False
    first: int = 1  # number of the first turn in it


class AssistantStatusModel(BaseModel):
    """The running assistant session (step 09)."""

    session_id: str
    state: Literal["idle", "listening", "transcribing"]
    turns: int = 0
    enhancement: bool = True  # the enhanced version of the next utterance is recognised
    attenuation_db: float = 0.0
    asr_model: str = ""
    asr_device: str | None = None
    llm: LlmStatusModel | None = None
    speech: SpeechStatusModel | None = None
    transcript: TranscriptStatusModel = TranscriptStatusModel()


class EngineStatusModel(_FromCore):
    state: Literal["idle", "warming", "running", "error"]
    mode: str | None = None
    device: str | None = None
    sample_rate: int | None = None
    channels: int | None = None
    message: str = ""
    source: str | None = None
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
    dropped_chunks: int = 0
    output_dropped: int = 0
    output_drained: int = 0
    detector: DetectorStatusModel | None = None
    bypass: bool = False
    extraction: ExtractionStatusModel | None = None
    extraction_method: str | None = None  # the method chosen for sessions
    extraction_gate: bool | None = None  # the neural output gate chosen for sessions
    warmup_s: float | None = None  # step 08: Start -> first processed chunk
    assistant: AssistantStatusModel | None = None  # step 09


class PushToTalkModel(_FromCore):
    state: Literal["idle", "listening", "transcribing"]
    pending: int = 0
    message: str = ""


class SegmentModel(BaseModel):
    start: float
    end: float
    text: str


class AsrResultModel(BaseModel):
    model: str = ""
    device: str = ""
    elapsed_s: float = 0.0  # recognition time
    wait_s: float | None = None  # release -> start of the recognition (post-roll, queue)
    latency_s: float | None = None  # release -> text
    duration_s: float = 0.0
    avg_logprob: float | None = None
    no_speech_prob: float = 0.0
    segments: list[SegmentModel] = []


class UtteranceModel(BaseModel):
    duration_s: float
    preroll_s: float = 0.0
    end: str = "released"  # released | max_length


class AnswerStagesModel(BaseModel):
    """Seconds before the model could answer (step 11); None = not done."""

    system_s: float | None = None  # reading this computer
    query_s: float | None = None  # writing the search query
    search_s: float | None = None
    read_s: float | None = None  # reading the pages


class AnswerTimingsModel(BaseModel):
    """Seconds. The first two count from handing the question to the model, ``question_to_...``
    from letting go of the button (or sending the text): what the user waits."""

    first_token_s: float | None = None
    total_s: float = 0.0
    tokens_per_s: float | None = None
    load_s: float = 0.0
    question_to_first_token_s: float | None = None
    question_to_done_s: float | None = None
    stages: AnswerStagesModel = AnswerStagesModel()


class AnswerTokensModel(BaseModel):
    prompt: int | None = None
    answer: int | None = None


class ToolCallModel(BaseModel):
    name: str
    arguments: dict[str, Any] = {}
    ok: bool = True
    result: str = ""
    seconds: float = 0.0
    display: str = ""  # one line for the page (step 11)
    error: str | None = None
    details: dict[str, Any] = {}


class RouteModel(BaseModel):
    """Who decided what to do for the answer (step 11, ``assistant/router.py``)."""

    by: Literal["user", "rule", "model"] = "model"
    rule: str | None = None
    web: Literal["auto", "on", "off"] = "auto"  # the user's choice
    planned: list[str] = []  # system | search
    used: list[str] = []


class SourceModel(BaseModel):
    number: int  # [1] in the text
    title: str
    url: str = ""  # empty: this computer
    domain: str = ""
    date: str | None = None
    cited: bool = False


class StepModel(BaseModel):
    id: str
    kind: str  # system | search | read | sources
    text: str = ""
    state: Literal["running", "done", "failed"] = "running"
    elapsed_s: float | None = None


class AnswerMemoryModel(BaseModel):
    remembered: int = 0
    dropped: int = 0


class AnswerModel(BaseModel):
    """The language model's answer to a turn (step 10)."""

    text: str = ""
    model: str = ""
    state: Literal["done", "interrupted", "error"] = "done"
    interrupted: bool = False
    error: str | None = None
    timings: AnswerTimingsModel = AnswerTimingsModel()
    tokens: AnswerTokensModel = AnswerTokensModel()
    cut_off: bool = False  # stopped at the maximum length
    tool_calls: list[ToolCallModel] = []
    route: RouteModel = RouteModel()  # step 11
    search_query: str | None = None  # what was sent to the search service
    sources: list[SourceModel] = []
    citations: Literal["model", "program", "none"] | None = None  # who wrote the numbers
    citation_added: bool = False  # the program wrote the source numbers (step 12)
    covered: bool | None = None  # whether the pages were about the question
    unfounded: list[str] = []  # figures no source contains; they were replaced
    memory: AnswerMemoryModel = AnswerMemoryModel()


class TurnModel(BaseModel):
    """One turn of an assistant session, as stored in ``turns.jsonl`` (step 09)."""

    id: str
    session_id: str
    index: int
    created: datetime
    input: Literal["speech", "text"]
    text: str
    rejected: str | None = None  # why the result is not a question (empty | no_speech | ...)
    error: str | None = None
    enhanced: bool | None = None  # which version was recognised (speech)
    utterance: UtteranceModel | None = None
    asr: AsrResultModel | None = None
    audio: dict[str, str] | None = None  # {"enhanced": file, "raw": file}; None = not stored
    answer: AnswerModel | None = None  # step 10; None = not (yet) answered
    spoken: bool = False  # step 12
    speech: dict[str, Any] | None = None  # voice, speed, times (tts/speech.py)


class AnswerStartModel(_FromCore):
    turn_id: str
    session_id: str
    model: str


class AnswerStepModel(_FromCore):
    turn_id: str
    step: StepModel
    sources: list[SourceModel] = []


class AnswerDeltaModel(_FromCore):
    turn_id: str
    offset: int
    text: str


class AnswerDoneModel(_FromCore):
    turn_id: str
    session_id: str
    answer: AnswerModel


class AnswerErrorModel(AnswerDoneModel):
    message: str


class TtsModel(_FromCore):
    state: Literal["idle", "loading", "preparing", "speaking"]
    turn_id: str | None = None
    sentence: int = 0
    message: str = ""


class AssistantSessionModel(BaseModel):
    id: str
    created: datetime
    turns: int
    questions: int = 0  # turns that were understood
    transcript: bool = False  # transcript mode was on

    @field_validator("created")
    @classmethod
    def _assume_utc(cls, value: datetime) -> datetime:
        return value if value.tzinfo else value.replace(tzinfo=UTC)  # from the index


class AssistantSessionDetail(AssistantSessionModel):
    info: dict[str, Any] = {}
    items: list[TurnModel]


WebMode = Literal["auto", "on", "off"]


class AskRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    web: WebMode = "auto"


class PttStartRequest(BaseModel):
    web: WebMode = "auto"


class PttStopRequest(BaseModel):
    web: WebMode | None = None  # None = as at the start


class EnhancementRequest(BaseModel):
    enabled: bool


class SpeechRequest(BaseModel):
    """Only what is to be changed."""

    enabled: bool | None = None
    voice: str | None = None
    speed: float | None = None


class SpeakRequest(BaseModel):
    turn_id: str


class TranscriptRequest(BaseModel):
    enabled: bool
    include_earlier: bool = True


class ErrorPayload(BaseModel):
    message: str


# --- WebSocket envelope ------------------------------------------------------------------------


class WsMessage(BaseModel):
    type: MessageType
    t: float = 0.0
    payload: dict[str, Any] = Field(default_factory=dict)


def status_message(status: core_events.EngineStatus) -> WsMessage:
    payload = EngineStatusModel.model_validate(status).model_dump()
    return WsMessage(type="status", t=status.t, payload=payload)


def error_message(message: str, t: float = 0.0) -> WsMessage:
    return WsMessage(type="error", t=t, payload=ErrorPayload(message=message).model_dump())


_EVENT_MESSAGES: dict[type, tuple[str, type[BaseModel]]] = {
    core_events.LevelFrame: ("levels", LevelFrameModel),
    core_events.WaveformFrame: ("waveform", WaveformFrameModel),
    core_events.SpectrogramFrame: ("spectrogram", SpectrogramFrameModel),
    core_events.WarningEvent: ("warning", WarningModel),
    core_events.EngineStatus: ("status", EngineStatusModel),
    core_events.DetectionFrame: ("detections", DetectionFrameModel),
    core_events.PushToTalkEvent: ("ptt", PushToTalkModel),
    core_events.AnswerStartEvent: ("answer_start", AnswerStartModel),
    core_events.AnswerStepEvent: ("answer_step", AnswerStepModel),
    core_events.AnswerDeltaEvent: ("answer_delta", AnswerDeltaModel),
    core_events.AnswerDoneEvent: ("answer_done", AnswerDoneModel),
    core_events.AnswerErrorEvent: ("answer_error", AnswerErrorModel),
    core_events.TtsEvent: ("tts", TtsModel),
}


def event_message(event: core_events.Event) -> WsMessage:
    """Wrap a core event in the WebSocket envelope."""
    if isinstance(event, core_events.Detection):
        payload = {"items": [DetectionModel.model_validate(event).model_dump()]}
        return WsMessage(type="detections", t=event.t, payload=payload)
    if isinstance(event, core_events.TranscriptEvent):
        payload = TurnModel.model_validate(event.turn).model_dump(mode="json")
        return WsMessage(type="transcript", t=event.t, payload=payload)
    try:
        msg_type, model = _EVENT_MESSAGES[type(event)]
    except KeyError:
        raise TypeError(f"no WebSocket message for {type(event).__name__}") from None
    return WsMessage(type=msg_type, t=event.t, payload=model.model_validate(event).model_dump())


# --- session requests --------------------------------------------------------------------------


class SourceRequest(BaseModel):
    type: Literal["mic", "file"] = "mic"
    path: str | None = None  # file: relative to the project root
    loop: bool = True


SessionMethod = Literal["hybrid", "neural_tse", "mask_baseline", "passthrough"]
RunMethod = Literal["hybrid", "neural_tse", "mask_baseline"]


class SessionStartRequest(BaseModel):
    mode: str = "semantic"
    source: SourceRequest = Field(default_factory=SourceRequest)
    monitor: bool = False
    method: SessionMethod | None = None  # None = the chosen one (PUT /api/session/method)
    gate: bool | None = None  # None = the chosen one (PUT /api/session/gate)


class MethodRequest(BaseModel):
    method: SessionMethod


class MonitorRequest(BaseModel):
    enabled: bool
    gain_db: float = Field(default=0.0, ge=-40.0, le=12.0)
    muted: bool = False


class RecordStartRequest(BaseModel):
    label: str | None = Field(default=None, max_length=60)
    notes: str = Field(default="", max_length=2000)


class GateRequest(BaseModel):
    enabled: bool


class BypassRequest(BaseModel):
    enabled: bool


class ProcessRequest(BaseModel):
    """``POST /api/recordings/{id}/process``: extract ``labels`` from the recording."""

    labels: list[str] = Field(min_length=1)
    # None = extraction.default_attenuation_db
    attenuation_db: float | None = Field(default=None, ge=0.0, le=60.0)
    method: RunMethod | None = None  # None = the default method that can run
    gate: bool | None = None  # hybrid / neural; None = the method's own default (step 07c)


# --- REST --------------------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str


class CheckModel(BaseModel):
    """One line of the health check (step 13, ``soundspy/doctor.py``)."""

    id: str
    title: str
    state: Literal["ok", "warning", "error"]
    text: str
    fix: list[str] = []


class SystemCheckResponse(BaseModel):
    state: Literal["ok", "warning", "error"]  # the worst of them
    checked: str  # when
    files_verified: bool  # whether the model files' contents were compared with their SHA-256
    checks: list[CheckModel]


class Component(BaseModel):
    name: str
    purpose: str
    license: str
    version: str | None = None
    url: str | None = None


class AboutResponse(BaseModel):
    """The About panel (step 13)."""

    version: str
    repository: str
    docs: list[str]
    models: list[Component]
    adapted: list[Component]
    programs: list[Component]
    python: list[Component]
    page: list[Component]


class MeasuredMode(BaseModel):
    title: str
    median_ms: float | None = None
    min_ms: float | None = None
    max_ms: float | None = None
    found: int = 0
    route: str | None = None


class MeasuredLatencyResponse(BaseModel):
    """Step 08: the latest ``soundspy measure-latency`` run (``modes`` empty when none)."""

    time: str | None = None
    input: str | None = None  # the devices the measurement used
    output: str | None = None
    modes: dict[str, MeasuredMode] = {}
    settings: dict[str, Any] | None = None


class PreloadStep(BaseModel):
    name: str
    seconds: float | None = None
    error: str | None = None


class ModelsResponse(BaseModel):
    """Step 08: the models preloaded at server start, and what the process uses now."""

    state: Literal["off", "idle", "loading", "ready", "error"]
    mode: str | None = None  # whose models are in memory (step 09: one mode at a time)
    current: str | None = None  # the model being loaded
    done: int = 0
    total: int = 0
    seconds: float | None = None  # preloading took this long
    steps: list[PreloadStep] = []
    memory: dict[str, float | None] | None = None  # RAM / graphics card after preloading
    resources: dict[str, float | None]  # RAM / graphics card now


class ClassInfo(BaseModel):
    """A selectable class as the UI sees it. AudioSet names are dataset-only and not exposed."""

    name: str  # internal ID, used in TargetSpec.labels
    display_name: str
    description: str


class ModeInfo(BaseModel):
    mode: Mode
    available: bool
    reason: str | None = None


class MethodInfo(BaseModel):
    """An extraction method the page can offer."""

    name: str  # hybrid | neural_tse | mask_baseline
    display_name: str
    available: bool
    reason: str | None = None  # why not, when unavailable


class ConfigResponse(BaseModel):
    classes: list[ClassInfo]
    modes: list[ModeInfo]
    device_profile: str
    extraction_methods: list[MethodInfo] = Field(default_factory=list)
    default_method: str = "mask_baseline"  # what a session uses when nothing was chosen
    default_gate: bool = True  # whether the default method's gate is on when nothing was chosen
    # step 07c: each method's own gate default (hybrid: its hybrid gate; neural_tse: the
    # output gate of step 07b)
    default_gates: dict[str, bool] = Field(default_factory=dict)
    default_attenuation_db: float = 15.0
    assistant_enhancement: bool = True  # step 09: what assistant sessions start with
    assistant_max_s: float = 30.0  # the longest question


class AudioDeviceModel(BaseModel):
    index: int
    name: str
    hostapi: str
    max_channels: int
    default_samplerate: int
    is_default: bool


class ResolvedInputModel(BaseModel):
    index: int
    name: str
    hostapi: str
    channels_used: list[int]
    sample_rate: int


class DevicesResponse(BaseModel):
    active_profile: str
    resolved_input: ResolvedInputModel | None
    error: str | None = None
    inputs: list[AudioDeviceModel]
    outputs: list[AudioDeviceModel]
    # step 08: the output sessions play on, and the user's setting behind it
    selected_output: AudioDeviceModel | None = None
    output_error: str | None = None
    output_setting: int | str | None = None


class UserSettingsModel(BaseModel):
    """Step 08: ``data/user_settings.json``."""

    output_device: int | str | None = None


class OutputDeviceRequest(BaseModel):
    device: int | str | None = None  # null = the system default


class RecordingModel(_FromCore):
    id: int
    created_at: datetime
    path: str  # relative to the project root when inside it
    duration_s: float
    sample_rate: int
    channels: int
    device: str
    profile: str
    label: str | None
    notes: str
    missing: bool = False  # the sidecar is there but the WAV is gone

    @field_validator("created_at")
    @classmethod
    def _assume_utc(cls, value: datetime) -> datetime:
        # SQLite returns naive datetimes; the index stores UTC (see services/recordings.py).
        return value if value.tzinfo else value.replace(tzinfo=UTC)


class RunModel(_FromCore):
    """One offline processing run (index entry of ``outputs/processed/<run_id>.json``)."""

    run_id: str
    created_at: datetime
    recording_id: int | None
    recording_path: str
    labels: list[str]
    attenuation_db: float
    method: str
    activity_mode: str = ""
    status: Literal["pending", "running", "done", "failed"]
    error: str | None = None
    output_path: str | None = None  # relative to the project root; set when done
    duration_s: float | None = None
    processing_seconds: float | None = None
    info: dict[str, Any] = Field(default_factory=dict)

    @field_validator("created_at")
    @classmethod
    def _assume_utc(cls, value: datetime) -> datetime:
        return value if value.tzinfo else value.replace(tzinfo=UTC)
