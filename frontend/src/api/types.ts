// TypeScript mirrors of the backend schemas (backend/src/soundspy/api/schemas.py).
// Hand-written for now; `npm run gen:api` will generate them from /openapi.json later.

/** 'semantic' = the Sound Focus tab, 'assistant' = the voice assistant (step 09). */
export type Mode = 'semantic' | 'assistant'

// Step 13: the health check (`soundspy doctor`) and the About panel.
export type CheckState = 'ok' | 'warning' | 'error'

export interface Check {
  id: string
  title: string
  state: CheckState
  text: string
  /** What to do, one step or command per line. */
  fix: string[]
}

export interface SystemCheck {
  state: CheckState
  checked: string
  files_verified: boolean
  checks: Check[]
}

export interface Component {
  name: string
  purpose: string
  license: string
  version: string | null
  url: string | null
}

export interface About {
  version: string
  repository: string
  docs: string[]
  models: Component[]
  adapted: Component[]
  programs: Component[]
  python: Component[]
  page: Component[]
}

export interface HealthResponse {
  status: 'ok'
  version: string
}

export interface ClassInfo {
  /** Internal ID (used in TargetSpec.labels); never shown to users. */
  name: string
  /** What the UI shows on toggle buttons. */
  display_name: string
  /** Tooltip text. */
  description: string
}

export interface ModeInfo {
  mode: Mode
  available: boolean
  reason: string | null
}

/** How the selected sounds are extracted (step 07; hybrid: step 07c). */
export type ExtractionMethod = 'hybrid' | 'neural_tse' | 'mask_baseline'

export interface MethodInfo {
  name: ExtractionMethod
  /** What the selector shows ("Neural", "Baseline"). */
  display_name: string
  available: boolean
  /** Why not, when unavailable (e.g. the model is not trained yet). */
  reason: string | null
}

export interface ConfigResponse {
  classes: ClassInfo[]
  modes: ModeInfo[]
  device_profile: string
  /** Step 07. Optional so that an older backend still works. */
  extraction_methods?: MethodInfo[]
  /** The method a session uses unless another is chosen. */
  default_method?: string
  /** Where the attenuation slider starts (live default: 15 dB). */
  default_attenuation_db?: number
  /** Step 07b: whether the default method's gate is on unless switched off. */
  default_gate?: boolean
  /** Step 07c: each method's own gate default (hybrid: on; neural: off). */
  default_gates?: Record<string, boolean>
  /** Step 09: whether assistant sessions recognise the enhanced voice unless switched. */
  assistant_enhancement?: boolean
  /** The longest question, in seconds (the recording stops by itself). */
  assistant_max_s?: number
}

export interface TargetSpec {
  labels: string[]
  attenuation_db: number
}

// --- WebSocket payloads (event fields without `t`, which lives in the envelope) ---

export type EngineState = 'idle' | 'warming' | 'running' | 'error'

export interface EngineStatus {
  /** Step 08: 'warming' = the session is preparing its models; audio flows once 'running'. */
  state: EngineState
  mode: string | null
  device: string | null
  sample_rate: number | null
  channels: number | null
  message: string
  source?: string | null
  output_device?: string | null
  monitoring?: boolean
  muted?: boolean
  gain_db?: number
  recording?: boolean
  recording_seconds?: number
  latency_ms?: number | null
  chunk_ms?: number | null
  chunks_processed?: number
  proc_ms_mean?: number | null
  proc_ms_p95?: number | null
  rtf_p95?: number | null
  input_overflows?: number
  output_underruns?: number
  dropped_chunks?: number
  output_dropped?: number
  output_drained?: number
  /** Present while a detection model runs in the session (step 05). */
  detector?: DetectorStatus | null
  /** The speakers get the unprocessed (delay-matched) signal instead of the output (step 06). */
  bypass?: boolean
  /** The session's extractor (step 06): what is really running. */
  extraction?: ExtractionStatus | null
  /** The method chosen for sessions (step 07); `extraction.method` can differ after a
   *  fallback (no neural model -> baseline). */
  extraction_method?: string | null
  /** The gate chosen for sessions: the hybrid gate or the neural output gate (07b / 07c). */
  extraction_gate?: boolean | null
  /** Step 08: seconds from Start to the first processed chunk. */
  warmup_s?: number | null
  /** Step 09: present while an assistant session is active. */
  assistant?: AssistantStatus | null
}

export type PushToTalkState = 'idle' | 'listening' | 'transcribing'

export interface AssistantStatus {
  session_id: string
  state: PushToTalkState
  turns: number
  /** The enhanced version of the next utterance is recognised (else the raw one). */
  enhancement: boolean
  attenuation_db: number
  asr_model: string
  asr_device: string | null
  /** Step 10: the language model; null / missing: none is configured. */
  llm?: LlmStatus | null
  /** Step 12: spoken answers; null / missing: no voice is configured. */
  speech?: (SpeechChoice & SpeechActivity) | null
  transcript?: TranscriptStatus
}

/** Step 12: what the user chose for spoken answers. */
export interface SpeechChoice {
  /** The voice is installed and a speaker was found. */
  available: boolean
  /** Why not. */
  message: string
  /** "Speak answers". */
  enabled: boolean
  voice: string
  speed: number
}

/** What the voice is doing. `preparing`: the first sentence is being computed. */
export interface SpeechActivity {
  state: 'idle' | 'loading' | 'preparing' | 'speaking'
  /** Whose answer is being said. */
  turn_id: string | null
  /** The sentence being heard, counted from 1. */
  sentence: number
}

/** `GET /api/assistant/speech`: the choices, also without a session. */
export interface SpeechSettings extends SpeechChoice {
  voices: { key: string; title: string }[]
  speed_range: [number, number]
}

/** Only what is to be changed. */
export type SpeechPatch = Partial<Pick<SpeechChoice, 'enabled' | 'voice' | 'speed'>>

export interface TranscriptStatus {
  enabled: boolean
  /** The number of the first question in it. */
  first: number
}

/** WebSocket `tts`; `message`: why the answer is only text. */
export interface TtsMessage extends SpeechActivity {
  message: string
}

export interface LlmStatus {
  state:
    | 'off'
    | 'loading'
    | 'ready'
    | 'generating'
    | 'not_running'
    | 'missing'
    | 'timeout'
    | 'failed'
  /** What is wrong and what to do; empty when all is well. */
  message: string
  model: string | null
  /** Step 11: the web can be searched, so the page offers the choice. */
  web_search?: boolean
  /** Earlier questions of this conversation the model still sees / no longer sees. */
  remembered: number
  dropped: number
}

/** WebSocket `ptt`: the button and the recognition queue changed. */
export interface PushToTalk {
  state: PushToTalkState
  pending: number
  message: string
}

/** One turn of the conversation (WebSocket `transcript`; stored by the backend). */
export interface Turn {
  id: string
  session_id: string
  index: number
  created: string
  input: 'speech' | 'text'
  text: string
  /** Why the result is not a question (empty | no_speech | noise_phrase | repeated); null = fine. */
  rejected: string | null
  error: string | null
  /** Which version was recognised (speech only). */
  enhanced: boolean | null
  utterance: { duration_s: number; preroll_s: number; end: string } | null
  asr: {
    model: string
    device: string
    elapsed_s: number
    wait_s: number | null
    /** From letting go of the button to the text. */
    latency_s: number | null
    duration_s: number
    avg_logprob: number | null
    no_speech_prob: number
  } | null
  /** File names when the audio was stored; null otherwise. */
  audio: Record<string, string> | null
  /** Step 10; null while it is being written, and for what was not a question. */
  answer?: Answer | null
  /** Step 12: (a part of) the answer was said. */
  spoken?: boolean
}

/** The language model's answer to a turn (step 10). */
export interface Answer {
  text: string
  model: string
  /** interrupted: stopped by the user; `text` is what was written until then. */
  state: 'done' | 'interrupted' | 'error'
  interrupted: boolean
  error: string | null
  timings: {
    first_token_s: number | null
    total_s: number
    tokens_per_s: number | null
    load_s: number
    /** From letting go of the button (or sending the text): what the user waits. */
    question_to_first_token_s: number | null
    question_to_done_s: number | null
    /** Step 11: seconds before the model could answer; null = not done. */
    stages?: Record<'system_s' | 'query_s' | 'search_s' | 'read_s', number | null>
  }
  tokens: { prompt: number | null; answer: number | null }
  cut_off: boolean
  memory: { remembered: number; dropped: number }
  /** Step 11; missing in answers stored before it. */
  route?: AnswerRoute
  tool_calls?: ToolCall[]
  /** The words that were sent to the search service. */
  search_query?: string | null
  sources?: AnswerSource[]
  /** Who wrote the numbers of the sources into the text. */
  citations?: 'model' | 'program' | 'none' | null
  /** Figures that no source contains. Since step 12 they are replaced in the text. */
  unfounded?: string[]
  /** Step 12: the program wrote the numbers of the sources. */
  citation_added?: boolean
  /** Step 12: whether the pages were about the question at all. */
  covered?: boolean | null
}

/** The user's choice for a question (step 11): may, must or must not the web be searched. */
export type WebChoice = 'auto' | 'on' | 'off'

/** Who decided what to do for an answer. */
export interface AnswerRoute {
  by: 'user' | 'rule' | 'model'
  rule: string | null
  web: WebChoice
  planned: string[]
  used: string[]
}

export interface ToolCall {
  name: string
  arguments: Record<string, unknown>
  ok: boolean
  result: string
  seconds: number
  /** One line for the page. */
  display: string
  error: string | null
  details: Record<string, unknown>
}

/** A page the answer is based on; without an address: this computer. */
export interface AnswerSource {
  /** [1] in the text. */
  number: number
  title: string
  url: string
  domain: string
  date: string | null
  cited: boolean
}

/** One line of what is being done for an answer; the same id again replaces it. */
export interface AnswerStep {
  id: string
  /** system | search | read | sources (only tells the sources: no line) */
  kind: string
  text: string
  state: 'running' | 'done' | 'failed'
  elapsed_s: number | null
}

/** WebSocket `answer_step`: between `answer_start` and the text (step 11). */
export interface AnswerStepMessage {
  turn_id: string
  step: AnswerStep
  sources: AnswerSource[]
}

/** WebSocket `answer_start`: the model has the question. */
export interface AnswerStart {
  turn_id: string
  session_id: string
  model: string
}

/** WebSocket `answer_delta`: the next piece; `offset` = characters sent before it. */
export interface AnswerDelta {
  turn_id: string
  offset: number
  text: string
}

/** WebSocket `answer_done` and, with `message`, `answer_error`. */
export interface AnswerDone {
  turn_id: string
  session_id: string
  answer: Answer
  message?: string
}

export interface AssistantSession {
  id: string
  created: string
  turns: number
  /** Step 12: the turns that were understood, and whether transcript mode was on. */
  questions?: number
  transcript?: boolean
}

export interface AssistantSessionDetail extends AssistantSession {
  info: Record<string, unknown>
  items: Turn[]
}

export interface ExtractionStatus {
  method: string
  /** Its algorithmic delay; already part of EngineStatus.latency_ms. */
  latency_ms: number
  /** A detector tells it whether the selected sounds are present. */
  gating: boolean
  target_active: boolean
  /** Neural method only (step 07): where the model runs and how long one call takes. */
  device?: string | null
  model?: string | null
  model_ms?: number | null
  model_ms_p95?: number | null
  /** The network's step runs as a traced (TorchScript) module. */
  compiled?: boolean | null
  /** Step 07b: the output gate is on, and the share of model steps it was mostly closed. */
  gate?: boolean | null
  gate_closed?: number | null
  /** Hybrid only (step 07c): the route in use, the gate right now, the parts' timings. */
  route?: string | null
  routes?: string[] | null
  gate_state?: 'open' | 'closed' | 'off' | null
  gate_reopened?: number | null
  /** Step 08 (07d): which gate is in use: the speech route's own, or the detector's. */
  gate_kind?: 'speech_route' | 'detector' | null
  speech_enhancer?: PartStatus | null
  waveformer?: PartStatus | null
  performance_cores?: boolean | null
  notes?: string[] | null
}

/** One network of the hybrid extractor (step 07c). */
export interface PartStatus {
  model?: string | null
  device?: string | null
  latency_ms?: number | null
  model_ms?: number | null
  model_ms_p95?: number | null
}

/** Which side of the processing chain a visual frame shows. */
export type FrameSource = 'input' | 'output'

export interface DetectorStatus {
  model: string
  device: string
  hop_s: number
  /** Mean inference time per window. */
  latency_ms: number | null
  /** Windows skipped because the model was still busy with the previous one. */
  skipped: number
}

/** Live detection (WebSocket `detections`, one per hop; `t` = end of the analysed window). */
export interface DetectionFrame {
  /** Smoothed probability per class ID (every class). */
  probabilities: Record<string, number>
  /** Class IDs currently switched on (threshold + hysteresis). */
  active: string[]
}

export interface LevelFrame {
  rms_dbfs: number[]
  peak_dbfs: number[]
  clipping: boolean[]
  source?: FrameSource
}

export interface WaveformFrame {
  mins: number[]
  maxs: number[]
  source?: FrameSource
}

export interface SpectrogramFrame {
  magnitudes_db: number[]
  freq_max_hz: number
  freq_min_hz?: number
  source?: FrameSource
}

export interface WarningPayload {
  code: string
  message: string
}

// --- REST: session and recordings ---

export interface SourceRequest {
  type: 'mic' | 'file'
  path?: string
  loop?: boolean
}

export interface SessionStartRequest {
  mode: Mode
  source: SourceRequest
  monitor?: boolean
  method?: ExtractionMethod
  gate?: boolean
}

export interface MonitorRequest {
  enabled: boolean
  gain_db: number
  muted: boolean
}

export interface RecordStartRequest {
  label?: string | null
  notes?: string
}

export interface Recording {
  id: number
  created_at: string
  path: string
  duration_s: number
  sample_rate: number
  channels: number
  device: string
  profile: string
  label: string | null
  notes: string
  /** The sidecar is there but the WAV file is gone: listed, but not playable. */
  missing?: boolean
}

export interface ProcessRequest {
  labels: string[]
  attenuation_db?: number
  method?: ExtractionMethod
  /** Neural only (step 07b): the output gate on / off. */
  gate?: boolean
}

/** One offline processing of a recording (step 06). */
export interface Run {
  run_id: string
  created_at: string
  recording_id: number | null
  recording_path: string
  labels: string[]
  attenuation_db: number
  method: string
  activity_mode?: string
  status: 'pending' | 'running' | 'done' | 'failed'
  error: string | null
  output_path: string | null
  duration_s: number | null
  processing_seconds: number | null
  info?: Record<string, unknown>
}

export interface Detection {
  label: string
  probability: number
  t_start: number
  t_end: number
}

/** Offline detection of a recording (POST /api/recordings/{id}/detect). */
export interface DetectionTimeline {
  duration_s: number
  hop_s: number
  window_s: number
  labels: string[]
  /** End time of each analysed window (seconds). */
  times: number[]
  probabilities: Record<string, number[]>
  segments: Detection[]
}

// --- Step 08: devices, user settings, preloaded models, measured latency ---

export interface AudioDevice {
  index: number
  name: string
  hostapi: string
  max_channels: number
  default_samplerate: number
  is_default: boolean
}

export interface DevicesResponse {
  active_profile: string
  resolved_input: { index: number; name: string; hostapi: string } | null
  error: string | null
  inputs: AudioDevice[]
  outputs: AudioDevice[]
  selected_output?: AudioDevice | null
  output_error?: string | null
  /** The stored choice: null = the system default, an index or a name. */
  output_setting?: number | string | null
}

export interface UserSettings {
  output_device: number | string | null
}

export interface ModelsResponse {
  state: 'off' | 'idle' | 'loading' | 'ready' | 'error'
  current: string | null
  done: number
  total: number
  seconds: number | null
  resources: { ram_mb: number | null; vram_reserved_mb?: number | null }
}

/** One mode of the latest `soundspy measure-latency` run (milliseconds). */
export interface MeasuredMode {
  title: string
  median_ms: number | null
  min_ms: number | null
  max_ms: number | null
  found: number
  route?: string | null
}

export interface MeasuredLatency {
  time: string | null
  input?: string | null // the devices the measurement used
  output?: string | null
  modes: Record<string, MeasuredMode>
}

export interface ErrorPayload {
  message: string
}

// --- WebSocket envelope: {"type", "t", "payload"} ---

export interface Envelope<T extends string, P> {
  type: T
  t: number
  payload: P
}

export type ServerMessage =
  | Envelope<'status', EngineStatus>
  | Envelope<'levels', LevelFrame>
  | Envelope<'waveform', WaveformFrame>
  | Envelope<'spectrogram', SpectrogramFrame>
  | Envelope<'detections', DetectionFrame>
  | Envelope<'run', Run>
  | Envelope<'ptt', PushToTalk>
  | Envelope<'transcript', Turn>
  | Envelope<'answer_start', AnswerStart>
  | Envelope<'answer_step', AnswerStepMessage>
  | Envelope<'answer_delta', AnswerDelta>
  | Envelope<'answer_done', AnswerDone>
  | Envelope<'answer_error', AnswerDone>
  | Envelope<'tts', TtsMessage>
  | Envelope<'warning', WarningPayload>
  | Envelope<'error', ErrorPayload>

export type ClientMessage =
  | Envelope<'set_target', TargetSpec>
  | Envelope<'set_bypass', { enabled: boolean }>
  | Envelope<'set_method', { method: ExtractionMethod }>
  | Envelope<'set_gate', { enabled: boolean }>
  | AssistantMessage

/** Step 09: what the Assistant tab sends (`cancel`, `new_conversation`: step 10; `web`: 11;
 *  speech and transcript: 12). */
export type AssistantMessage =
  | Envelope<'ptt_start', { web: WebChoice }>
  | Envelope<'ptt_stop', { web: WebChoice }>
  | Envelope<'ask', { text: string; web: WebChoice }>
  | Envelope<'cancel', Record<string, never>>
  | Envelope<'new_conversation', Record<string, never>>
  | Envelope<'set_enhancement', { enabled: boolean }>
  | Envelope<'speak', { turn_id: string }>
  | Envelope<'stop_speech', Record<string, never>>
  | Envelope<'set_transcript', { enabled: boolean; include_earlier: boolean }>

export type ServerMessageType = ServerMessage['type']

export const SERVER_MESSAGE_TYPES: readonly ServerMessageType[] = [
  'status',
  'levels',
  'waveform',
  'spectrogram',
  'detections',
  'run',
  'ptt',
  'transcript',
  'answer_start',
  'answer_step',
  'answer_delta',
  'answer_done',
  'answer_error',
  'tts',
  'warning',
  'error',
]
