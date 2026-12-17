// Global UI state (Zustand): connection, active tab, backend config, latest status, recordings
// and their processing runs, toasts, the latest detection (4 per second, for the class chips),
// the selected classes and the attenuation of everything else.
// High-rate visual frames and the detection history are NOT here: they live in
// components/viz/liveFrames.ts.
import { create } from 'zustand'
import { DEFAULT_ATTENUATION_DB } from '../api/target.ts'
import type { SocketState } from '../api/ws.ts'
import type {
  AnswerDelta,
  AnswerDone,
  AnswerSource,
  AnswerStep,
  AnswerStepMessage,
  ConfigResponse,
  DetectionFrame,
  EngineStatus,
  MeasuredLatency,
  Mode,
  PushToTalk,
  Recording,
  Run,
  SpeechActivity,
  SpeechSettings,
  Turn,
  WebChoice,
} from '../api/types.ts'

export type BackendState = 'unknown' | 'up' | 'down'

export interface Toast {
  id: number
  kind: 'warning' | 'error' | 'info'
  message: string
}

/** The answer being written (step 10): there is at most one. */
export interface LiveAnswer {
  turnId: string
  text: string
  /** False when this page joined in the middle: the beginning is missing until it is done. */
  whole: boolean
  /** Step 11: what was and is being done for it, and the pages it is based on. */
  steps: AnswerStep[]
  sources: AnswerSource[]
}

const newAnswer = (turnId: string): LiveAnswer => ({
  turnId,
  text: '',
  whole: true,
  steps: [],
  sources: [],
})

export interface AppState {
  backend: BackendState
  backendVersion: string | null
  ws: SocketState
  activeTab: Mode
  config: ConfigResponse | null
  status: EngineStatus | null
  recordings: Recording[]
  toasts: Toast[]
  detection: (DetectionFrame & { t: number }) | null
  /** Class IDs the user selected as the target (sent as TargetSpec.labels). */
  selected: string[]
  /** How much non-target sound is turned down, in dB (TargetSpec.attenuation_db). */
  attenuation: number
  /** The user moved the slider: the backend's default no longer replaces the value. */
  attenuationTouched: boolean
  /** Processing runs by recording id, newest first. */
  runs: Record<number, Run[]>
  /** Step 08: the latest `soundspy measure-latency` result (null: never measured). */
  measuredLatency: MeasuredLatency | null
  /** Step 09: push-to-talk as the backend sees it, and the conversation on the page. */
  ptt: PushToTalk
  turns: Turn[]
  turnsSession: string | null
  liveAnswer: LiveAnswer | null
  /** Step 11: whether the web may be searched; stays where the user put it. */
  web: WebChoice
  setWeb: (web: WebChoice) => void
  /** Step 12: the choices for spoken answers (null: not asked yet), and what the voice does. */
  speech: SpeechSettings | null
  voice: SpeechActivity
  setSpeech: (speech: SpeechSettings) => void
  setVoice: (voice: SpeechActivity) => void
  /** Transcript mode, also before the assistant is started. */
  transcript: boolean
  setTranscript: (transcript: boolean) => void
  startAnswer: (turnId: string) => void
  addStep: (message: AnswerStepMessage) => void
  addToAnswer: (delta: AnswerDelta) => void
  /** Complete, stopped or failed: the turn gets the stored answer. */
  finishAnswer: (done: AnswerDone) => void
  setPtt: (ptt: PushToTalk) => void
  /** Add or replace a turn; a turn of another session starts a new conversation. */
  upsertTurn: (turn: Turn) => void
  setTurns: (sessionId: string | null, turns: Turn[]) => void
  setMeasuredLatency: (latency: MeasuredLatency | null) => void
  setBackend: (state: BackendState, version?: string | null) => void
  setWsState: (state: SocketState) => void
  setActiveTab: (tab: Mode) => void
  setConfig: (config: ConfigResponse | null) => void
  setStatus: (status: EngineStatus) => void
  setRecordings: (recordings: Recording[]) => void
  pushToast: (kind: Toast['kind'], message: string) => void
  dismissToast: (id: number) => void
  setDetection: (frame: (DetectionFrame & { t: number }) | null) => void
  setSelected: (labels: string[]) => void
  setAttenuation: (db: number) => void
  setRuns: (recordingId: number, runs: Run[]) => void
  /** Insert or update one run (from a `run` WebSocket message or a request). */
  upsertRun: (run: Run) => void
}

const SILENT: SpeechActivity = { state: 'idle', turn_id: null, sentence: 0 }

/** What a status says about step 12: the running session's choices are the ones that count. */
function fromStatus(state: AppState, status: EngineStatus): Partial<AppState> {
  const assistant = status.assistant
  if (!assistant) return { voice: SILENT }
  const said = assistant.speech
  const patch: Partial<AppState> = { voice: SILENT }
  if (assistant.transcript) patch.transcript = assistant.transcript.enabled
  if (said) {
    const { available, message, enabled, voice, speed } = said
    if (state.speech) patch.speech = { ...state.speech, available, message, enabled, voice, speed }
    patch.voice = { state: said.state, turn_id: said.turn_id, sentence: said.sentence }
  }
  return patch
}

export const initialAppState = {
  backend: 'unknown' as BackendState,
  backendVersion: null,
  ws: 'disconnected' as SocketState,
  activeTab: 'semantic' as Mode,
  config: null,
  status: null,
  recordings: [] as Recording[],
  toasts: [] as Toast[],
  detection: null as (DetectionFrame & { t: number }) | null,
  selected: [] as string[],
  attenuation: DEFAULT_ATTENUATION_DB,
  attenuationTouched: false,
  runs: {} as Record<number, Run[]>,
  measuredLatency: null as MeasuredLatency | null,
  ptt: { state: 'idle', pending: 0, message: '' } as PushToTalk,
  turns: [] as Turn[],
  turnsSession: null as string | null,
  liveAnswer: null as LiveAnswer | null,
  web: 'auto' as WebChoice,
  speech: null as SpeechSettings | null,
  voice: SILENT,
  transcript: false,
}

const MAX_TOASTS = 4
let nextToastId = 1

export const useAppStore = create<AppState>()((set) => ({
  ...initialAppState,
  setBackend: (backend, version = null) => set({ backend, backendVersion: version }),
  setWsState: (ws) => set({ ws }),
  setActiveTab: (activeTab) => set({ activeTab }),
  setConfig: (config) =>
    set((state) => {
      const db = config?.default_attenuation_db
      // the slider starts at the backend's live default, unless the user already moved it
      return typeof db === 'number' && !state.attenuationTouched
        ? { config, attenuation: db }
        : { config }
    }),
  setStatus: (status) => set((state) => ({ status, ...fromStatus(state, status) })),
  setRecordings: (recordings) => set({ recordings }),
  pushToast: (kind, message) =>
    set((state) => {
      // The same warning repeating (e.g. every 2 s) should not stack up.
      if (state.toasts.some((t) => t.kind === kind && t.message === message)) return state
      const toast = { id: nextToastId++, kind, message }
      return { toasts: [...state.toasts, toast].slice(-MAX_TOASTS) }
    }),
  dismissToast: (id) => set((state) => ({ toasts: state.toasts.filter((t) => t.id !== id) })),
  setDetection: (detection) => set({ detection }),
  setSelected: (selected) => set({ selected }),
  setAttenuation: (attenuation) => set({ attenuation, attenuationTouched: true }),
  setRuns: (recordingId, runs) => set((state) => ({ runs: { ...state.runs, [recordingId]: runs } })),
  setMeasuredLatency: (measuredLatency) => set({ measuredLatency }),
  setPtt: (ptt) => set({ ptt }),
  setWeb: (web) => set({ web }),
  setSpeech: (speech) => set({ speech }),
  setVoice: ({ state, turn_id, sentence }) => set({ voice: { state, turn_id, sentence } }),
  setTranscript: (transcript) => set({ transcript }),
  startAnswer: (turnId) => set({ liveAnswer: newAnswer(turnId) }),
  addStep: ({ turn_id, step, sources }) =>
    set(({ liveAnswer: now }) => {
      const live = now?.turnId === turn_id ? now : newAnswer(turn_id)
      const known = live.steps.some((s) => s.id === step.id)
      const steps = known
        ? live.steps.map((s) => (s.id === step.id ? step : s))
        : step.text
          ? [...live.steps, step]
          : live.steps
      return { liveAnswer: { ...live, steps, sources: sources.length ? sources : live.sources } }
    }),
  addToAnswer: ({ turn_id, offset, text }) =>
    set(({ liveAnswer: now }) => {
      const live = now?.turnId === turn_id ? now : newAnswer(turn_id)
      return {
        liveAnswer: {
          ...live,
          text: live.text + text,
          whole: live.whole && offset === live.text.length,
        },
      }
    }),
  finishAnswer: ({ turn_id, answer }) =>
    set((state) => ({
      liveAnswer: state.liveAnswer?.turnId === turn_id ? null : state.liveAnswer,
      turns: state.turns.map((t) => (t.id === turn_id ? { ...t, answer } : t)),
    })),
  upsertTurn: (turn) =>
    set((state) => {
      const kept = state.turnsSession === turn.session_id ? state.turns : []
      const turns = [...kept.filter((t) => t.id !== turn.id), turn]
      turns.sort((a, b) => a.index - b.index)
      return { turns, turnsSession: turn.session_id }
    }),
  setTurns: (turnsSession, turns) =>
    set((state) => ({
      turnsSession,
      turns,
      liveAnswer: state.turnsSession === turnsSession ? state.liveAnswer : null,
    })),
  upsertRun: (run) =>
    set((state) => {
      if (run.recording_id === null) return state
      const current = state.runs[run.recording_id] ?? []
      const known = current.some((r) => r.run_id === run.run_id)
      const next = known
        ? current.map((r) => (r.run_id === run.run_id ? run : r))
        : [run, ...current] // newest first
      return { runs: { ...state.runs, [run.recording_id]: next } }
    }),
}))
