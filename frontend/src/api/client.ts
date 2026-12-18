// Small fetch wrapper for the backend REST API (/api/*, proxied by Vite in dev).
import type {
  About,
  AssistantSession,
  AssistantSessionDetail,
  ConfigResponse,
  DetectionTimeline,
  DevicesResponse,
  EngineStatus,
  ExtractionMethod,
  HealthResponse,
  MeasuredLatency,
  ModelsResponse,
  MonitorRequest,
  ProcessRequest,
  RecordStartRequest,
  Recording,
  Run,
  SessionStartRequest,
  SpeechPatch,
  SpeechSettings,
  SystemCheck,
  TargetSpec,
  UserSettings,
  WebChoice,
} from './types.ts'

export class ApiError extends Error {
  readonly status: number
  /** False: the backend failed without a message for the user. */
  readonly explained: boolean

  constructor(status: number, message: string, explained = true) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.explained = explained
  }
}

async function request(path: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(`/api${path}`, {
    ...init,
    headers: { Accept: 'application/json', ...init?.headers },
  })
  if (!response.ok) {
    let detail: string | null = null
    try {
      const body = (await response.json()) as { detail?: unknown }
      if (typeof body.detail === 'string') detail = body.detail
      else if (Array.isArray(body.detail)) detail = 'invalid request'
    } catch {
      // body was not JSON
    }
    throw new ApiError(
      response.status,
      detail ?? response.statusText,
      detail !== null || response.status < 500,
    )
  }
  return response
}

export async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  return (await (await request(path, init)).json()) as T
}

/** Fetch a file and hand it to the browser's downloads, under the name the backend gives it.
 *  (A plain link would save an error message as if it were the file.) */
export async function download(path: string, fallbackName: string): Promise<void> {
  const response = await request(path, { headers: { Accept: '*/*' } })
  const named = /filename="([^"]+)"/.exec(response.headers.get('Content-Disposition') ?? '')
  const url = URL.createObjectURL(await response.blob())
  const link = document.createElement('a')
  link.href = url
  link.download = named?.[1] ?? fallbackName
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 10_000) // the browser has read it long before
}

function send<T>(method: string, path: string, body?: unknown): Promise<T> {
  return apiFetch<T>(path, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body ?? {}),
  })
}

export function recordingAudioUrl(id: number): string {
  return `/api/recordings/${id}/audio`
}

export function runAudioUrl(runId: string): string {
  return `/api/runs/${encodeURIComponent(runId)}/audio`
}

/** The stored audio of a turn: as recognised with enhancement, or the raw microphone. */
export function turnAudioUrl(turnId: string, kind: 'enhanced' | 'raw'): string {
  return `/api/assistant/turns/${encodeURIComponent(turnId)}/audio?kind=${kind}`
}

export const api = {
  health: () => apiFetch<HealthResponse>('/health'),
  config: () => apiFetch<ConfigResponse>('/config'),
  // step 13. `thorough`: also the files' checksums and the search services
  systemCheck: (thorough: boolean) =>
    apiFetch<SystemCheck>(`/system/check?verify=${thorough}&network=${thorough}`),
  about: () => apiFetch<About>('/about'),
  session: () => apiFetch<EngineStatus>('/session'),
  startSession: (body: SessionStartRequest) => send<EngineStatus>('POST', '/session/start', body),
  stopSession: () => send<EngineStatus>('POST', '/session/stop'),
  setTarget: (target: TargetSpec) => send<TargetSpec>('PUT', '/session/target', target),
  setMonitor: (body: MonitorRequest) => send<EngineStatus>('PUT', '/session/monitor', body),
  recordStart: (body: RecordStartRequest) =>
    send<EngineStatus>('POST', '/session/record/start', body),
  recordStop: () => send<Recording>('POST', '/session/record/stop'),
  recordings: () => apiFetch<Recording[]>('/recordings'),
  detectRecording: (id: number) => send<DetectionTimeline>('POST', `/recordings/${id}/detect`),
  setBypass: (enabled: boolean) => send<EngineStatus>('PUT', '/session/bypass', { enabled }),
  setMethod: (method: ExtractionMethod) =>
    send<EngineStatus>('PUT', '/session/method', { method }),
  setGate: (enabled: boolean) => send<EngineStatus>('PUT', '/session/gate', { enabled }),
  processRecording: (id: number, body: ProcessRequest) =>
    send<Run>('POST', `/recordings/${id}/process`, body),
  recordingRuns: (id: number) => apiFetch<Run[]>(`/recordings/${id}/runs`),
  run: (runId: string) => apiFetch<Run>(`/runs/${encodeURIComponent(runId)}`),
  // step 08
  devices: () => apiFetch<DevicesResponse>('/devices'),
  rescanDevices: () => send<DevicesResponse>('POST', '/devices/rescan'),
  settings: () => apiFetch<UserSettings>('/settings'),
  setOutputDevice: (device: number | string | null) =>
    send<UserSettings>('PUT', '/settings/output-device', { device }),
  models: () => apiFetch<ModelsResponse>('/models'),
  latency: () => apiFetch<MeasuredLatency>('/latency'),
  // step 09: the assistant. The page talks over the WebSocket; these are the same actions
  // for when it is not connected, and the stored sessions.
  pttStart: (web: WebChoice) => send<EngineStatus>('POST', '/assistant/ptt/start', { web }),
  pttStop: (web: WebChoice) => send<EngineStatus>('POST', '/assistant/ptt/stop', { web }),
  ask: (text: string, web: WebChoice) =>
    send<EngineStatus>('POST', '/assistant/ask', { text, web }),
  cancelAnswer: () => send<EngineStatus>('POST', '/assistant/cancel'), // step 10
  newConversation: () => send<EngineStatus>('POST', '/assistant/new-conversation'),
  setEnhancement: (enabled: boolean) =>
    send<EngineStatus>('PUT', '/assistant/enhancement', { enabled }),
  // step 12
  speech: () => apiFetch<SpeechSettings>('/assistant/speech'),
  setSpeech: (patch: SpeechPatch) => send<SpeechSettings>('PUT', '/assistant/speech', patch),
  speak: (turn_id: string) => send<EngineStatus>('POST', '/assistant/speak', { turn_id }),
  stopSpeech: () => send<EngineStatus>('POST', '/assistant/speech/stop'),
  setTranscript: (enabled: boolean, include_earlier: boolean) =>
    send<EngineStatus>('PUT', '/assistant/transcript', { enabled, include_earlier }),
  downloadTranscript: (id: string, kind: 'pdf' | 'md') =>
    download(
      `/assistant/sessions/${encodeURIComponent(id)}/transcript.${kind}`,
      `sound-spy-conversation.${kind}`,
    ),
  deleteAssistantSession: async (id: string): Promise<void> => {
    await request(`/assistant/sessions/${encodeURIComponent(id)}?confirm=true`, { method: 'DELETE' })
  },
  assistantSessions: () => apiFetch<AssistantSession[]>('/assistant/sessions'),
  assistantSession: (id: string) =>
    apiFetch<AssistantSessionDetail>(`/assistant/sessions/${encodeURIComponent(id)}`),
}
