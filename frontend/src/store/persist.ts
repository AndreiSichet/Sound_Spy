// Settings remembered between visits, in localStorage: of Sound Focus (step 08) the selected
// sounds, the attenuation, the method, the gate and the spectrogram view; of the assistant
// (step 12) spoken answers, voice, speed and transcript mode. Best effort: storage can be
// unavailable (private window, blocked site data), so every access is wrapped; the page then
// simply starts with the backend's defaults.

export type SpectrogramView = 'input' | 'output' | 'both'

export interface SavedSettings {
  selected?: string[]
  attenuation?: number
  method?: string
  gate?: boolean
  spectrogram?: SpectrogramView
}

export interface AssistantSettings {
  speak?: boolean
  voice?: string
  speed?: number
  transcript?: boolean
}

export const SETTINGS_KEY = 'soundspy.semantic.v1'
export const ASSISTANT_KEY = 'soundspy.assistant.v1'

function valid(raw: unknown): SavedSettings {
  if (typeof raw !== 'object' || raw === null) return {}
  const r = raw as Record<string, unknown>
  const out: SavedSettings = {}
  if (Array.isArray(r.selected) && r.selected.every((s) => typeof s === 'string')) {
    out.selected = r.selected as string[]
  }
  if (typeof r.attenuation === 'number' && Number.isFinite(r.attenuation)) {
    out.attenuation = r.attenuation
  }
  if (typeof r.method === 'string') out.method = r.method
  if (typeof r.gate === 'boolean') out.gate = r.gate
  if (r.spectrogram === 'input' || r.spectrogram === 'output' || r.spectrogram === 'both') {
    out.spectrogram = r.spectrogram
  }
  return out
}

function validAssistant(raw: unknown): AssistantSettings {
  if (typeof raw !== 'object' || raw === null) return {}
  const r = raw as Record<string, unknown>
  const out: AssistantSettings = {}
  if (typeof r.speak === 'boolean') out.speak = r.speak
  if (typeof r.voice === 'string') out.voice = r.voice
  if (typeof r.speed === 'number' && Number.isFinite(r.speed)) out.speed = r.speed
  if (typeof r.transcript === 'boolean') out.transcript = r.transcript
  return out
}

function load<T>(key: string, check: (raw: unknown) => T): T {
  try {
    const text = window.localStorage.getItem(key)
    return check(text ? JSON.parse(text) : {})
  } catch {
    return check({})
  }
}

function save(key: string, settings: object): void {
  try {
    window.localStorage.setItem(key, JSON.stringify(settings))
  } catch {
    // storage unavailable: the setting just is not remembered
  }
}

export const loadSettings = (): SavedSettings => load(SETTINGS_KEY, valid)
export const saveSettings = (patch: SavedSettings): void =>
  save(SETTINGS_KEY, { ...loadSettings(), ...patch })

export const loadAssistant = (): AssistantSettings => load(ASSISTANT_KEY, validAssistant)
export const saveAssistant = (patch: AssistantSettings): void =>
  save(ASSISTANT_KEY, { ...loadAssistant(), ...patch })
