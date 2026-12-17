// Step 12 on the Assistant tab: spoken answers (the switch, voice, speed, Stop speaking, Play),
// transcript mode with its question about the earlier part, downloads, and past conversations.
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from '../src/App.tsx'
import type {
  Answer,
  AssistantSession,
  ConfigResponse,
  EngineStatus,
  SpeechSettings,
  Turn,
} from '../src/api/types.ts'
import { phaseOf } from '../src/components/assistant/phase.ts'
import { handleServerMessage } from '../src/hooks/useSessionSocket.ts'
import { initialAppState, useAppStore } from '../src/store/appStore.ts'
import { ASSISTANT_KEY, loadAssistant } from '../src/store/persist.ts'

const SESSION = '20261217-190500-ab12'
const CONFIG: ConfigResponse = {
  classes: [{ name: 'speech', display_name: 'Speech', description: 'People talking' }],
  modes: [
    { mode: 'semantic', available: true, reason: null },
    { mode: 'assistant', available: true, reason: null },
  ],
  device_profile: 'laptop',
}
const SPEECH: SpeechSettings = {
  available: true,
  message: '',
  enabled: false,
  voice: 'heart',
  speed: 1,
  voices: [
    { key: 'heart', title: 'Heart (American, female)' },
    { key: 'emma', title: 'Emma (British, female)' },
  ],
  speed_range: [0.7, 1.4],
}
const IDLE = {
  state: 'idle', mode: null, device: null, sample_rate: null, channels: null, message: '',
} as EngineStatus

function running(changes: Partial<NonNullable<EngineStatus['assistant']>> = {}): EngineStatus {
  return {
    ...IDLE,
    state: 'running',
    mode: 'assistant',
    assistant: {
      session_id: SESSION,
      state: 'idle',
      turns: 0,
      enhancement: true,
      attenuation_db: 10,
      asr_model: 'small.en',
      asr_device: 'cuda',
      llm: { state: 'ready', message: '', model: 'Testmodel 4B', remembered: 0, dropped: 0 },
      speech: { ...SPEECH, state: 'idle', turn_id: null, sentence: 0 },
      transcript: { enabled: false, first: 1 },
      ...changes,
    },
  }
}

const ANSWER: Answer = {
  text: 'RAM is fast.', model: 'Testmodel 4B', state: 'done', interrupted: false, error: null,
  timings: {
    first_token_s: 0.2, total_s: 1.5, tokens_per_s: 52, load_s: 0,
    question_to_first_token_s: 1.1, question_to_done_s: 2.6,
  },
  tokens: { prompt: 300, answer: 40 }, cut_off: false, memory: { remembered: 0, dropped: 0 },
}
const turn = (index: number, session = SESSION): Turn => ({
  id: `${session}-t00${index}`, session_id: session, index,
  created: `2026-12-17T19:05:0${index}+02:00`, input: 'text', text: `Question ${index}`,
  rejected: null, error: null, enhanced: null, utterance: null, asr: null, audio: null,
  answer: ANSWER,
})

class FakeWebSocket {
  static readonly OPEN = 1
  static last: FakeWebSocket | null = null
  readyState = 1
  sent: { type: string; payload: unknown }[] = []
  onopen: (() => void) | null = null
  onmessage: ((event: { data: string }) => void) | null = null
  onclose: (() => void) | null = null
  constructor() {
    FakeWebSocket.last = this
  }
  send(data: string) {
    this.sent.push(JSON.parse(data))
  }
  close() {
    this.readyState = 3
  }
}

/** The backend's side of it: what it was asked, the speech choices, the stored sessions. */
let calls: { method: string; path: string; body: Record<string, unknown> | null }[] = []
let speech: SpeechSettings
let session: EngineStatus
let stored: AssistantSession[]
let refuse: Record<string, { status: number; detail: string }>

async function backend(url: string, init?: RequestInit): Promise<Response> {
  const path = url.replace(/^\/api/, '')
  const method = init?.method ?? 'GET'
  const body = init?.body ? JSON.parse(String(init.body)) : null
  calls.push({ method, path, body })
  const refused = refuse[`${method} ${path}`]
  if (refused) return new Response(JSON.stringify({ detail: refused.detail }), { status: refused.status })
  const json = (data: unknown) => new Response(JSON.stringify(data))
  if (path === '/health') return json({ status: 'ok', version: '0.1.0' })
  if (path === '/config') return json(CONFIG)
  if (path === '/session') return json(session)
  if (path === '/assistant/speech') {
    if (method === 'PUT') speech = { ...speech, ...body }
    return json(speech)
  }
  if (path === '/assistant/sessions') return json(stored)
  const one = /^\/assistant\/sessions\/([^/?]+)(.*)$/.exec(path)
  if (one && method === 'DELETE') {
    stored = stored.filter((s) => s.id !== one[1])
    return new Response(null, { status: 204 })
  }
  if (one?.[2]?.startsWith('/transcript')) {
    return new Response('file', {
      headers: { 'Content-Disposition': 'attachment; filename="sound-spy-conversation-1.pdf"' },
    })
  }
  if (one) {
    return json({ id: one[1], created: '2026-12-16T10:00:00+02:00', turns: 1, info: {},
                  items: [turn(1, one[1])] })
  }
  return json(session)
}

const sent = () => FakeWebSocket.last!.sent
const called = (method: string, path: string) =>
  calls.filter((c) => c.method === method && c.path === path)

/** Opens the tab; `connect`: the WebSocket is open, so the remembered choices are brought back. */
async function open(status: EngineStatus, turns: Turn[] = []) {
  session = status
  useAppStore.setState({
    ...initialAppState, backend: 'up', config: CONFIG, activeTab: 'assistant', turns,
    turnsSession: turns.length ? SESSION : null,
  })
  useAppStore.getState().setStatus(status)
  await act(async () => {
    render(<App />)
  })
  await act(async () => FakeWebSocket.last!.onopen?.())
  await waitFor(() => expect(useAppStore.getState().speech).not.toBeNull())
}

beforeEach(() => {
  window.localStorage.clear()
  calls = []
  speech = { ...SPEECH }
  stored = []
  refuse = {}
  vi.stubGlobal('WebSocket', FakeWebSocket)
  vi.stubGlobal('fetch', vi.fn(backend))
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('spoken answers', () => {
  it('is off by default; switched on it is sent and remembered', async () => {
    await open(IDLE)
    const toggle = screen.getByRole('switch', { name: 'Speak answers' })
    expect(toggle).toHaveAttribute('aria-checked', 'false')
    expect(called('PUT', '/assistant/speech')).toHaveLength(0) // nothing remembered yet
    await act(async () => fireEvent.click(toggle))
    expect(called('PUT', '/assistant/speech').map((c) => c.body)).toEqual([{ enabled: true }])
    expect(toggle).toHaveAttribute('aria-checked', 'true')
    expect(loadAssistant()).toEqual({ speak: true })
  })

  it('brings the remembered choices to a backend without a session', async () => {
    window.localStorage.setItem(
      ASSISTANT_KEY,
      JSON.stringify({ speak: true, voice: 'emma', speed: 9, transcript: true }),
    )
    await open(IDLE)
    await waitFor(() =>
      expect(called('PUT', '/assistant/speech').map((c) => c.body)).toEqual([
        { enabled: true, voice: 'emma', speed: 1.4 }, // the fastest there is
      ]),
    )
    await waitFor(() =>
      expect(screen.getByRole('switch', { name: 'Transcript mode' })).toHaveAttribute('aria-checked', 'true'),
    )
    expect(screen.getByRole('switch', { name: 'Speak answers' })).toHaveAttribute('aria-checked', 'true')
    expect(screen.getByLabelText('Voice')).toHaveValue('emma')
  })

  it('leaves the choices of a running session alone', async () => {
    window.localStorage.setItem(ASSISTANT_KEY, JSON.stringify({ speak: true, transcript: true }))
    await open(running())
    expect(called('PUT', '/assistant/speech')).toHaveLength(0)
    expect(called('PUT', '/assistant/transcript')).toHaveLength(0)
    expect(screen.getByRole('switch', { name: 'Speak answers' })).toHaveAttribute('aria-checked', 'false')
  })

  it('ignores what is damaged in the browser', async () => {
    window.localStorage.setItem(ASSISTANT_KEY, '{"speak": "yes", "speed": null, "voice": 3')
    expect(loadAssistant()).toEqual({})
    window.localStorage.setItem(ASSISTANT_KEY, '{"speak": "yes", "voice": "nobody"}')
    await open(IDLE)
    expect(called('PUT', '/assistant/speech')).toHaveLength(0) // an unknown voice is not sent
  })

  it('voice and speed: the slider sends when it is let go', async () => {
    await open(running())
    await act(async () => {
      fireEvent.change(screen.getByLabelText('Voice'), { target: { value: 'emma' } })
    })
    const slider = screen.getByLabelText('Speed of the voice')
    fireEvent.change(slider, { target: { value: '1.1' } })
    fireEvent.change(slider, { target: { value: '1.25' } })
    expect(screen.getByText('1.25×')).toBeInTheDocument()
    expect(called('PUT', '/assistant/speech')).toHaveLength(1)
    await act(async () => fireEvent.pointerUp(slider))
    expect(called('PUT', '/assistant/speech').map((c) => c.body)).toEqual([
      { voice: 'emma' },
      { speed: 1.25 },
    ])
    expect(loadAssistant()).toEqual({ voice: 'emma', speed: 1.25 })
  })

  it('says why there is no voice', async () => {
    speech = { ...SPEECH, available: false, message: 'run `soundspy data download tts`' }
    await open(IDLE)
    expect(screen.getByRole('switch', { name: 'Speak answers' })).toBeDisabled()
    expect(screen.getByText(/soundspy data download tts/)).toBeInTheDocument()
    expect(screen.queryByLabelText('Voice')).toBeNull()
  })

  it('shows what is being said; Stop speaking stops it', async () => {
    await open(running(), [turn(1), turn(2)])
    expect(screen.queryByRole('button', { name: 'Stop speaking' })).toBeNull()
    const say = (state: 'speaking' | 'idle', sentence: number, message = '') =>
      act(() =>
        handleServerMessage({
          type: 'tts', t: 1, payload: { state, turn_id: `${SESSION}-t002`, sentence, message },
        }),
      )
    say('speaking', 1)
    expect(screen.getByTestId('ptt-state')).toHaveAttribute('data-phase', 'speaking')
    expect(screen.getAllByRole('button', { name: 'Play this answer' })).toHaveLength(1)
    expect(screen.getByRole('button', { name: 'Stop this answer' })).toHaveTextContent('Speaking')
    fireEvent.click(screen.getByRole('button', { name: 'Stop speaking' }))
    expect(sent().at(-1)).toEqual({ type: 'stop_speech', t: 0, payload: {} })
    say('idle', 0)
    expect(screen.queryByRole('button', { name: 'Stop speaking' })).toBeNull()
    expect(useAppStore.getState().toasts).toHaveLength(0)
    say('idle', 0, 'answers cannot be spoken: the device is gone')
    expect(useAppStore.getState().toasts).toMatchObject([{ kind: 'warning' }]) // the text stays
  })

  it('Play says an old answer, also with the switch off', async () => {
    await open(running(), [turn(1)])
    fireEvent.click(screen.getByRole('button', { name: 'Play this answer' }))
    expect(sent().at(-1)).toEqual({ type: 'speak', t: 0, payload: { turn_id: `${SESSION}-t001` } })
  })

  it('there is no Play while the assistant is off', async () => {
    await open(IDLE, [turn(1)])
    expect(screen.getByText('RAM is fast.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Play this answer' })).toBeNull()
  })

  it('phaseOf: pressing the button counts more than the voice', () => {
    expect(phaseOf(true, false, 'idle', undefined, false, true)).toBe('speaking')
    expect(phaseOf(true, false, 'idle', undefined, true, true)).toBe('speaking')
    expect(phaseOf(true, true, 'idle', undefined, true, true)).toBe('listening')
  })
})

describe('transcript mode', () => {
  const toggle = () => screen.getByRole('switch', { name: 'Transcript mode' })

  it('needs no question before anything was asked', async () => {
    await open(running())
    fireEvent.click(toggle())
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(sent().at(-1)).toEqual({
      type: 'set_transcript', t: 0, payload: { enabled: true, include_earlier: true },
    })
    expect(toggle()).toHaveAttribute('aria-checked', 'true')
    expect(loadAssistant()).toEqual({ transcript: true })
  })

  it.each([
    ['Yes', true],
    ['From now on', false],
  ])('asks about the earlier questions: %s', async (choice, earlier) => {
    await open(running(), [turn(1)])
    fireEvent.click(toggle())
    const dialog = screen.getByRole('dialog', {
      name: 'Include the earlier questions of this conversation?',
    })
    expect(within(dialog).getByRole('button', { name: 'Yes' })).toHaveFocus()
    expect(toggle()).toHaveAttribute('aria-checked', 'false') // not before it is answered
    // Space belongs to the dialog's button now, not to push-to-talk
    fireEvent.keyDown(within(dialog).getByRole('button', { name: 'Yes' }), { key: ' ', code: 'Space' })
    expect(sent()).toEqual([])
    fireEvent.click(within(dialog).getByRole('button', { name: choice }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(sent()).toEqual([
      { type: 'set_transcript', t: 0, payload: { enabled: true, include_earlier: earlier } },
    ])
  })

  it('Cancel and Escape leave it off', async () => {
    await open(running(), [turn(1)])
    fireEvent.click(toggle())
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    fireEvent.click(toggle())
    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' })
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(toggle()).toHaveAttribute('aria-checked', 'false')
    expect(sent()).toEqual([])
  })

  it('switching it off asks nothing and says where it begins', async () => {
    await open(running({ transcript: { enabled: true, first: 3 } }), [turn(1)])
    expect(screen.getByText('Writes the conversation down, from question 3 on.')).toBeInTheDocument()
    fireEvent.click(toggle())
    expect(sent().at(-1)).toMatchObject({ payload: { enabled: false } })
    expect(loadAssistant()).toEqual({ transcript: false })
  })
})

describe('downloads', () => {
  const saved: { name: string; href: string }[] = []
  beforeEach(() => {
    saved.length = 0
    URL.createObjectURL = vi.fn(() => 'blob:file')
    URL.revokeObjectURL = vi.fn()
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
      saved.push({ name: this.download, href: this.href })
    })
  })

  it('PDF and Markdown of the conversation on the page', async () => {
    await open(running(), [turn(1)])
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Download PDF' })))
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Download Markdown' })))
    expect(calls.filter((c) => c.path.includes('/transcript.')).map((c) => c.path)).toEqual([
      `/assistant/sessions/${SESSION}/transcript.pdf`,
      `/assistant/sessions/${SESSION}/transcript.md`,
    ])
    expect(saved[0]).toEqual({ name: 'sound-spy-conversation-1.pdf', href: 'blob:file' })
  })

  it('an error is told, not saved as a file', async () => {
    refuse[`GET /assistant/sessions/${SESSION}/transcript.pdf`] = {
      status: 503, detail: 'the PDF packages are missing',
    }
    await open(running(), [turn(1)])
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Download PDF' })))
    expect(saved).toEqual([])
    expect(screen.getByRole('alert')).toHaveTextContent('the PDF packages are missing')
  })

  it('there is nothing to download before the first question', async () => {
    await open(running())
    expect(screen.queryByRole('button', { name: 'Download PDF' })).toBeNull()
  })
})

describe('past conversations', () => {
  const OLD = '20261216-100000-cd34'
  beforeEach(() => {
    stored = [
      { id: SESSION, created: '2026-12-17T19:05:00+02:00', turns: 1, questions: 1, transcript: false },
      { id: OLD, created: '2026-12-16T10:00:00+02:00', turns: 3, questions: 2, transcript: true },
      { id: '20261215-090000-ef56', created: '2026-12-15T09:00:00+02:00', turns: 1, questions: 0 },
    ]
  })
  const show = async () => {
    await open(running(), [turn(1)])
    expect(called('GET', '/assistant/sessions')).toHaveLength(0) // only when it is opened
    await act(async () => fireEvent.click(screen.getByRole('button', { name: /Past conversations/ })))
    return screen.getByRole('list', { name: 'Past conversations' })
  }

  it('lists them without the current one and without empty ones', async () => {
    const list = await show()
    const rows = within(list).getAllByRole('listitem')
    expect(rows).toHaveLength(1)
    expect(rows[0]).toHaveTextContent('16 Dec 2026')
    expect(rows[0]).toHaveTextContent('2 questions')
    expect(rows[0]).toHaveTextContent('transcript: yes')
  })

  it('opens one to read it', async () => {
    const list = await show()
    await act(async () => fireEvent.click(within(list).getByRole('button', { name: 'Open' })))
    const past = screen.getByTestId('past-session')
    expect(past).toHaveTextContent('read only')
    expect(within(past).getByText('Question 1')).toBeInTheDocument()
    expect(within(past).queryByRole('textbox')).toBeNull()
    fireEvent.click(within(list).getByRole('button', { name: 'Close' }))
    expect(screen.queryByTestId('past-session')).toBeNull()
  })

  it('deletes only after a confirmation', async () => {
    const list = await show()
    fireEvent.click(within(list).getByRole('button', { name: 'Delete' }))
    const dialog = screen.getByRole('dialog', { name: 'Delete this conversation?' })
    expect(within(dialog).getByRole('button', { name: 'Keep it' })).toHaveFocus()
    fireEvent.click(within(dialog).getByRole('button', { name: 'Keep it' }))
    expect(calls.some((c) => c.method === 'DELETE')).toBe(false)
    fireEvent.click(within(list).getByRole('button', { name: 'Delete' }))
    await act(async () => {
      fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Delete' }))
    })
    expect(calls.filter((c) => c.method === 'DELETE').map((c) => c.path)).toEqual([
      `/assistant/sessions/${OLD}?confirm=true`,
    ])
    expect(await screen.findByText('No earlier conversations.')).toBeInTheDocument()
  })

  it('a refusal is told and the conversation stays', async () => {
    refuse[`DELETE /assistant/sessions/${OLD}?confirm=true`] = { status: 409, detail: 'a file is in use' }
    const list = await show()
    fireEvent.click(within(list).getByRole('button', { name: 'Delete' }))
    await act(async () => {
      fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Delete' }))
    })
    expect(screen.getByRole('alert')).toHaveTextContent('a file is in use')
    expect(screen.getByRole('list', { name: 'Past conversations' })).toBeInTheDocument()
  })
})

describe('answers from the web', () => {
  it('a figure no page states is named as taken out', async () => {
    const answer: Answer = {
      ...ANSWER,
      text: "Version (the sources don't state this) is new [1].",
      route: { by: 'rule', rule: 'now', web: 'auto', planned: ['search'], used: ['search'] },
      sources: [{ number: 1, title: 'Page', url: 'https://example.org/', domain: 'example.org', date: null, cited: true }],
      citations: 'model',
      unfounded: ['621.24'],
    }
    await open(running(), [{ ...turn(1), answer }])
    expect(screen.getByRole('note')).toHaveTextContent(
      'Taken out of the answer, because none of these pages says it: 621.24',
    )
    expect(screen.getByTestId('answer-1')).toHaveTextContent("(the sources don't state this)")
  })
})
