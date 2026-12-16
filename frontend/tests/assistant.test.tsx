// Step 09, the Assistant tab: hold-to-talk with mouse, touch and Space (not while typing), the
// states in words, the conversation with A/B audio, the text box, the enhancement switch, what is
// shown but not there yet, switching the microphone between the tabs, and Tab 1's own Space.
// Step 10: answers while they are written, Markdown without HTML, stopping, new conversations,
// and what the page says when there is no language model.
import { act, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from '../src/App.tsx'
import type { Answer, ConfigResponse, EngineStatus, Turn } from '../src/api/types.ts'
import { phaseOf } from '../src/components/assistant/phase.ts'
import { handleServerMessage } from '../src/hooks/useSessionSocket.ts'
import { initialAppState, useAppStore } from '../src/store/appStore.ts'

const CONFIG: ConfigResponse = {
  classes: [{ name: 'speech', display_name: 'Speech', description: 'People talking' }],
  modes: [
    { mode: 'semantic', available: true, reason: null },
    { mode: 'assistant', available: true, reason: null },
  ],
  device_profile: 'laptop',
  assistant_enhancement: true,
  assistant_max_s: 30,
}

const RUNNING: EngineStatus = {
  state: 'running',
  mode: 'assistant',
  device: 'Microphone Array',
  sample_rate: 48000,
  channels: 2,
  message: '',
  assistant: {
    session_id: '20261215-190000-abcd',
    state: 'idle',
    turns: 0,
    enhancement: true,
    attenuation_db: 20,
    asr_model: 'small.en',
    asr_device: 'cuda',
    llm: { state: 'ready', message: '', model: 'Testmodel 4B', remembered: 0, dropped: 0 },
  },
}

const TURN: Turn = {
  id: '20261215-190000-abcd-t001',
  session_id: '20261215-190000-abcd',
  index: 1,
  created: '2026-12-15T19:00:05+02:00',
  input: 'speech',
  text: 'What GPU does this machine have?',
  rejected: null,
  error: null,
  enhanced: true,
  utterance: { duration_s: 2.4, preroll_s: 0.3, end: 'released' },
  asr: {
    model: 'small.en',
    device: 'cuda',
    elapsed_s: 0.31,
    wait_s: 0.34,
    latency_s: 0.66,
    duration_s: 2.4,
    avg_logprob: -0.2,
    no_speech_prob: 0.01,
  },
  audio: { enhanced: 'turn_001_enhanced.wav', raw: 'turn_001_raw.wav' },
}

const ANSWER: Answer = {
  text: 'An **RTX** card.',
  model: 'Testmodel 4B',
  state: 'done',
  interrupted: false,
  error: null,
  timings: {
    first_token_s: 0.2,
    total_s: 1.5,
    tokens_per_s: 52.4,
    load_s: 0,
    question_to_first_token_s: 1.12,
    question_to_done_s: 2.6,
  },
  tokens: { prompt: 300, answer: 40 },
  cut_off: false,
  memory: { remembered: 0, dropped: 0 },
}

class FakeWebSocket {
  static readonly OPEN = 1
  static last: FakeWebSocket | null = null
  readyState = 1
  sent: { type: string; payload: unknown }[] = []
  onopen: (() => void) | null = null
  onmessage: ((event: { data: string }) => void) | null = null
  onclose: (() => void) | null = null
  readonly url: string
  constructor(url: string) {
    this.url = url
    FakeWebSocket.last = this
  }
  send(data: string) {
    this.sent.push(JSON.parse(data))
  }
  close() {
    this.readyState = 3
  }
}

type Call = { url: string; method: string; body: Record<string, unknown> | null }
let calls: Call[] = []

function mockFetch(reply: (call: Call) => unknown): void {
  calls = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string, init?: RequestInit) => {
      const call: Call = {
        url,
        method: init?.method ?? 'GET',
        body: init?.body ? JSON.parse(String(init.body)) : null,
      }
      calls.push(call)
      if (url.endsWith('/health')) {
        return new Response(JSON.stringify({ status: 'ok', version: '0.1.0' }))
      }
      if (url.endsWith('/config')) return new Response(JSON.stringify(CONFIG))
      return new Response(JSON.stringify(reply(call)), { status: 200 })
    }),
  )
}

const sentTypes = () => FakeWebSocket.last!.sent.map((m) => m.type)

async function openAssistant(status: EngineStatus | null = RUNNING) {
  useAppStore.setState({
    ...initialAppState,
    backend: 'up',
    config: CONFIG,
    status,
    activeTab: 'assistant',
  })
  mockFetch(() => RUNNING)
  await act(async () => {
    render(<App />)
  })
}

beforeEach(() => {
  vi.stubGlobal('WebSocket', FakeWebSocket)
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('hold to talk', () => {
  it.each(['mouse', 'touch'])('press starts, release stops (%s)', async (pointerType) => {
    await openAssistant()
    const button = screen.getByRole('button', { name: 'Hold to talk' })
    fireEvent.pointerDown(button, { button: 0, pointerId: 1, pointerType })
    expect(sentTypes()).toEqual(['ptt_start'])
    expect(button).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByTestId('ptt-state')).toHaveAttribute('data-phase', 'listening')
    fireEvent.pointerUp(button, { button: 0, pointerId: 1, pointerType })
    fireEvent.lostPointerCapture(button, { pointerId: 1 }) // follows every release: no second stop
    expect(sentTypes()).toEqual(['ptt_start', 'ptt_stop'])
  })

  it('ignores the other mouse buttons and ends on a cancelled touch', async () => {
    await openAssistant()
    const button = screen.getByRole('button', { name: 'Hold to talk' })
    fireEvent.pointerDown(button, { button: 2, pointerId: 1 })
    expect(sentTypes()).toEqual([])
    fireEvent.pointerDown(button, { button: 0, pointerId: 1 })
    fireEvent.pointerCancel(button, { pointerId: 1 })
    expect(sentTypes()).toEqual(['ptt_start', 'ptt_stop'])
  })

  it('Space holds like the button, key repeat counts once', async () => {
    await openAssistant()
    fireEvent.keyDown(window, { key: ' ', code: 'Space' })
    fireEvent.keyDown(window, { key: ' ', code: 'Space', repeat: true })
    fireEvent.keyUp(window, { key: ' ', code: 'Space' })
    expect(sentTypes()).toEqual(['ptt_start', 'ptt_stop'])
    expect(calls.some((c) => c.url.includes('bypass'))).toBe(false) // Tab 1's Space is not here
  })

  it('Space types a space in the text box', async () => {
    await openAssistant()
    const box = screen.getByLabelText('Type a question')
    box.focus()
    fireEvent.keyDown(box, { key: ' ', code: 'Space' })
    fireEvent.keyUp(box, { key: ' ', code: 'Space' })
    expect(sentTypes()).toEqual([])
  })

  it('never keeps recording when the page loses the key-up', async () => {
    await openAssistant()
    fireEvent.keyDown(window, { key: ' ', code: 'Space' })
    fireEvent.blur(window)
    expect(sentTypes()).toEqual(['ptt_start', 'ptt_stop'])
    fireEvent.keyDown(window, { key: ' ', code: 'Space' })
    fireEvent.click(screen.getByRole('tab', { name: 'Sound Focus' })) // leaving the tab
    expect(sentTypes()).toEqual(['ptt_start', 'ptt_stop', 'ptt_start', 'ptt_stop'])
  })

  it('does nothing before the session runs', async () => {
    await openAssistant({ ...RUNNING, state: 'warming', message: 'loading the speech recogniser' })
    expect(screen.getByRole('button', { name: 'Hold to talk' })).toBeDisabled()
    expect(screen.getByTestId('assistant-state').textContent).toContain('speech recogniser')
    fireEvent.keyDown(window, { key: ' ', code: 'Space' })
    expect(sentTypes()).toEqual([])
  })
})

describe('states and conversation', () => {
  it('names the model being prepared', async () => {
    const message = 'Preparing models: loading the language model (3/3)'
    await openAssistant({ ...RUNNING, state: 'warming', message })
    expect(screen.getByTestId('assistant-state').textContent).toBe('Preparing the language model… (3/3)')
  })

  it('says what is happening in words', async () => {
    await openAssistant()
    const state = () => screen.getByTestId('ptt-state').textContent
    expect(state()).toContain('Ready')
    act(() =>
      handleServerMessage({ type: 'ptt', t: 1, payload: { state: 'transcribing', pending: 2, message: '' } }),
    )
    expect(state()).toContain('Transcribing')
    expect(state()).toContain('2 in the queue')
    act(() => {
      handleServerMessage({ type: 'transcript', t: 2, payload: { ...TURN, text: '', rejected: 'empty' } })
      handleServerMessage({ type: 'ptt', t: 2, payload: { state: 'idle', pending: 0, message: '' } })
    })
    expect(state()).toContain("Didn't catch that")
    expect(screen.queryByTestId('answer-1')).toBeNull() // noise is not answered
  })

  it('phaseOf: this page’s own press counts before the backend answers', () => {
    expect(phaseOf(true, true, 'idle', undefined)).toBe('listening')
    expect(phaseOf(false, false, 'idle', undefined)).toBe('off')
    expect(phaseOf(true, false, 'idle', TURN)).toBe('ready')
    expect(phaseOf(true, false, 'idle', TURN, true)).toBe('answering')
    expect(phaseOf(true, true, 'idle', TURN, true)).toBe('listening') // pressing interrupts
  })

  it('shows the question, its audio (enhanced / raw) and the time it took', async () => {
    await openAssistant()
    expect(screen.getByTestId('conversation-empty')).toBeInTheDocument()
    act(() => handleServerMessage({ type: 'transcript', t: 2, payload: TURN }))
    expect(screen.getByText(TURN.text)).toBeInTheDocument()
    expect(screen.getByTestId('answer-1')).toHaveTextContent('Thinking…')
    expect(screen.getByTestId('assistant-latency').textContent).toContain('0.66 s after you let go')
    const raw = screen.getByTestId(`ab-original-${TURN.id}`)
    const enhanced = screen.getByTestId(`ab-processed-${TURN.id}`)
    expect(raw).toHaveAttribute('src', `/api/assistant/turns/${TURN.id}/audio?kind=raw`)
    expect(enhanced).toHaveAttribute('src', `/api/assistant/turns/${TURN.id}/audio?kind=enhanced`)
    fireEvent.click(screen.getByRole('button', { name: 'Raw' }))
    expect(screen.getByRole('button', { name: 'Raw' })).toHaveAttribute('aria-pressed', 'true')
    act(() => handleServerMessage({ type: 'transcript', t: 3, payload: { ...TURN, text: 'corrected' } }))
    expect(screen.getAllByRole('listitem')).toHaveLength(1) // the same turn, updated
  })

  it('sends a typed question and empties the box', async () => {
    await openAssistant()
    const box = screen.getByLabelText('Type a question')
    expect(screen.getByRole('button', { name: 'Ask' })).toBeDisabled()
    fireEvent.change(box, { target: { value: '  how much RAM?  ' } })
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
    expect(FakeWebSocket.last!.sent).toEqual([{ type: 'ask', t: 0, payload: { text: 'how much RAM?' } }])
    expect(box).toHaveValue('')
  })

  it('switches the enhancement; later steps are shown but disabled', async () => {
    await openAssistant()
    const enhance = screen.getByRole('switch', { name: 'Enhance my voice' })
    expect(enhance).toHaveAttribute('aria-checked', 'true')
    fireEvent.click(enhance)
    expect(FakeWebSocket.last!.sent.at(-1)).toEqual({
      type: 'set_enhancement', t: 0, payload: { enabled: false },
    })
    expect(enhance).toHaveAttribute('aria-checked', 'false')
    expect(screen.getByRole('switch', { name: 'Speak answers' })).toBeDisabled()
    expect(screen.getByRole('switch', { name: 'Transcript mode' })).toBeDisabled()
  })

  it('restores the conversation of a running session after a reload', async () => {
    useAppStore.setState({
      ...initialAppState, backend: 'up', config: CONFIG, activeTab: 'assistant',
      status: { ...RUNNING, assistant: { ...RUNNING.assistant!, turns: 1 } },
    })
    mockFetch((call) =>
      call.url.includes('/assistant/sessions/')
        ? { id: TURN.session_id, created: TURN.created, turns: 1, info: {}, items: [TURN] }
        : RUNNING,
    )
    await act(async () => {
      render(<App />)
    })
    expect(await screen.findByText(TURN.text)).toBeInTheDocument()
  })
})

describe('answers', () => {
  const ids = { turn_id: TURN.id, session_id: TURN.session_id }
  const ask = () => {
    handleServerMessage({ type: 'transcript', t: 2, payload: TURN })
    handleServerMessage({ type: 'answer_start', t: 2, payload: { ...ids, model: ANSWER.model } })
  }
  const delta = (offset: number, text: string) =>
    handleServerMessage({ type: 'answer_delta', t: 2, payload: { turn_id: TURN.id, offset, text } })
  const done = (answer: Answer) =>
    handleServerMessage({ type: 'answer_done', t: 3, payload: { ...ids, answer } })
  const answer = () => screen.getByTestId('answer-1')

  it('thinks, writes word by word, then shows the figures', async () => {
    await openAssistant()
    act(ask)
    expect(answer()).toHaveAttribute('data-state', 'thinking')
    expect(screen.getByTestId('ptt-state').textContent).toContain('Answering')
    act(() => delta(0, 'An **RT'))
    expect(answer()).toHaveAttribute('data-state', 'writing')
    act(() => delta(7, 'X** card.'))
    expect(answer()).toHaveTextContent('An RTX card.')
    expect(answer().querySelector('strong')).toHaveTextContent('RTX')
    act(() => done(ANSWER))
    expect(answer()).toHaveAttribute('data-state', 'done')
    expect(answer()).toHaveTextContent('Testmodel 4B · first word after 1.1 s · 52 tokens/s')
    expect(screen.getByTestId('ptt-state').textContent).toContain('Ready')
    expect(screen.queryByRole('button', { name: 'Stop answering' })).toBeNull()
  })

  it('a page that joins in the middle says that the beginning is missing', async () => {
    await openAssistant()
    act(() => {
      handleServerMessage({ type: 'transcript', t: 2, payload: TURN })
      delta(120, 'and a fan.')
    })
    expect(answer()).toHaveTextContent('…and a fan.')
    act(() => done(ANSWER))
    expect(answer()).toHaveTextContent('An RTX card.') // the stored one is complete
  })

  it('shows HTML as text and loads nothing from elsewhere', async () => {
    await openAssistant()
    const text = [
      'Hi <img src=x onerror="alert(1)"> <b>bold</b>',
      '',
      '<script>alert(2)</script>',
      '',
      '[good](https://example.com/a) [bad](javascript:alert(3)) ![a cat](https://example.com/cat.png)',
    ].join('\n')
    act(() => {
      ask()
      done({ ...ANSWER, text })
    })
    expect(answer().querySelector('img, script, b, iframe')).toBeNull()
    expect(answer()).toHaveTextContent('<b>bold</b>')
    expect(answer()).toHaveTextContent('<script>alert(2)</script>')
    expect(answer()).toHaveTextContent('[picture: a cat]')
    const links = answer().querySelectorAll('a')
    expect(links).toHaveLength(1) // an address the browser would run is no link
    expect(links[0]).toHaveAttribute('href', 'https://example.com/a')
    expect(links[0]).toHaveAttribute('rel', 'noopener noreferrer')
  })

  it('code blocks have a copy button, tables and lists are readable', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal('navigator', { ...navigator, clipboard: { writeText } })
    await openAssistant()
    const text =
      'Run:\n\n```powershell\npy -m venv .venv\n.venv\\Scripts\\activate\n```\n\n' +
      '- one\n- two\n\n| a | b |\n|---|---|\n| 1 | 2 |\n'
    act(() => {
      ask()
      done({ ...ANSWER, text })
    })
    expect(screen.getByText('powershell')).toBeInTheDocument()
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Copy' }))
    })
    expect(writeText).toHaveBeenCalledWith('py -m venv .venv\n.venv\\Scripts\\activate')
    expect(screen.getByRole('button', { name: 'Copied' })).toBeInTheDocument()
    expect(answer().querySelectorAll('ul li')).toHaveLength(2)
    expect(answer().querySelectorAll('td')).toHaveLength(2)
  })

  it('Stop answering stops it and keeps what was written', async () => {
    await openAssistant()
    act(() => {
      ask()
      delta(0, 'An RTX')
    })
    fireEvent.click(screen.getByRole('button', { name: 'Stop answering' }))
    expect(sentTypes()).toEqual(['cancel'])
    act(() => done({ ...ANSWER, text: 'An RTX', state: 'interrupted', interrupted: true }))
    expect(answer()).toHaveTextContent('An RTX')
    expect(answer()).toHaveTextContent('Stopped')
    expect(screen.queryByRole('button', { name: 'Stop answering' })).toBeNull()
  })

  it('says what to do when Ollama is off', async () => {
    const message = "Ollama isn't running. Start it from the Start menu, then ask again."
    await openAssistant({
      ...RUNNING,
      assistant: {
        ...RUNNING.assistant!,
        llm: { ...RUNNING.assistant!.llm!, state: 'not_running', message },
      },
    })
    expect(screen.getByTestId('llm-note')).toHaveTextContent(message)
    act(() => {
      ask()
      handleServerMessage({
        type: 'answer_error',
        t: 3,
        payload: { ...ids, message, answer: { ...ANSWER, text: '', state: 'error', error: message } },
      })
    })
    expect(answer()).toHaveAttribute('data-state', 'error')
    expect(answer()).toHaveTextContent(message)
    expect(answer()).not.toHaveTextContent('tokens/s')
  })

  it('tells what is no longer remembered, and a cut-off answer', async () => {
    await openAssistant()
    act(() => {
      ask()
      done({ ...ANSWER, cut_off: true, memory: { remembered: 9, dropped: 5 } })
    })
    expect(answer()).toHaveTextContent('stopped at the maximum length')
    expect(answer()).toHaveTextContent('the first 5 questions no longer remembered')
  })

  it('New conversation empties the page for the new session', async () => {
    await openAssistant({ ...RUNNING, assistant: { ...RUNNING.assistant!, turns: 0 } })
    expect(screen.getByRole('button', { name: 'New conversation' })).toBeDisabled() // it is new
    act(() => {
      ask()
      delta(0, 'An RTX')
    })
    fireEvent.click(screen.getByRole('button', { name: 'New conversation' }))
    expect(sentTypes()).toEqual(['new_conversation'])
    await act(async () => {
      handleServerMessage({
        type: 'status',
        t: 4,
        payload: { ...RUNNING, assistant: { ...RUNNING.assistant!, session_id: '20261215-191500-beef' } },
      })
    })
    expect(screen.getByTestId('conversation-empty')).toBeInTheDocument()
    expect(useAppStore.getState().liveAnswer).toBeNull()
    act(() => done(ANSWER)) // the old one's end arrives late: nothing to show
    expect(screen.getByTestId('conversation-empty')).toBeInTheDocument()
  })

  it('without a language model only the question is shown', async () => {
    await openAssistant({ ...RUNNING, assistant: { ...RUNNING.assistant!, llm: null } })
    act(() => handleServerMessage({ type: 'transcript', t: 2, payload: TURN }))
    expect(screen.queryByTestId('answer-1')).toBeNull()
  })
})

describe('one microphone, two tabs', () => {
  it('Start stops a running Sound Focus session first', async () => {
    await openAssistant({ ...RUNNING, mode: 'semantic', assistant: null })
    expect(screen.getByTestId('assistant-state').textContent).toContain('Sound Focus is using')
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Start' }))
    })
    const posts = calls.filter((c) => c.method === 'POST')
    expect(posts.map((c) => c.url)).toEqual(['/api/session/stop', '/api/session/start'])
    expect(posts[1]!.body).toMatchObject({ mode: 'assistant', source: { type: 'mic' } })
  })

  it('Sound Focus shows no session of its own meanwhile, and its Space still is Bypass', async () => {
    await openAssistant()
    fireEvent.click(screen.getByRole('tab', { name: 'Sound Focus' }))
    expect(screen.getByTestId('session-state').textContent).toContain('the Assistant is using')
    expect(screen.queryByTestId('session-summary')).toBeNull()
    await act(async () => {
      fireEvent.keyDown(window, { key: ' ', code: 'Space' })
    })
    expect(sentTypes()).toEqual([]) // no push-to-talk from Tab 1
    expect(calls.at(-1)).toMatchObject({ url: '/api/session/bypass', method: 'PUT' })
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Start' }))
    })
    expect(calls.filter((c) => c.method === 'POST').map((c) => c.url)).toEqual([
      '/api/session/stop', '/api/session/start',
    ])
  })
})
