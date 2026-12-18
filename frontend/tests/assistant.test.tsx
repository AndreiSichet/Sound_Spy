// Step 09, the Assistant tab: hold-to-talk with mouse, touch and Space (not while typing), the
// states in words, the conversation with A/B audio, the text box, the enhancement switch,
// switching the microphone between the tabs, and Tab 1's own Space.
// Step 10: answers while they are written, Markdown without HTML, stopping, new conversations,
// and what the page says when there is no language model.
// Step 11: what is being done for an answer, its sources as links, and the choice about the web.
import { act, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from '../src/App.tsx'
import type { Answer, AnswerSource, AnswerStep, ConfigResponse, EngineStatus, Turn } from '../src/api/types.ts'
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
        return new Response(JSON.stringify({ status: 'ok', version: '1.0.0' }))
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
    expect(FakeWebSocket.last!.sent).toEqual([{ type: 'ask', t: 0, payload: { text: 'how much RAM?', web: 'auto' } }])
    expect(box).toHaveValue('')
  })

  it('switches the enhancement; without a voice in the backend nothing can be spoken', async () => {
    await openAssistant()
    const enhance = screen.getByRole('switch', { name: 'Enhance my voice' })
    expect(enhance).toHaveAttribute('aria-checked', 'true')
    fireEvent.click(enhance)
    expect(FakeWebSocket.last!.sent.at(-1)).toEqual({
      type: 'set_enhancement', t: 0, payload: { enabled: false },
    })
    expect(enhance).toHaveAttribute('aria-checked', 'false')
    expect(screen.getByRole('switch', { name: 'Speak answers' })).toBeDisabled()
    expect(screen.getByRole('switch', { name: 'Transcript mode' })).toBeEnabled()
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

const PAGE = (number: number, cited: boolean): AnswerSource => ({
  number,
  title: `Page ${number}`,
  url: `https://site${number}.example/article`,
  domain: `site${number}.example`,
  date: null,
  cited,
})

const WITH_WEB: EngineStatus = {
  ...RUNNING,
  assistant: { ...RUNNING.assistant!, llm: { ...RUNNING.assistant!.llm!, web_search: true } },
}

describe('tools', () => {
  const ids = { turn_id: TURN.id, session_id: TURN.session_id }
  const answer = () => screen.getByTestId('answer-1')
  const ask = () => {
    handleServerMessage({ type: 'transcript', t: 2, payload: TURN })
    handleServerMessage({ type: 'answer_start', t: 2, payload: { ...ids, model: ANSWER.model } })
  }
  const step = (
    id: string, text: string, state: AnswerStep['state'] = 'running', sources: AnswerSource[] = [],
  ) =>
    handleServerMessage({
      type: 'answer_step',
      t: 2,
      payload: {
        turn_id: TURN.id,
        step: { id, kind: id, text, state, elapsed_s: state === 'done' ? 2.81 : null },
        sources,
      },
    })
  const delta = (text: string) =>
    handleServerMessage({ type: 'answer_delta', t: 2, payload: { turn_id: TURN.id, offset: 0, text } })
  const done = (more: Partial<Answer>) =>
    handleServerMessage({ type: 'answer_done', t: 3, payload: { ...ids, answer: { ...ANSWER, ...more } } })
  const lines = () => [...answer().querySelectorAll('[data-testid=steps] li')].map((e) => e.textContent)
  const call = (display: string, ok = true) => ({
    name: 'web_search', arguments: {}, ok, result: '', seconds: 4.2, display, error: null, details: {},
  })

  it('says what is being done, then writes below it', async () => {
    await openAssistant(WITH_WEB)
    act(ask)
    act(() => step('search', 'Searching the web…'))
    act(() => step('search', 'Searching the web: example price…'))
    expect(lines()).toEqual(['…Searching the web: example price…']) // the same line, updated
    expect(answer()).not.toHaveTextContent('Thinking')
    act(() => {
      step('search', 'Searching the web: example price (Firecrawl)', 'done')
      step('read', 'Reading 3 pages…')
    })
    expect(lines()).toEqual([
      '✓Searching the web: example price (Firecrawl) · 2.8 s', '…Reading 3 pages…',
    ])
    act(() => {
      step('read', 'Read 3 pages', 'done')
      step('sources', '', 'done', [PAGE(1, false), PAGE(2, false)]) // no line of its own
    })
    expect(lines()).toHaveLength(2)
    expect(answer()).toHaveTextContent('Thinking…')
    act(() => delta('It costs 5 euros [2'))
    expect(answer()).toHaveTextContent('It costs 5 euros [2')
    act(() => step('read', 'Read 3 pages', 'done'))
    expect(answer()).toHaveTextContent('It costs 5 euros') // a late step does not remove the text
    expect(lines()).toHaveLength(2)
  })

  it('the numbers in the text are links to the sources, also while it is written', async () => {
    await openAssistant(WITH_WEB)
    act(() => {
      ask()
      step('sources', '', 'done', [PAGE(1, false), PAGE(2, false)])
      delta('It costs **5 euros [2]**, says [1, 2]; not [7], not `x[1]`.')
    })
    const links = () => [...answer().querySelectorAll('a')].map((a) => a.getAttribute('href'))
    const [one, two] = [PAGE(1, true).url, PAGE(2, true).url]
    expect(links()).toEqual([two, one, two])
    expect(answer()).toHaveTextContent('It costs 5 euros [2], says [1][2]; not [7], not x[1].')
    const marker = screen.getAllByRole('link', { name: 'Source 2: Page 2 (site2.example)' })[0]!
    expect(marker).toHaveAttribute('target', '_blank')
    expect(marker).toHaveAttribute('rel', 'noopener noreferrer')
  })

  it('the answer cannot give a number another address', async () => {
    await openAssistant(WITH_WEB)
    act(() => {
      ask()
      done({
        text: 'See [1].\n\n[1]: https://elsewhere.example/',
        sources: [PAGE(1, true)], citations: 'model',
      })
    })
    expect(answer().innerHTML).not.toContain('elsewhere')
    expect(screen.getByRole('link', { name: /^Source 1/ })).toHaveAttribute('href', PAGE(1, true).url)
  })

  it('lists the sources with title and site; unused ones are marked', async () => {
    await openAssistant(WITH_WEB)
    act(() => {
      ask()
      done({
        text: 'Five euros [2].',
        sources: [PAGE(1, false), PAGE(2, true)],
        citations: 'model',
        tool_calls: [call('Searched the web: example price')],
        route: { by: 'rule', rule: 'price', web: 'auto', planned: ['search'], used: ['search'] },
      })
    })
    expect(lines()).toEqual(['✓Searched the web: example price · 4.2 s'])
    const items = screen.getByRole('list', { name: 'Sources' }).querySelectorAll('li')
    expect(items).toHaveLength(2)
    expect(items[0]).toHaveTextContent('[1]Page 1 site1.example · found, not used in the text')
    expect(items[1]).toHaveTextContent('[2]Page 2 site2.example')
    expect(items[1]).not.toHaveTextContent('not used')
    const link = items[1]!.querySelector('a')!
    expect(link).toHaveAttribute('href', PAGE(2, true).url)
    expect(link).toHaveAttribute('target', '_blank')
    expect(link).toHaveAttribute('rel', 'noopener noreferrer')
    expect(answer()).not.toHaveTextContent('this computer')
  })

  it.each([
    ['program', 'added by comparing the texts'],
    ['none', 'names none of these pages'],
  ] as const)('says when the answer did not name its sources itself (%s)', async (citations, text) => {
    await openAssistant(WITH_WEB)
    act(() => {
      ask()
      done({ text: 'Five euros.', sources: [PAGE(1, citations === 'program')], citations })
    })
    expect(screen.getByTestId('sources')).toHaveTextContent(text)
  })

  it('says which figures were taken out, because none of the pages has them', async () => {
    await openAssistant(WITH_WEB)
    act(() => {
      ask()
      done({ text: "It is (the sources don't state this).", sources: [PAGE(1, true)], citations: 'model', unfounded: ['621.24'] })
    })
    expect(screen.getByRole('note')).toHaveTextContent(
      'Taken out of the answer, because none of these pages says it: 621.24',
    )
    act(() => done({ text: 'It is 7 [1].', sources: [PAGE(1, true)], citations: 'model', unfounded: [] }))
    expect(screen.queryByRole('note')).toBeNull()
  })

  it('facts about this computer have this computer as their source', async () => {
    await openAssistant()
    act(() => {
      ask()
      done({
        sources: [{ number: 1, title: 'This computer', url: '', domain: '', date: null, cited: false }],
        tool_calls: [call('Read from this computer: graphics card')],
      })
    })
    expect(screen.getByTestId('sources')).toHaveTextContent(/^Source: this computer$/)
    expect(answer().querySelectorAll('a')).toHaveLength(0)
  })

  it('a search that failed is a failed line; answers from before step 11 have no sources', async () => {
    await openAssistant(WITH_WEB)
    act(() => {
      ask()
      done({ tool_calls: [call('There is no internet connection', false)] })
    })
    expect(answer().querySelector('[data-testid=steps] li')).toHaveAttribute('data-state', 'failed')
    act(() => done({}))
    expect(screen.queryByTestId('steps')).toBeNull()
    expect(screen.queryByTestId('sources')).toBeNull()
  })

  it('the choice about the web goes with typed and spoken questions and stays', async () => {
    await openAssistant(WITH_WEB)
    const choice = (name: string) => screen.getByRole('radio', { name })
    expect(choice('Auto')).toBeChecked()
    fireEvent.click(choice('Search the web'))
    fireEvent.change(screen.getByLabelText('Type a question'), { target: { value: 'who won?' } })
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
    expect(FakeWebSocket.last!.sent.at(-1)).toEqual({
      type: 'ask', t: 0, payload: { text: 'who won?', web: 'on' },
    })
    expect(choice('Search the web')).toBeChecked()
    choice('Search the web').focus()
    fireEvent.keyDown(choice('Search the web'), { key: ' ', code: 'Space' }) // talks, also from here
    fireEvent.click(choice("Don't search")) // changed while speaking
    fireEvent.keyUp(window, { key: ' ', code: 'Space' })
    expect(FakeWebSocket.last!.sent.slice(-2)).toEqual([
      { type: 'ptt_start', t: 0, payload: { web: 'on' } },
      { type: 'ptt_stop', t: 0, payload: { web: 'off' } },
    ])
  })

  it('without a connection the choice goes with the request', async () => {
    await openAssistant(WITH_WEB)
    FakeWebSocket.last!.readyState = 3
    fireEvent.click(screen.getByRole('radio', { name: "Don't search" }))
    fireEvent.change(screen.getByLabelText('Type a question'), { target: { value: 'who won?' } })
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
    })
    expect(calls.at(-1)).toMatchObject({
      url: '/api/assistant/ask', method: 'POST', body: { text: 'who won?', web: 'off' },
    })
  })

  it('no choice is offered when the web cannot be searched', async () => {
    await openAssistant(RUNNING)
    expect(screen.queryByRole('radiogroup', { name: 'Web search' })).toBeNull()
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
