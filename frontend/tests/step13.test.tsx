// Step 13: the header's System check, Keys and About, one wording for errors, the page that
// breaks.
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiError, api } from '../src/api/client.ts'
import { errorText } from '../src/api/errors.ts'
import type { About, AudioDevice, Check, EngineStatus, SystemCheck } from '../src/api/types.ts'
import { ErrorBoundary } from '../src/components/ErrorBoundary.tsx'
import { SpeechControls } from '../src/components/assistant/SpeechControls.tsx'
import { HeaderMenu } from '../src/components/system/HeaderMenu.tsx'
import { frequencyTicks } from '../src/components/viz/scales.ts'
import { initialAppState, useAppStore } from '../src/store/appStore.ts'

const check = (id: string, state: Check['state'], fix: string[] = []): Check => ({
  id,
  title: id,
  state,
  text: `${id} is ${state}`,
  fix,
})
const result = (...checks: Check[]): SystemCheck => ({
  state: checks.some((c) => c.state === 'error')
    ? 'error'
    : checks.some((c) => c.state === 'warning')
      ? 'warning'
      : 'ok',
  checked: '2026-12-17T22:00:00+02:00',
  files_verified: false,
  checks,
})
const ABOUT: About = {
  version: '1.0.0',
  repository: 'https://example.org/project',
  docs: ['README.md'],
  models: [
    { name: 'Whisper small.en', purpose: 'text', license: 'MIT', version: null, url: 'https://example.org/w' },
  ],
  adapted: [],
  programs: [],
  python: [{ name: 'numpy', purpose: 'arrays', license: 'BSD', version: '2.4.6', url: null }],
  page: [],
}

beforeEach(() => {
  useAppStore.setState({ ...initialAppState, backend: 'up' })
  sessionStorage.clear()
})

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('system check', () => {
  it('opens by itself when something is missing, once, with the fix', async () => {
    const asked = vi
      .spyOn(api, 'systemCheck')
      .mockResolvedValue(result(check('whisper', 'ok'), check('ollama', 'error', ['start Ollama'])))
    const { unmount } = render(<HeaderMenu />)
    const dialog = await screen.findByRole('dialog', { name: 'System check' })
    expect(asked).toHaveBeenCalledWith(false) // nothing that goes to the internet
    expect(within(dialog).getByRole('status').textContent).toBe('1 problem; 1 of 2 checks are OK.')
    const lines = within(dialog).getAllByTestId(/^check-/)
    expect(lines[0]!.textContent).toContain('start Ollama') // problems first
    fireEvent.click(within(dialog).getByRole('button', { name: 'Close' }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(screen.getByTestId('check-mark').textContent).toContain('Error')
    unmount()
    render(<HeaderMenu />) // the page is loaded again: the same problem is known
    await screen.findByTestId('check-mark')
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('stays quiet when only warnings were found, and checks everything on request', async () => {
    const asked = vi
      .spyOn(api, 'systemCheck')
      .mockResolvedValueOnce(result(check('card', 'warning', ['close the game'])))
      .mockResolvedValueOnce(result(check('card', 'ok')))
    render(<HeaderMenu />)
    expect((await screen.findByTestId('check-mark')).textContent).toContain('Warning')
    expect(screen.queryByRole('dialog')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: /System check/ }))
    expect(screen.getByRole('dialog').textContent).toContain('close the game')
    fireEvent.click(screen.getByRole('button', { name: 'Check everything' }))
    await waitFor(() =>
      expect(screen.getByRole('dialog').textContent).toContain('Everything Sound Spy needs'),
    )
    expect(asked).toHaveBeenLastCalledWith(true)
    expect(screen.queryByTestId('check-mark')).toBeNull()
  })

  it('says in words that it could not check', async () => {
    vi.spyOn(api, 'systemCheck').mockRejectedValue(new TypeError('Failed to fetch'))
    render(<HeaderMenu />)
    fireEvent.click(screen.getByRole('button', { name: /System check/ }))
    expect(screen.getByRole('dialog').textContent).toContain('Nothing has been checked yet')
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Check everything' }))
    })
    expect(screen.getByRole('dialog').textContent).toContain('does not answer')
  })
})

describe('keys and about', () => {
  beforeEach(() => {
    vi.spyOn(api, 'systemCheck').mockResolvedValue(result(check('card', 'ok')))
  })

  it('lists the shortcuts of both tabs; ? opens the list, Escape closes it', async () => {
    render(<HeaderMenu />)
    await act(async () => {
      fireEvent.keyDown(window, { key: '?' })
    })
    const dialog = screen.getByRole('dialog', { name: 'Keyboard shortcuts' })
    expect(dialog.textContent).toContain('Hold it to talk')
    expect(dialog.textContent).toContain('Mute on / off')
    fireEvent.keyDown(dialog, { key: 'Escape' })
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('shows version, models, licences and the documents', async () => {
    vi.spyOn(api, 'about').mockResolvedValue(ABOUT)
    render(<HeaderMenu />)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'About' }))
    })
    const dialog = screen.getByRole('dialog', { name: 'Sound Spy 1.0.0' })
    expect(within(dialog).getByRole('link', { name: 'Whisper small.en' })).toBeTruthy()
    expect(dialog.textContent).toContain('numpy 2.4.6')
    expect(within(dialog).getByRole('link', { name: 'README.md' })).toHaveAttribute(
      'href',
      'https://example.org/project/blob/main/README.md',
    )
  })
})

describe('errors in plain words', () => {
  it('never shows a name of an exception or a status text', async () => {
    expect(errorText(new ApiError(409, 'stop the session first'))).toBe('stop the session first')
    expect(errorText(new TypeError('Failed to fetch'))).toContain('does not answer')
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('Traceback…', { status: 500, statusText: 'Internal Server Error' })),
    )
    const error = await api.config().catch((e: unknown) => e)
    expect(errorText(error)).toContain('data/logs/soundspy.log')
  })

  it('offers to load the page again when it breaks', () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const Broken = () => {
      throw new Error('secret detail')
    }
    render(
      <ErrorBoundary>
        <Broken />
      </ErrorBoundary>,
    )
    expect(screen.getByRole('alert').textContent).toContain('keeps running')
    expect(screen.getByRole('alert').textContent).not.toContain('secret detail')
    expect(screen.getByRole('button', { name: 'Load again' })).toBeTruthy()
  })
})

describe('the voice\'s output device', () => {
  const speakers: AudioDevice = {
    index: 7, name: 'Speakers (Realtek)', hostapi: 'Windows WASAPI', max_channels: 2,
    default_samplerate: 48000, is_default: true,
  }

  it('is chosen on the Assistant tab too, while nothing runs', async () => {
    vi.spyOn(api, 'devices').mockResolvedValue({
      active_profile: 'laptop', resolved_input: null, error: null, inputs: [], outputs: [speakers],
      selected_output: speakers, output_setting: null,
    })
    const chosen = vi.spyOn(api, 'setOutputDevice').mockResolvedValue({ output_device: 7 })
    useAppStore.setState({
      speech: {
        available: true, message: '', enabled: true, voice: 'heart', speed: 1,
        voices: [{ key: 'heart', title: 'Heart' }], speed_range: [0.7, 1.4],
      },
    })
    render(<SpeechControls />)
    const select = await screen.findByRole('combobox', { name: 'Output device' })
    await waitFor(() => expect(select).toBeEnabled())
    fireEvent.change(select, { target: { value: '7' } })
    await waitFor(() => expect(chosen).toHaveBeenCalledWith(7))
    act(() => useAppStore.setState({ status: { state: 'running', mode: 'assistant' } as EngineStatus }))
    expect(select).toBeDisabled() // a running session keeps its device
  })

  it('is not offered without a voice', () => {
    useAppStore.setState({ speech: null })
    render(<SpeechControls />)
    expect(screen.queryByRole('combobox', { name: 'Output device' })).toBeNull()
  })
})

describe('the spectrogram axis', () => {
  it('leaves out a frequency label that would overlap the one above', () => {
    // a tall plot has room for all; the "Both" view (h-40, 144 px) has none for 100 Hz
    expect(frequencyTicks(50, 24000, 400).map((t) => t.hz)).toEqual([
      20000, 10000, 5000, 2000, 1000, 500, 200, 100,
    ])
    const half = frequencyTicks(50, 24000, 144)
    expect(half.map((t) => t.hz)).toEqual([20000, 10000, 5000, 2000, 1000, 500, 200])
    const ys = half.map((t) => t.y)
    ys.slice(1).forEach((y, i) => expect(y - (ys[i] ?? 0)).toBeGreaterThanOrEqual(11))
  })
})
