// Tab 2, "Assistant" (step 09): speak a question while holding the button (or Space), see it as
// text. The voice goes through Sound Focus's speech enhancement first; everything runs on this
// computer. Answers (step 10), spoken answers and transcripts (step 12) come later: their places
// are already here, disabled.
import { useEffect, useState } from 'react'
import { ApiError, api } from '../api/client.ts'
import { assistantActive } from '../api/target.ts'
import { Conversation } from '../components/assistant/Conversation.tsx'
import { PushToTalk } from '../components/assistant/PushToTalk.tsx'
import { QuestionBox } from '../components/assistant/QuestionBox.tsx'
import { Switch } from '../components/assistant/Switch.tsx'
import { switchEnhancement } from '../components/assistant/actions.ts'
import { liveFrames } from '../components/viz/liveFrames.ts'
import { useHoldToTalk } from '../hooks/useHoldToTalk.ts'
import { useAppStore } from '../store/appStore.ts'

function errorText(error: unknown): string {
  return error instanceof ApiError ? error.message : String(error)
}

/** After a reload the page gets the running session's earlier turns from the backend. */
function useStoredTurns(sessionId: string | undefined, turns: number): void {
  useEffect(() => {
    const store = useAppStore.getState()
    if (!sessionId || store.turnsSession === sessionId) return
    store.setTurns(sessionId, [])
    if (turns === 0) return
    api
      .assistantSession(sessionId)
      .then((detail) => {
        const now = useAppStore.getState()
        if (now.turnsSession === sessionId && now.turns.length < detail.items.length) {
          now.setTurns(sessionId, detail.items)
        }
      })
      .catch(() => undefined) // nothing stored yet
  }, [sessionId, turns])
}

function LatencyLine() {
  const last = useAppStore((s) => s.turns.filter((t) => t.asr?.latency_s != null).at(-1))
  const model = useAppStore((s) => s.status?.assistant)
  if (!last?.asr && !model?.asr_device) return null
  return (
    <p className="text-xs text-slate-500" data-testid="assistant-latency">
      {last?.asr?.latency_s != null && (
        <>
          Last question: text {last.asr.latency_s.toFixed(2)} s after you let go (recognition{' '}
          {last.asr.elapsed_s.toFixed(2)} s){model ? ' · ' : ''}
        </>
      )}
      {model?.asr_device &&
        `Whisper ${model.asr_model} on the ${model.asr_device === 'cuda' ? 'graphics card' : 'processor'}`}
    </p>
  )
}

export function AssistantTab() {
  const status = useAppStore((s) => s.status)
  const backend = useAppStore((s) => s.backend)
  const config = useAppStore((s) => s.config)
  const setStatus = useAppStore((s) => s.setStatus)
  const pushToast = useAppStore((s) => s.pushToast)
  const [busy, setBusy] = useState(false)
  const [chosen, setChosen] = useState<boolean | null>(null)

  const active = assistantActive(status)
  const ready = active && status?.state === 'running'
  const focusRuns =
    !active && (status?.state === 'running' || status?.state === 'warming')
  const failed = status?.mode === 'assistant' && status.state === 'error'
  const mode = config?.modes.find((m) => m.mode === 'assistant')
  const unavailable = mode?.available === false ? (mode.reason ?? 'not available') : null
  const enhancement = chosen ?? status?.assistant?.enhancement ?? config?.assistant_enhancement ?? true
  const hold = useHoldToTalk(ready)
  useStoredTurns(status?.assistant?.session_id, status?.assistant?.turns ?? 0)

  const run = async (action: () => Promise<void>, what: string) => {
    setBusy(true)
    try {
      await action()
    } catch (error) {
      pushToast('error', `Could not ${what}: ${errorText(error)}`)
    } finally {
      setBusy(false)
    }
  }
  const start = () =>
    run(async () => {
      if (focusRuns) await api.stopSession() // one session at a time: the microphone moves here
      liveFrames.reset()
      const store = useAppStore.getState()
      store.setTurns(null, [])
      store.setPtt({ state: 'idle', pending: 0, message: '' })
      setStatus(await api.startSession({ mode: 'assistant', source: { type: 'mic' } }))
    }, 'start')
  const stop = () => run(async () => setStatus(await api.stopSession()), 'stop')

  const stateText = failed
    ? `error – ${status?.message ?? ''}`
    : active
      ? ready
        ? 'running'
        : `Preparing models…${status?.message && status.message !== 'preparing' ? ` ${status.message}` : ''}`
      : focusRuns
        ? 'Sound Focus is using the microphone; Start switches to the Assistant'
        : 'idle'

  return (
    <section className="space-y-5">
      <header>
        <h2 className="text-lg font-semibold">Ask with your voice</h2>
        <p className="text-sm text-slate-400">
          Hold the button, ask in English, let go. Your voice is separated from the room first;
          everything runs on this computer.
        </p>
      </header>

      <section
        aria-label="Assistant session"
        className="flex flex-wrap items-center gap-3 rounded-md border border-slate-800 p-4"
      >
        <button
          type="button"
          onClick={() => void (active ? stop() : start())}
          disabled={busy || backend !== 'up' || (!active && unavailable !== null)}
          className={`rounded-md px-4 py-2 text-sm font-semibold disabled:opacity-50 ${
            active ? 'bg-rose-600 hover:bg-rose-500' : 'bg-emerald-600 hover:bg-emerald-500'
          }`}
        >
          {active ? 'Stop' : failed ? 'Restart' : 'Start'}
        </button>
        <span
          role="status"
          aria-live="polite"
          data-testid="assistant-state"
          className={`text-sm ${
            failed ? 'text-rose-300' : ready ? 'text-emerald-300' : active ? 'text-sky-300' : 'text-slate-400'
          }`}
        >
          {stateText}
        </span>
        {unavailable && !active && (
          <p className="w-full text-sm text-amber-300" role="note">
            The assistant cannot start: {unavailable}
          </p>
        )}
      </section>

      <div className="grid gap-5 lg:grid-cols-[18rem_1fr]">
        <section
          aria-label="Talk"
          className="space-y-5 rounded-md border border-slate-800 p-4"
        >
          <PushToTalk ready={ready} hold={hold} />
          <Switch
            label="Enhance my voice"
            help="Recognise your voice after Sound Focus has turned the room down. Off: the raw microphone."
            checked={enhancement}
            onChange={(on) => {
              setChosen(on)
              switchEnhancement(on)
            }}
          />
          <Switch label="Speak answers" help="Arrives in step 12" checked={false} disabled />
          <Switch label="Transcript mode" help="Arrives in step 12" checked={false} disabled />
        </section>

        <section
          aria-labelledby="conversation-title"
          className="space-y-4 rounded-md border border-slate-800 p-4"
        >
          <h3
            id="conversation-title"
            className="text-sm font-semibold uppercase tracking-wide text-slate-400"
          >
            Conversation
          </h3>
          <Conversation />
          <QuestionBox ready={ready} />
          <LatencyLine />
        </section>
      </div>
    </section>
  )
}
