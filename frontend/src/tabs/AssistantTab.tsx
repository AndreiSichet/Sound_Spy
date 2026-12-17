// Tab 2, "Assistant": speak a question while holding the button (or Space), see it as text (step
// 09) and read the answer of a local language model while it is written (step 10). The voice goes
// through Sound Focus's speech enhancement first; the models run on this computer. For an answer it
// may look at this computer's state or search the web (step 11). It can read its answers aloud and
// keep a transcript; earlier conversations can be opened, downloaded and deleted (step 12).
import { useEffect, useState } from 'react'
import { ApiError, api } from '../api/client.ts'
import { assistantActive } from '../api/target.ts'
import { Conversation } from '../components/assistant/Conversation.tsx'
import { PastSessions } from '../components/assistant/PastSessions.tsx'
import { PushToTalk } from '../components/assistant/PushToTalk.tsx'
import { QuestionBox } from '../components/assistant/QuestionBox.tsx'
import { SpeechControls } from '../components/assistant/SpeechControls.tsx'
import { Switch } from '../components/assistant/Switch.tsx'
import { TranscriptControls } from '../components/assistant/TranscriptControls.tsx'
import { WebChoice } from '../components/assistant/WebChoice.tsx'
import { newConversation, stopAnswer, switchEnhancement } from '../components/assistant/actions.ts'
import { liveFrames } from '../components/viz/liveFrames.ts'
import { useHoldToTalk } from '../hooks/useHoldToTalk.ts'
import { useAppStore } from '../store/appStore.ts'

function errorText(error: unknown): string {
  return error instanceof ApiError ? error.message : String(error)
}

/** "Preparing models: loading the language model (3/3)" -> "Preparing the language model… (3/3)" */
function preparingText(message: string | undefined): string {
  const step = /loading (.+?)( \(\d+\/\d+\))?$/.exec(message ?? '')
  return step ? `Preparing ${step[1]}…${step[2] ?? ''}` : 'Preparing models…'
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

/** Why there are no answers (Ollama is not running, the model is not installed) and what helps. */
function LanguageModelNote() {
  const llm = useAppStore((s) => s.status?.assistant?.llm)
  if (!llm?.message) return null
  return (
    <p className="rounded bg-amber-950/40 p-3 text-sm text-amber-300" role="note" data-testid="llm-note">
      {llm.message}
    </p>
  )
}

function ConversationButtons({ ready }: { ready: boolean }) {
  const answering = useAppStore((s) => s.liveAnswer !== null)
  const empty = useAppStore((s) => s.turns.length === 0)
  const style = 'rounded border px-3 py-1 text-xs font-semibold disabled:opacity-40'
  return (
    <div className="flex gap-2">
      {answering && (
        <button
          type="button"
          onClick={stopAnswer}
          className={`${style} border-rose-700 text-rose-200 hover:bg-rose-950`}
        >
          Stop answering
        </button>
      )}
      <button
        type="button"
        onClick={newConversation}
        disabled={!ready || empty}
        title="Start again: the assistant forgets what was said. The old conversation stays stored."
        className={`${style} border-slate-700 text-slate-200 hover:bg-slate-800`}
      >
        New conversation
      </button>
    </div>
  )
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
      {model?.asr_device && model.llm?.model && ` · answers: ${model.llm.model}`}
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
        : preparingText(status?.message)
      : focusRuns
        ? 'Sound Focus is using the microphone; Start switches to the Assistant'
        : 'idle'

  return (
    <section className="space-y-5">
      <header>
        <h2 className="text-lg font-semibold">Ask with your voice</h2>
        <p className="text-sm text-slate-400">
          Hold the button, ask in English, let go. Your voice is separated from the room first; a
          language model on this computer writes the answer. It can look up facts about this
          computer and search the web; it can still be wrong, so check the sources.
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
          <SpeechControls />
          <TranscriptControls />
        </section>

        <section
          aria-labelledby="conversation-title"
          className="space-y-4 rounded-md border border-slate-800 p-4"
        >
          <div className="flex min-h-7 items-center justify-between gap-3">
            <h3
              id="conversation-title"
              className="text-sm font-semibold uppercase tracking-wide text-slate-400"
            >
              Conversation
            </h3>
            <ConversationButtons ready={ready} />
          </div>
          <Conversation />
          <LanguageModelNote />
          <WebChoice />
          <QuestionBox ready={ready} />
          <LatencyLine />
        </section>
      </div>
      <PastSessions />
    </section>
  )
}
