// The hold-to-talk button and what the assistant is doing (step 09), in words:
// Ready / Listening (with the live level) / Transcribing / Answering / Speaking (step 12) /
// Didn't catch that.
import type { HoldToTalk } from '../../hooks/useHoldToTalk.ts'
import { useAppStore } from '../../store/appStore.ts'
import { LevelBar } from './LevelBar.tsx'
import { phaseOf, type Phase } from './phase.ts'

const TEXT: Record<Phase, string> = {
  off: 'Press Start to talk',
  ready: 'Ready: hold the button or Space and speak',
  listening: 'Listening… let go when you are done',
  transcribing: 'Transcribing…',
  answering: 'Answering… hold to ask something else',
  speaking: 'Speaking… hold to interrupt and talk',
  rejected: "Didn't catch that. Hold and try again",
}

export function PushToTalk({ ready, hold }: { ready: boolean; hold: HoldToTalk }) {
  const ptt = useAppStore((s) => s.ptt)
  const last = useAppStore((s) => s.turns.at(-1))
  const maxSeconds = useAppStore((s) => s.config?.assistant_max_s ?? 30)
  const answering = useAppStore((s) => s.liveAnswer !== null)
  const speaking = useAppStore((s) => s.voice.state === 'speaking')
  const phase = phaseOf(ready, hold.held, ptt.state, last, answering, speaking)
  const listening = phase === 'listening'

  return (
    <div className="flex flex-col items-center gap-3">
      <button
        type="button"
        disabled={!ready}
        aria-pressed={hold.held}
        aria-label="Hold to talk"
        title={`Hold while you speak (at most ${maxSeconds} s); Space does the same`}
        onPointerDown={(event) => {
          if (event.button !== 0) return // the main mouse button, a finger or a pen
          // keep getting the events when the pointer slides off the button while held
          event.currentTarget.setPointerCapture?.(event.pointerId)
          hold.press()
        }}
        onPointerUp={hold.release}
        onPointerCancel={hold.release}
        onLostPointerCapture={hold.release}
        onContextMenu={(event) => event.preventDefault()} // a long touch is not a menu
        className={`flex h-32 w-32 touch-none select-none items-center justify-center rounded-full border-4 text-center text-sm font-semibold transition-colors disabled:opacity-40 ${
          listening
            ? 'border-emerald-300 bg-emerald-600 text-white'
            : 'border-sky-500 bg-sky-900/50 text-sky-100 hover:bg-sky-900'
        }`}
      >
        {listening ? 'Listening' : 'Hold to talk'}
      </button>
      <div className="w-48">
        <LevelBar active={listening} />
      </div>
      <p
        role="status"
        aria-live="polite"
        data-testid="ptt-state"
        data-phase={phase}
        className={`text-center text-sm ${
          phase === 'rejected'
            ? 'text-amber-300'
            : listening
              ? 'text-emerald-300'
              : 'text-slate-300'
        }`}
      >
        {TEXT[phase]}
        {ptt.pending > 1 ? ` (${ptt.pending} in the queue)` : ''}
      </p>
    </div>
  )
}
