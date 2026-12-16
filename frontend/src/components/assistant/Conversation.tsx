// The conversation (step 09): every question with how it was heard, its audio (enhanced / raw,
// one play position) and, until step 10, a placeholder where the answer will be.
import { useEffect, useRef } from 'react'
import { turnAudioUrl } from '../../api/client.ts'
import type { Turn } from '../../api/types.ts'
import { useAppStore } from '../../store/appStore.ts'
import { ABPlayer } from '../session/ABPlayer.tsx'

const LABELS = { original: 'Raw', processed: 'Enhanced' }

function howHeard(turn: Turn): string {
  if (turn.input === 'text') return 'typed'
  const parts = [`${turn.utterance?.duration_s.toFixed(1) ?? '?'} s of speech`]
  parts.push(turn.enhanced ? 'enhanced' : 'raw microphone')
  if (turn.asr?.latency_s != null) {
    parts.push(`text ${turn.asr.latency_s.toFixed(2)} s after you stopped`)
  }
  if (turn.utterance?.end === 'max_length') parts.push('stopped at the maximum length')
  return parts.join(' · ')
}

function TurnItem({ turn }: { turn: Turn }) {
  const failed = turn.rejected !== null || turn.error !== null
  const audio = turn.audio
  return (
    <li className="space-y-2" data-testid={`turn-${turn.index}`}>
      <div className="ml-auto max-w-[85%] space-y-2 rounded-lg bg-sky-950/60 p-3">
        <p className={failed ? 'text-sm italic text-slate-400' : 'text-sm text-slate-100'}>
          {turn.error ?? (turn.rejected !== null ? "Didn't catch that" : turn.text)}
        </p>
        <p className="text-xs text-slate-500">{howHeard(turn)}</p>
        {audio?.enhanced && audio.raw && (
          <div className="text-xs">
            <ABPlayer
              id={turn.id}
              originalUrl={turnAudioUrl(turn.id, 'raw')}
              processedUrl={turnAudioUrl(turn.id, 'enhanced')}
              duration={turn.utterance?.duration_s ?? 0}
              downloadName={`${turn.id}_enhanced.wav`}
              labels={LABELS}
            />
          </div>
        )}
      </div>
      {!failed && (
        <p className="max-w-[85%] rounded-lg border border-dashed border-slate-700 p-3 text-sm text-slate-500">
          Answers arrive in step 10
        </p>
      )}
    </li>
  )
}

export function Conversation() {
  const turns = useAppStore((s) => s.turns)
  const end = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    end.current?.scrollIntoView?.({ block: 'nearest' })
  }, [turns.length])

  if (!turns.length) {
    return (
      <p className="text-sm text-slate-500" data-testid="conversation-empty">
        Your questions appear here as text. Nothing leaves this computer.
      </p>
    )
  }
  return (
    <>
      <ol className="max-h-[28rem] space-y-4 overflow-y-auto pr-1" aria-label="Conversation">
        {turns.map((turn) => (
          <TurnItem key={turn.id} turn={turn} />
        ))}
      </ol>
      <div ref={end} />
    </>
  )
}
