// The conversation (step 09): every question with how it was heard, its audio (enhanced / raw,
// one play position) and its answer (step 10). It follows the text being written, unless the user
// has scrolled up to read something. `TurnItem` also shows past conversations (step 12).
import { memo, useEffect, useRef } from 'react'
import { turnAudioUrl } from '../../api/client.ts'
import type { Turn } from '../../api/types.ts'
import { useAppStore } from '../../store/appStore.ts'
import { ABPlayer } from '../session/ABPlayer.tsx'
import { AnswerView } from './AnswerView.tsx'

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

export const TurnItem = memo(function TurnItem({ turn, newest }: { turn: Turn; newest: boolean }) {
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
      {!failed && <AnswerView turn={turn} newest={newest} />}
    </li>
  )
})

export function Conversation() {
  const turns = useAppStore((s) => s.turns)
  const written = useAppStore((s) => s.liveAnswer?.text.length ?? 0)
  const steps = useAppStore((s) => s.liveAnswer?.steps.length ?? 0)
  const list = useRef<HTMLOListElement | null>(null)
  const follow = useRef(true)
  const count = turns.length

  useEffect(() => {
    follow.current = true // a new question is always shown
  }, [count])

  useEffect(() => {
    if (follow.current && list.current) list.current.scrollTop = list.current.scrollHeight
  }, [turns, written, steps])

  if (!turns.length) {
    return (
      <p className="text-sm text-slate-500" data-testid="conversation-empty">
        Your questions and the answers appear here as text. Your voice stays on this computer; a web
        search sends only a few search words.
      </p>
    )
  }
  return (
    <ol
      ref={list}
      onScroll={({ currentTarget: e }) => {
        follow.current = e.scrollHeight - e.scrollTop - e.clientHeight < 40
      }}
      className="max-h-[32rem] space-y-4 overflow-y-auto pr-1"
      aria-label="Conversation"
    >
      {turns.map((turn, i) => (
        <TurnItem key={turn.id} turn={turn} newest={i === count - 1} />
      ))}
    </ol>
  )
}
