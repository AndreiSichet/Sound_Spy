// The answer below a question (step 10): Thinking…, the text while it is written, then the
// finished, stopped or failed answer with its figures. Step 11: above it what is being done
// (looking at this computer, searching, reading), below it where the facts come from.
import type { Answer, AnswerStep, ToolCall, Turn } from '../../api/types.ts'
import { useAppStore } from '../../store/appStore.ts'
import { Markdown } from './Markdown.tsx'
import { Sources } from './Sources.tsx'
import { Steps } from './Steps.tsx'

function figures(answer: Answer): string {
  const { question_to_first_token_s: first, tokens_per_s: speed } = answer.timings
  const parts = [answer.model]
  if (first != null) parts.push(`first word after ${first.toFixed(1)} s`)
  if (speed != null) parts.push(`${speed.toFixed(0)} tokens/s`)
  if (answer.cut_off) parts.push('stopped at the maximum length')
  const forgotten = answer.memory.dropped
  if (forgotten > 0) {
    parts.push(`the first ${forgotten === 1 ? 'question' : `${forgotten} questions`} no longer remembered`)
  }
  return parts.join(' · ')
}

const BOX = 'max-w-[85%] rounded-lg p-3'

/** The stored answer's tool calls as the lines that were shown while it was made. */
function stepsOf(calls: ToolCall[] = []): AnswerStep[] {
  return calls
    .filter((call) => call.display)
    .map((call, i) => ({
      id: String(i),
      kind: call.name,
      text: call.display,
      state: call.ok ? 'done' : 'failed',
      elapsed_s: call.seconds,
    }))
}

function Finished({ answer, index }: { answer: Answer; index: number }) {
  return (
    <div
      className={`${BOX} space-y-2 ${answer.state === 'error' ? 'bg-amber-950/40' : 'bg-slate-900'}`}
      data-testid={`answer-${index}`}
      data-state={answer.state}
    >
      <Steps steps={stepsOf(answer.tool_calls)} />
      {answer.text && <Markdown text={answer.text} sources={answer.sources} />}
      {answer.state === 'error' && (
        <p className="text-sm text-amber-300" role="note">
          {answer.error ?? 'There is no answer.'}
        </p>
      )}
      {answer.state === 'interrupted' && <p className="text-sm italic text-slate-400">Stopped</p>}
      {answer.text && <Sources answer={answer} />}
      {answer.state !== 'error' && answer.text && (
        <p className="text-xs text-slate-500" title="From letting go of the button, or pressing Ask">
          {figures(answer)}
        </p>
      )}
    </div>
  )
}

export function AnswerView({ turn, newest }: { turn: Turn; newest: boolean }) {
  const live = useAppStore((s) => (s.liveAnswer?.turnId === turn.id ? s.liveAnswer : null))
  const llm = useAppStore((s) => s.status?.assistant?.llm)

  if (turn.answer) return <Finished answer={turn.answer} index={turn.index} />
  if (live?.text) {
    return (
      <div
        className={`${BOX} space-y-2 bg-slate-900`}
        data-testid={`answer-${turn.index}`}
        data-state="writing"
      >
        <Steps steps={live.steps} />
        {!live.whole && <p className="text-sm text-slate-500">…</p>}
        <Markdown text={live.text} sources={live.sources} />
      </div>
    )
  }
  if (live || (newest && llm && llm.state !== 'off')) {
    return (
      <div
        className={`${BOX} space-y-2 bg-slate-900 text-sm text-slate-400`}
        data-testid={`answer-${turn.index}`}
        data-state="thinking"
      >
        {live && <Steps steps={live.steps} />}
        {!live?.steps.some((s) => s.state === 'running') && <p>Thinking…</p>}
      </div>
    )
  }
  return null // no language model, or a question that was never put to it
}
