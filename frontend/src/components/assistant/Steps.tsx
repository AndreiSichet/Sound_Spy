// What is being done for an answer (step 11), one line each: "Checking system info (GPU)…",
// "Searching the web: …", "Reading 3 pages…", with a sign for running, done and failed.
import type { AnswerStep } from '../../api/types.ts'

const SIGN = { running: '…', done: '✓', failed: '✗' }
const SAID = { running: 'in progress', done: 'done', failed: 'failed' }

export function Steps({ steps }: { steps: AnswerStep[] }) {
  if (!steps.length) return null
  return (
    <ul className="space-y-1 text-xs text-slate-400" aria-label="What was done for the answer" data-testid="steps">
      {steps.map((step) => (
        <li key={step.id} className="flex gap-2" data-state={step.state}>
          <span
            role="img"
            aria-label={SAID[step.state]}
            className={`w-3 shrink-0 text-center ${
              step.state === 'running'
                ? 'animate-pulse text-sky-300'
                : step.state === 'failed'
                  ? 'text-amber-300'
                  : 'text-emerald-400'
            }`}
          >
            {SIGN[step.state]}
          </span>
          <span className="min-w-0 break-words">
            {step.text}
            {step.elapsed_s != null && step.elapsed_s >= 0.05 && (
              <span className="text-slate-500"> · {step.elapsed_s.toFixed(1)} s</span>
            )}
          </span>
        </li>
      ))}
    </ul>
  )
}
