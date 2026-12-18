// The System check (step 13): what `soundspy doctor` lists, with the exact fix under everything
// that is not all right.
import { useState } from 'react'
import { api } from '../../api/client.ts'
import { errorText } from '../../api/errors.ts'
import type { Check, CheckState, SystemCheck as Result } from '../../api/types.ts'
import { Dialog } from '../Dialog.tsx'
import { CHECK_STYLE } from './checkStyle.ts'

const RANK: Record<CheckState, number> = { error: 0, warning: 1, ok: 2 }

function summary({ checks }: Result): string {
  const count = (state: CheckState) => checks.filter((c) => c.state === state).length
  const [errors, warnings] = [count('error'), count('warning')]
  if (!errors && !warnings) return 'Everything Sound Spy needs is there.'
  const parts = [
    errors && `${errors} ${errors === 1 ? 'problem' : 'problems'}`,
    warnings && `${warnings} ${warnings === 1 ? 'warning' : 'warnings'}`,
  ].filter(Boolean)
  return `${parts.join(' and ')}; ${count('ok')} of ${checks.length} checks are OK.`
}

function Line({ check }: { check: Check }) {
  const { mark, word, text } = CHECK_STYLE[check.state]
  return (
    <li className="grid grid-cols-[1.25rem_1fr] gap-x-2 py-2" data-testid={`check-${check.id}`}>
      <span className={`text-center font-bold ${text}`} role="img" aria-label={word}>
        {mark}
      </span>
      <div className="min-w-0">
        <p className="break-words">
          <span className="font-medium text-slate-100">{check.title}:</span>{' '}
          <span className="text-slate-400">{check.text}</span>
        </p>
        {check.state !== 'ok' && check.fix.length > 0 && (
          <ol className="mt-1 space-y-1">
            {check.fix.map((step) => (
              <li key={step} className="break-words rounded bg-slate-950 px-2 py-1 text-slate-200">
                {step}
              </li>
            ))}
          </ol>
        )}
      </div>
    </li>
  )
}

export function SystemCheck({
  first,
  onResult,
  onClose,
}: {
  /** What the automatic check found; it opens the panel if something is missing. */
  first: Result | null
  onResult: (result: Result) => void
  onClose: () => void
}) {
  const [result, setResult] = useState(first)
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState('')

  const run = async () => {
    setBusy(true)
    setProblem('')
    try {
      const found = await api.systemCheck(true)
      setResult(found)
      onResult(found)
    } catch (error) {
      setProblem(errorText(error))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog
      title="System check"
      wide
      onCancel={onClose}
      choices={[
        { label: 'Close', onChoose: onClose, focus: true },
        {
          label: busy ? 'Checking…' : 'Check everything',
          onChoose: () => void run(),
          kind: 'main',
          disabled: busy,
        },
      ]}
    >
      <p role="status" aria-live="polite">
        {problem || (result ? summary(result) : busy ? 'Checking…' : 'Nothing has been checked yet.')}
      </p>
      {result && (
        <ul className="mt-2 max-h-[60vh] divide-y divide-slate-800 overflow-y-auto pr-1" aria-label="Checks">
          {[...result.checks]
            .sort((a, b) => RANK[a.state] - RANK[b.state])
            .map((check) => (
              <Line key={check.id} check={check} />
            ))}
        </ul>
      )}
      <p className="mt-2 text-xs text-slate-500">
        “Check everything” also compares the model files with their checksums and asks the search
        services whether they are there. The same list on the command line: soundspy doctor
      </p>
    </Dialog>
  )
}
