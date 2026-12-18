// System check, Keys and About at the top of the page (step 13). When the backend is reached, the
// check runs by itself (locally: no request to the internet, no checksums). If something is
// missing that a mode needs, its panel opens, once per browser session for the same problems; a
// mark on the button stays as long as something is not all right.
import { useCallback, useEffect, useState } from 'react'
import { api } from '../../api/client.ts'
import type { SystemCheck as Result } from '../../api/types.ts'
import { ownsTheKey } from '../../hooks/useKeyboardShortcuts.ts'
import { useAppStore } from '../../store/appStore.ts'
import { About } from './About.tsx'
import { Keys } from './Keys.tsx'
import { SystemCheck } from './SystemCheck.tsx'
import { CHECK_STYLE } from './checkStyle.ts'

const SEEN_KEY = 'soundspy.check.seen'
const BUTTON =
  'rounded px-2 py-1 text-sm text-slate-300 hover:bg-slate-900 hover:text-white disabled:opacity-40'

type Panel = 'check' | 'keys' | 'about' | null

const errorsOf = (result: Result) =>
  result.checks
    .filter((c) => c.state === 'error')
    .map((c) => c.id)
    .join(',')

function seen(): string {
  try {
    return sessionStorage.getItem(SEEN_KEY) ?? ''
  } catch {
    return ''
  }
}

export function HeaderMenu() {
  const up = useAppStore((s) => s.backend === 'up')
  const [panel, setPanel] = useState<Panel>(null)
  const [result, setResult] = useState<Result | null>(null)
  const close = useCallback(() => setPanel(null), [])

  useEffect(() => {
    if (!up) return
    let cancelled = false
    api
      .systemCheck(false)
      .then((found) => {
        if (cancelled || !Array.isArray(found?.checks)) return
        setResult(found)
        const errors = errorsOf(found)
        if (errors && errors !== seen()) {
          try {
            sessionStorage.setItem(SEEN_KEY, errors)
          } catch {
            // private mode: it opens again after a reload
          }
          setPanel((now) => now ?? 'check')
        }
      })
      .catch(() => undefined) // the connection indicator already says it
    return () => {
      cancelled = true
    }
  }, [up])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === '?' && !ownsTheKey(event.target)) setPanel((now) => now ?? 'keys')
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const state = result && result.state !== 'ok' ? CHECK_STYLE[result.state] : null
  return (
    <div className="flex items-center gap-1">
      <button type="button" className={BUTTON} disabled={!up} onClick={() => setPanel('check')}>
        System check
        {state && (
          <span className={`ml-1 font-bold ${state.text}`} data-testid="check-mark">
            {state.mark}
            <span className="sr-only"> ({state.word})</span>
          </span>
        )}
      </button>
      <button type="button" className={BUTTON} onClick={() => setPanel('keys')}>
        Keys
      </button>
      <button type="button" className={BUTTON} disabled={!up} onClick={() => setPanel('about')}>
        About
      </button>
      {panel === 'check' && <SystemCheck first={result} onResult={setResult} onClose={close} />}
      {panel === 'keys' && <Keys onClose={close} />}
      {panel === 'about' && <About onClose={close} />}
    </div>
  )
}
