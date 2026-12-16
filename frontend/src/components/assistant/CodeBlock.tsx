// A block of code in an answer (step 10): its language, scrolling, and a button that copies it.
import { useEffect, useRef, useState, type ReactNode } from 'react'

export function CodeBlock({ language, children }: { language: string; children: ReactNode }) {
  const code = useRef<HTMLPreElement | null>(null)
  const [state, setState] = useState<'idle' | 'copied' | 'failed'>('idle')

  useEffect(() => {
    if (state === 'idle') return
    const timer = setTimeout(() => setState('idle'), 1500)
    return () => clearTimeout(timer)
  }, [state])

  const copy = async () => {
    try {
      await navigator.clipboard.writeText((code.current?.textContent ?? '').replace(/\n$/, ''))
      setState('copied')
    } catch {
      setState('failed') // the browser refused: select and copy by hand
    }
  }

  return (
    <div className="my-2 overflow-hidden rounded border border-slate-700 bg-slate-950">
      <div className="flex items-center justify-between border-b border-slate-800 px-3 py-1 text-xs text-slate-400">
        <span>{language || 'code'}</span>
        <button
          type="button"
          onClick={() => void copy()}
          className="rounded px-2 py-0.5 text-slate-200 hover:bg-slate-800"
        >
          {state === 'copied' ? 'Copied' : state === 'failed' ? 'Could not copy' : 'Copy'}
        </button>
      </div>
      <pre ref={code} className="overflow-x-auto p-3 font-mono text-xs leading-relaxed">
        {children}
      </pre>
    </div>
  )
}
