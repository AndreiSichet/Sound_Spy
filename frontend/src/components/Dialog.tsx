// A window over the page: a question that must be answered before going on (step 12), or something
// to read (step 13). The safe choice has the focus,
// Escape means "leave it as it is", and Space presses the focused button here (push-to-talk
// leaves dialogs alone, see useHoldToTalk).
import { useEffect, useId, useRef, type ReactNode } from 'react'

export interface DialogChoice {
  label: string
  onChoose: () => void
  kind?: 'main' | 'danger' | 'plain'
  /** Gets the focus when the dialog opens. */
  focus?: boolean
  disabled?: boolean
}

const STYLE = {
  main: 'bg-emerald-600 hover:bg-emerald-500',
  danger: 'bg-rose-600 hover:bg-rose-500',
  plain: 'border border-slate-700 hover:bg-slate-800',
}

export function Dialog({
  title,
  children,
  choices,
  onCancel,
  wide = false,
}: {
  title: string
  children: ReactNode
  choices: DialogChoice[]
  onCancel: () => void
  /** For lists and tables. */
  wide?: boolean
}) {
  const id = useId()
  const first = useRef<HTMLButtonElement | null>(null)

  useEffect(() => {
    const before = document.activeElement
    first.current?.focus()
    return () => {
      if (before instanceof HTMLElement) before.focus()
    }
  }, [])

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby={id}
      onKeyDown={(event) => {
        if (event.key === 'Escape') onCancel()
      }}
      className="fixed inset-0 z-20 flex items-center justify-center bg-black/60 p-4"
    >
      <div className={`w-full space-y-4 rounded-lg border border-slate-700 bg-slate-900 p-5 ${wide ? 'max-w-3xl' : 'max-w-md'}`}>
        <h3 id={id} className="font-semibold">
          {title}
        </h3>
        <div className="text-sm text-slate-300">{children}</div>
        <div className="flex flex-wrap justify-end gap-2">
          {choices.map(({ label, onChoose, kind = 'plain', focus, disabled }) => (
            <button
              key={label}
              ref={focus ? first : undefined}
              type="button"
              onClick={onChoose}
              disabled={disabled}
              className={`rounded px-3 py-1 text-sm font-semibold disabled:opacity-40 ${STYLE[kind]}`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}
