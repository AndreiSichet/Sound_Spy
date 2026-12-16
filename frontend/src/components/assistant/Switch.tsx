// An on / off switch with its explanation (a button with role="switch": Enter toggles it, so
// Space stays free for push-to-talk).
export function Switch({
  label,
  help,
  checked,
  disabled = false,
  onChange,
}: {
  label: string
  help: string
  checked: boolean
  disabled?: boolean
  onChange?: (checked: boolean) => void
}) {
  return (
    <div className="flex items-start gap-3">
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={label}
        disabled={disabled}
        onClick={() => onChange?.(!checked)}
        className={`mt-0.5 flex h-5 w-9 shrink-0 items-center rounded-full p-0.5 disabled:opacity-40 ${
          checked ? 'justify-end bg-sky-600' : 'justify-start bg-slate-700'
        }`}
      >
        <span aria-hidden className="h-4 w-4 rounded-full bg-white" />
      </button>
      <div>
        <p className="text-sm text-slate-200">{label}</p>
        <p className="text-xs text-slate-500">{help}</p>
      </div>
    </div>
  )
}
