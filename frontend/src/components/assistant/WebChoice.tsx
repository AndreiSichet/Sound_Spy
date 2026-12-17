// Whether the next question may, must or must not be answered with a web search (step 11). It
// stays where the user put it. Shown only when the backend can search.
import type { WebChoice as Choice } from '../../api/types.ts'
import { useAppStore } from '../../store/appStore.ts'

const CHOICES: { value: Choice; label: string; help: string }[] = [
  {
    value: 'auto',
    label: 'Auto',
    help: 'Searches when the question needs something recent or exact, or when you say "search".',
  },
  { value: 'on', label: 'Search the web', help: 'Searches for every question.' },
  { value: 'off', label: "Don't search", help: 'Answers without the internet.' },
]

export function WebChoice() {
  const available = useAppStore((s) => s.status?.assistant?.llm?.web_search ?? false)
  const web = useAppStore((s) => s.web)
  const setWeb = useAppStore((s) => s.setWeb)
  if (!available) return null
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs">
      <div
        role="radiogroup"
        aria-label="Web search"
        className="flex overflow-hidden rounded border border-slate-700"
      >
        {CHOICES.map(({ value, label, help }) => (
          <label
            key={value}
            title={help}
            className={`cursor-pointer px-3 py-1 font-semibold focus-within:outline focus-within:outline-2 focus-within:-outline-offset-2 focus-within:outline-sky-400 ${
              web === value ? 'bg-sky-800 text-white' : 'text-slate-300 hover:bg-slate-800'
            }`}
          >
            <input
              type="radio"
              name="web-search"
              value={value}
              checked={web === value}
              onChange={() => setWeb(value)}
              className="sr-only"
            />
            {label}
          </label>
        ))}
      </div>
      <p className="text-slate-500">{CHOICES.find((c) => c.value === web)!.help}</p>
    </div>
  )
}
