// Where an answer comes from (step 11): the numbered pages, matching the [n] in the text, or
// "this computer". Pages that were read but not named in the answer are shown as such. The links
// open in a new tab, only when clicked, and do not tell the page where the click came from. Since
// step 12 a figure that stands on none of the pages is already replaced in the answer; the amber
// line says which.
import type { Answer } from '../../api/types.ts'

export function Sources({ answer }: { answer: Answer }) {
  const pages = (answer.sources ?? []).filter((s) => s.url)
  const local =
    answer.sources?.some((s) => !s.url) || (answer.route?.used ?? []).includes('system')
  const unfounded = answer.unfounded ?? []
  if (!pages.length && !local) return null
  return (
    <div className="border-t border-slate-800 pt-2 text-xs text-slate-400" data-testid="sources">
      {local && <p>Source: this computer</p>}
      {pages.length > 0 && (
        <>
          <p className="font-semibold text-slate-300">Sources</p>
          {answer.citations === 'program' && (
            <p>The answer did not name its sources; the numbers were added by comparing the texts.</p>
          )}
          {answer.citations === 'none' && unfounded.length === 0 && (
            <p>The answer names none of these pages: check it before you rely on it.</p>
          )}
          {unfounded.length > 0 && (
            <p className="text-amber-300" role="note">
              Taken out of the answer, because none of these pages says it: {unfounded.join(', ')}
            </p>
          )}
          <ol className="mt-1 space-y-1" aria-label="Sources">
            {pages.map((source) => (
              <li key={source.number} className="flex gap-2" data-cited={source.cited}>
                <span className="w-5 shrink-0 text-right text-slate-500">[{source.number}]</span>
                <span className="min-w-0">
                  <a
                    href={source.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className={`break-words underline ${source.cited ? 'text-sky-300' : 'text-slate-400'}`}
                  >
                    {source.title}
                  </a>{' '}
                  <span className="text-slate-500">
                    {source.domain}
                    {!source.cited && ' · found, not used in the text'}
                  </span>
                </span>
              </li>
            ))}
          </ol>
        </>
      )}
    </div>
  )
}
