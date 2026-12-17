// Earlier conversations (step 12): look at one again (read only), download its transcript or
// delete it. The list is fetched when the panel is opened and when a conversation has ended.
import { useCallback, useEffect, useState } from 'react'
import { ApiError, api } from '../../api/client.ts'
import type { AssistantSession, AssistantSessionDetail } from '../../api/types.ts'
import { useAppStore } from '../../store/appStore.ts'
import { TurnItem } from './Conversation.tsx'
import { Dialog } from './Dialog.tsx'
import { Downloads } from './Downloads.tsx'

const reason = (error: unknown) => (error instanceof ApiError ? error.message : String(error))
const when = (created: string) =>
  new Date(created).toLocaleString('en-GB', { dateStyle: 'medium', timeStyle: 'short' })
const questions = (n: number) => (n === 1 ? '1 question' : `${n} questions`)

const BUTTON =
  'rounded border border-slate-700 px-2 py-1 text-xs font-semibold text-slate-200 hover:bg-slate-800 disabled:opacity-40'

export function PastSessions() {
  const current = useAppStore((s) => s.status?.assistant?.session_id ?? null)
  const pushToast = useAppStore((s) => s.pushToast)
  const [shown, setShown] = useState(false)
  const [sessions, setSessions] = useState<AssistantSession[] | null>(null)
  const [opened, setOpened] = useState<AssistantSessionDetail | null>(null)
  const [deleting, setDeleting] = useState<AssistantSession | null>(null)

  const refresh = useCallback(
    () =>
      api
        .assistantSessions()
        .then(setSessions)
        .catch((error: unknown) => pushToast('error', `No list: ${reason(error)}`)),
    [pushToast],
  )

  useEffect(() => {
    if (shown) void refresh()
  }, [shown, current, refresh])

  const open = async (id: string) => {
    try {
      setOpened(await api.assistantSession(id))
    } catch (error) {
      pushToast('error', `Could not open it: ${reason(error)}`)
    }
  }

  const remove = async (session: AssistantSession) => {
    setDeleting(null)
    try {
      await api.deleteAssistantSession(session.id)
      if (opened?.id === session.id) setOpened(null)
    } catch (error) {
      pushToast('error', `Not deleted: ${reason(error)}`)
    }
    await refresh()
  }

  // an assistant that was started without asking anything is not worth a line
  const list = (sessions ?? []).filter((s) => s.id !== current && (s.questions ?? s.turns) > 0)

  return (
    <section aria-labelledby="past-title" className="rounded-md border border-slate-800 p-4">
      <h3 id="past-title">
        <button
          type="button"
          aria-expanded={shown}
          onClick={() => setShown(!shown)}
          className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wide text-slate-400 hover:text-slate-200"
        >
          <span aria-hidden>{shown ? '▾' : '▸'}</span> Past conversations
        </button>
      </h3>
      {shown && sessions !== null && !list.length && (
        <p className="pt-3 text-sm text-slate-500">No earlier conversations.</p>
      )}
      {shown && list.length > 0 && (
        <ul className="max-h-72 divide-y divide-slate-800 overflow-y-auto pt-2" aria-label="Past conversations">
          {list.map((session) => (
            <li key={session.id} className="flex flex-wrap items-center gap-x-3 gap-y-2 py-2 text-sm">
              <span className="text-slate-200">{when(session.created)}</span>
              <span className="text-slate-400">{questions(session.questions ?? session.turns)}</span>
              <span className="text-xs text-slate-500">
                transcript: {session.transcript ? 'yes' : 'no'}
              </span>
              <span className="ml-auto flex gap-2">
                <button
                  type="button"
                  className={BUTTON}
                  aria-pressed={opened?.id === session.id}
                  onClick={() =>
                    opened?.id === session.id ? setOpened(null) : void open(session.id)
                  }
                >
                  {opened?.id === session.id ? 'Close' : 'Open'}
                </button>
                <Downloads sessionId={session.id} short />
                <button type="button" className={BUTTON} onClick={() => setDeleting(session)}>
                  Delete
                </button>
              </span>
            </li>
          ))}
        </ul>
      )}
      {shown && opened && (
        <div className="mt-4 space-y-3 border-t border-slate-800 pt-4" data-testid="past-session">
          <p className="text-xs text-slate-500">
            Conversation of {when(opened.created)}, read only
          </p>
          <ol className="max-h-[32rem] space-y-4 overflow-y-auto pr-1" aria-label="Past conversation">
            {opened.items.map((turn) => (
              <TurnItem key={turn.id} turn={turn} newest={false} />
            ))}
          </ol>
        </div>
      )}
      {deleting && (
        <Dialog
          title="Delete this conversation?"
          onCancel={() => setDeleting(null)}
          choices={[
            { label: 'Keep it', onChoose: () => setDeleting(null), focus: true },
            { label: 'Delete', onChoose: () => void remove(deleting), kind: 'danger' },
          ]}
        >
          {when(deleting.created)}, {questions(deleting.questions ?? deleting.turns)}. Its text,
          its recordings and its transcript are removed from this computer. This cannot be undone.
        </Dialog>
      )}
    </section>
  )
}
