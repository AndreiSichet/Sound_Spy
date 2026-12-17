// The transcript of a conversation as a file (step 12): PDF for reading and printing, Markdown
// for everything else.
import { useState } from 'react'
import { ApiError, api } from '../../api/client.ts'
import { useAppStore } from '../../store/appStore.ts'

const KINDS = [
  { kind: 'pdf', label: 'PDF' },
  { kind: 'md', label: 'Markdown' },
] as const

export function Downloads({
  sessionId,
  disabled = false,
  short = false,
}: {
  sessionId: string | null
  disabled?: boolean
  /** "PDF" instead of "Download PDF" (in a list, where the row says what it is). */
  short?: boolean
}) {
  const [making, setMaking] = useState<string | null>(null)
  const pushToast = useAppStore((s) => s.pushToast)

  const fetchFile = async (kind: 'pdf' | 'md') => {
    if (!sessionId) return
    setMaking(kind)
    try {
      await api.downloadTranscript(sessionId, kind)
    } catch (error) {
      pushToast('error', `No download: ${error instanceof ApiError ? error.message : String(error)}`)
    } finally {
      setMaking(null)
    }
  }

  return (
    <>
      {KINDS.map(({ kind, label }) => (
        <button
          key={kind}
          type="button"
          disabled={disabled || !sessionId || making !== null}
          onClick={() => void fetchFile(kind)}
          aria-label={`Download ${label}`}
          className="rounded border border-slate-700 px-2 py-1 text-xs font-semibold text-slate-200 hover:bg-slate-800 disabled:opacity-40"
        >
          {making === kind ? 'Preparing…' : short ? label : `Download ${label}`}
        </button>
      ))}
    </>
  )
}
