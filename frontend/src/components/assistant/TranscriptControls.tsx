// Transcript mode (step 12): keeps a readable record of the conversation next to the stored
// turns. Switched on in the middle of a conversation it asks about the earlier questions.
import { useState } from 'react'
import { useAppStore } from '../../store/appStore.ts'
import { switchTranscript } from './actions.ts'
import { Dialog } from '../Dialog.tsx'
import { Downloads } from './Downloads.tsx'
import { Switch } from './Switch.tsx'

export function TranscriptControls() {
  const enabled = useAppStore((s) => s.transcript)
  const first = useAppStore((s) => s.status?.assistant?.transcript?.first ?? 1)
  const open = useAppStore((s) => s.status?.assistant != null)
  const sessionId = useAppStore((s) => s.turnsSession)
  const asked = useAppStore((s) => s.turns.some((t) => t.text && !t.rejected && !t.error))
  const [asking, setAsking] = useState(false)

  const turnOn = (includeEarlier: boolean) => {
    setAsking(false)
    switchTranscript(true, includeEarlier)
  }

  return (
    <div className="space-y-3">
      <Switch
        label="Transcript mode"
        help={
          enabled && open && first > 1
            ? `Writes the conversation down, from question ${first} on.`
            : 'Writes the conversation down: questions, answers and sources, in one file.'
        }
        checked={enabled}
        onChange={(on) => {
          if (!on) switchTranscript(false, true)
          else if (open && asked) setAsking(true)
          else turnOn(true)
        }}
      />
      {asked && (
        <div className="flex flex-wrap gap-2 pl-12">
          <Downloads sessionId={sessionId} />
        </div>
      )}
      {asking && (
        <Dialog
          title="Include the earlier questions of this conversation?"
          onCancel={() => setAsking(false)}
          choices={[
            { label: 'Cancel', onChoose: () => setAsking(false) },
            { label: 'From now on', onChoose: () => turnOn(false) },
            { label: 'Yes', onChoose: () => turnOn(true), kind: 'main', focus: true },
          ]}
        >
          The transcript can start at the first question, or with your next one.
        </Dialog>
      )}
    </div>
  )
}
