// The keyboard shortcuts of both tabs in one place (step 13).
import { ASSISTANT_SHORTCUTS } from '../../hooks/useHoldToTalk.ts'
import { SHORTCUTS } from '../../hooks/useKeyboardShortcuts.ts'
import { Dialog } from '../Dialog.tsx'

type Shortcut = { key: string; action: string }

const GROUPS: { title: string; keys: readonly Shortcut[] }[] = [
  { title: 'Sound Focus', keys: SHORTCUTS },
  { title: 'Assistant', keys: ASSISTANT_SHORTCUTS },
  {
    title: 'Everywhere',
    keys: [
      { key: '?', action: 'This list' },
      { key: 'Tab, Enter', action: 'Go to the next button, press it' },
      { key: 'Esc', action: 'Close a window like this one' },
    ],
  },
]

export function Keys({ onClose }: { onClose: () => void }) {
  return (
    <Dialog
      title="Keyboard shortcuts"
      onCancel={onClose}
      choices={[{ label: 'Close', onChoose: onClose, focus: true }]}
    >
      {GROUPS.map(({ title, keys }) => (
        <section key={title} className="mb-3">
          <h4 className="mb-1 font-medium text-slate-100">{title}</h4>
          <dl className="space-y-1">
            {keys.map(({ key, action }) => (
              <div key={key} className="grid grid-cols-[6rem_1fr] items-baseline gap-2">
                <dt>
                  <kbd className="rounded border border-slate-700 px-1 text-xs">{key}</kbd>
                </dt>
                <dd>{action}</dd>
              </div>
            ))}
          </dl>
        </section>
      ))}
      <p className="text-xs text-slate-500">
        While you type in a text field the keys write letters, as usual.
      </p>
    </Dialog>
  )
}
