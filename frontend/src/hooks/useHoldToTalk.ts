// Push-to-talk (step 09): one "held" state for the button (mouse, touch, pen) and for Space.
//
// Space works while the Assistant tab is open and no text field has the focus; a focused button
// does not swallow it (after playing a turn, Space should simply talk again; Enter still presses
// buttons); only a dialog keeps its keys (step 12). Key repeat is ignored. Whatever happens to the page while holding (another window
// comes to the front, the tab is hidden or left, the button becomes unusable), the recording is
// ended: a lost key-up must not leave the microphone recording.
import { useCallback, useEffect, useRef, useState } from 'react'
import { pressToTalk, releaseToTalk } from '../components/assistant/actions.ts'

export const ASSISTANT_SHORTCUTS = [
  { key: 'Space', action: 'Hold it to talk, let go to ask' },
] as const

function isTextField(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  if (target instanceof HTMLInputElement) {
    return !['button', 'checkbox', 'radio', 'range', 'submit', 'reset'].includes(target.type)
  }
  return (
    target instanceof HTMLTextAreaElement ||
    target instanceof HTMLSelectElement ||
    target.isContentEditable
  )
}

const inDialog = (target: EventTarget | null) =>
  target instanceof Element && target.closest('[role="dialog"]') !== null

export interface HoldToTalk {
  held: boolean
  press: () => void
  release: () => void
}

export function useHoldToTalk(ready: boolean): HoldToTalk {
  const [held, setHeld] = useState(false)
  const down = useRef(false)

  const press = useCallback(() => {
    if (!ready || down.current) return
    down.current = true
    setHeld(true)
    pressToTalk()
  }, [ready])

  const release = useCallback(() => {
    if (!down.current) return
    down.current = false
    setHeld(false)
    releaseToTalk()
  }, [])

  useEffect(() => {
    if (!ready) release()
  }, [ready, release])

  useEffect(() => {
    const isSpace = (event: KeyboardEvent) => event.key === ' ' || event.code === 'Space'
    const onDown = (event: KeyboardEvent) => {
      if (!isSpace(event) || isTextField(event.target) || inDialog(event.target)) return
      if (event.ctrlKey || event.altKey || event.metaKey) return
      event.preventDefault() // no page scroll, no click of a focused button
      if (!event.repeat) press()
    }
    const onUp = (event: KeyboardEvent) => {
      if (!isSpace(event)) return
      if (down.current) event.preventDefault()
      release()
    }
    const onHidden = () => {
      if (document.hidden) release()
    }
    window.addEventListener('keydown', onDown)
    window.addEventListener('keyup', onUp)
    window.addEventListener('blur', release)
    document.addEventListener('visibilitychange', onHidden)
    return () => {
      window.removeEventListener('keydown', onDown)
      window.removeEventListener('keyup', onUp)
      window.removeEventListener('blur', release)
      document.removeEventListener('visibilitychange', onHidden)
      release() // the tab was left while holding
    }
  }, [press, release])

  return { held, press, release }
}
