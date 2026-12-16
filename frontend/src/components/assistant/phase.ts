// What the assistant is doing, for the page (step 09).
import type { PushToTalkState, Turn } from '../../api/types.ts'

export type Phase = 'off' | 'ready' | 'listening' | 'transcribing' | 'rejected'

/** `held` (this page's own button) counts at once, before the backend has answered. */
export function phaseOf(
  ready: boolean,
  held: boolean,
  state: PushToTalkState,
  last: Turn | undefined,
): Phase {
  if (!ready) return 'off'
  if (held || state === 'listening') return 'listening'
  if (state === 'transcribing') return 'transcribing'
  return last?.rejected || last?.error ? 'rejected' : 'ready'
}
