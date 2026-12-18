import type { CheckState } from '../../api/types.ts'

/** How a state of the health check looks and what it is called (never colour alone). */
export const CHECK_STYLE: Record<CheckState, { mark: string; word: string; text: string }> = {
  ok: { mark: '✓', word: 'OK', text: 'text-emerald-300' },
  warning: { mark: '!', word: 'Warning', text: 'text-amber-300' },
  error: { mark: '✕', word: 'Error', text: 'text-rose-300' },
}
