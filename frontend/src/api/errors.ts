// One wording for everything that can go wrong with a request (step 13): the backend's own
// message where it has one, never an exception's name or a stack trace.
import { ApiError } from './client.ts'

export function errorText(error: unknown): string {
  if (error instanceof ApiError) {
    return error.explained
      ? error.message
      : 'Sound Spy had an internal problem. The details are in data/logs/soundspy.log.'
  }
  if (error instanceof TypeError) {
    return 'Sound Spy does not answer. Is its window (start.ps1) still open?' // fetch failed
  }
  return error instanceof Error ? error.message : String(error)
}
