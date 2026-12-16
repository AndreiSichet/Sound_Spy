// What the Assistant tab asks of the backend (step 09): over the WebSocket (lowest delay), or
// with the same REST action when it is not connected. Failures become a notice.
import { ApiError, api } from '../../api/client.ts'
import type { AssistantMessage, EngineStatus } from '../../api/types.ts'
import { sendAssistant } from '../../hooks/useSessionSocket.ts'
import { useAppStore } from '../../store/appStore.ts'

function act(message: AssistantMessage, fallback: () => Promise<EngineStatus>): void {
  if (sendAssistant(message)) return
  const { setStatus, pushToast } = useAppStore.getState()
  void fallback()
    .then(setStatus)
    .catch((error: unknown) =>
      pushToast('error', error instanceof ApiError ? error.message : String(error)),
    )
}

export const pressToTalk = () => act({ type: 'ptt_start', t: 0, payload: {} }, api.pttStart)
export const releaseToTalk = () => act({ type: 'ptt_stop', t: 0, payload: {} }, api.pttStop)
export const askText = (text: string) =>
  act({ type: 'ask', t: 0, payload: { text } }, () => api.ask(text))
export const stopAnswer = () => act({ type: 'cancel', t: 0, payload: {} }, api.cancelAnswer)
export const newConversation = () =>
  act({ type: 'new_conversation', t: 0, payload: {} }, api.newConversation)
export const switchEnhancement = (enabled: boolean) =>
  act({ type: 'set_enhancement', t: 0, payload: { enabled } }, () => api.setEnhancement(enabled))
