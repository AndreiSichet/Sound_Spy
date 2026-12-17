// What the Assistant tab asks of the backend (step 09): over the WebSocket (lowest delay), or
// with the same REST action when it is not connected. Failures become a notice.
import { ApiError, api } from '../../api/client.ts'
import type { AssistantMessage, EngineStatus, SpeechPatch } from '../../api/types.ts'
import { sendAssistant } from '../../hooks/useSessionSocket.ts'
import { useAppStore } from '../../store/appStore.ts'
import { saveAssistant } from '../../store/persist.ts'

const complain = (error: unknown) =>
  useAppStore
    .getState()
    .pushToast('error', error instanceof ApiError ? error.message : String(error))

function act(message: AssistantMessage, fallback: () => Promise<EngineStatus>): void {
  if (sendAssistant(message)) return
  void fallback().then(useAppStore.getState().setStatus).catch(complain)
}

/** Step 11: the choice about the web goes with every question; when speaking, the one that holds
 *  at the moment the button is let go. */
const web = () => useAppStore.getState().web

export const pressToTalk = () =>
  act({ type: 'ptt_start', t: 0, payload: { web: web() } }, () => api.pttStart(web()))
export const releaseToTalk = () =>
  act({ type: 'ptt_stop', t: 0, payload: { web: web() } }, () => api.pttStop(web()))
export const askText = (text: string) =>
  act({ type: 'ask', t: 0, payload: { text, web: web() } }, () => api.ask(text, web()))
export const stopAnswer = () => act({ type: 'cancel', t: 0, payload: {} }, api.cancelAnswer)
export const newConversation = () =>
  act({ type: 'new_conversation', t: 0, payload: {} }, api.newConversation)
export const switchEnhancement = (enabled: boolean) =>
  act({ type: 'set_enhancement', t: 0, payload: { enabled } }, () => api.setEnhancement(enabled))

// --- step 12: the voice and the transcript. The choices also hold before the assistant runs and
// stay in this browser.

export const speakAnswer = (turnId: string) =>
  act({ type: 'speak', t: 0, payload: { turn_id: turnId } }, () => api.speak(turnId))
export const stopSpeaking = () => act({ type: 'stop_speech', t: 0, payload: {} }, api.stopSpeech)

export function changeSpeech(patch: SpeechPatch): void {
  void api
    .setSpeech(patch)
    .then((speech) => {
      useAppStore.getState().setSpeech(speech)
      const { enabled, voice, speed } = patch
      saveAssistant({
        ...(enabled != null && { speak: enabled }),
        ...(voice != null && { voice }),
        ...(speed != null && { speed }),
      })
    })
    .catch(complain)
}

export function switchTranscript(enabled: boolean, includeEarlier: boolean): void {
  useAppStore.getState().setTranscript(enabled)
  saveAssistant({ transcript: enabled })
  act(
    { type: 'set_transcript', t: 0, payload: { enabled, include_earlier: includeEarlier } },
    () => api.setTranscript(enabled, includeEarlier),
  )
}
