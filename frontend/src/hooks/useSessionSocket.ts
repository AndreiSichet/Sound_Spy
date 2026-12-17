// Subscribes to /ws/session for the lifetime of the component and routes every message:
// status -> store; levels/waveform/spectrogram -> liveFrames (no React re-render);
// detections -> liveFrames (timeline) + store (latest frame, for the chips);
// run -> store (an offline processing run changed state); ptt/transcript/answer_*/tts -> store (the
// assistant, steps 09 to 12); warning/error -> toasts.
// Also exposes sendTarget() for the class chips and the attenuation slider, and
// sendAssistant() for push-to-talk and typed questions.
import { useEffect } from 'react'
import type { AssistantMessage, ServerMessage, TargetSpec } from '../api/types.ts'
import { SessionSocket, sessionSocketUrl } from '../api/ws.ts'
import { liveFrames } from '../components/viz/liveFrames.ts'
import { useAppStore } from '../store/appStore.ts'

let activeSocket: SessionSocket | null = null

/** Send a set_target message over the live channel; false if it is not connected. */
export function sendTarget(target: TargetSpec): boolean {
  return activeSocket?.send({ type: 'set_target', t: 0, payload: target }) ?? false
}

/** Push-to-talk, a typed question or the enhancement switch; false if not connected. */
export function sendAssistant(message: AssistantMessage): boolean {
  return activeSocket?.send(message) ?? false
}

export function handleServerMessage(message: ServerMessage): void {
  const store = useAppStore.getState()
  switch (message.type) {
    case 'status':
      store.setStatus(message.payload)
      if (message.payload.state === 'error' && message.payload.message) {
        store.pushToast('error', `Session stopped: ${message.payload.message}`)
      }
      break
    case 'levels':
      liveFrames.pushLevels(message.payload, message.t)
      break
    case 'waveform':
      liveFrames.pushWaveform(message.payload, message.t)
      break
    case 'spectrogram':
      liveFrames.pushSpectrogram(message.payload, message.t)
      break
    case 'detections':
      liveFrames.pushDetections(message.payload, message.t)
      store.setDetection({ ...message.payload, t: message.t })
      break
    case 'run':
      store.upsertRun(message.payload)
      if (message.payload.status === 'failed') {
        store.pushToast('error', `Processing failed: ${message.payload.error ?? 'unknown error'}`)
      }
      break
    case 'ptt':
      store.setPtt(message.payload)
      if (message.payload.message) store.pushToast('info', message.payload.message)
      break
    case 'transcript':
      store.upsertTurn(message.payload)
      if (message.payload.error) store.pushToast('error', message.payload.error)
      break
    case 'answer_start':
      store.startAnswer(message.payload.turn_id)
      break
    case 'answer_step':
      store.addStep(message.payload)
      break
    case 'answer_delta':
      store.addToAnswer(message.payload)
      break
    case 'answer_done':
    case 'answer_error': // shown in the conversation, where the answer would be
      store.finishAnswer(message.payload)
      break
    case 'tts':
      store.setVoice(message.payload)
      // the answer is there as text: no error, only why it was not said
      if (message.payload.message) store.pushToast('warning', message.payload.message)
      break
    case 'warning':
      store.pushToast('warning', message.payload.message)
      break
    case 'error':
      store.pushToast('error', message.payload.message)
      break
    default:
      break
  }
}

export function useSessionSocket(url: string = sessionSocketUrl()): void {
  const setWsState = useAppStore((s) => s.setWsState)

  useEffect(() => {
    const socket = new SessionSocket(url, {
      onStateChange: setWsState,
      onMessage: handleServerMessage,
    })
    activeSocket = socket
    socket.connect()
    return () => {
      if (activeSocket === socket) activeSocket = null
      socket.close()
    }
  }, [url, setWsState])
}
