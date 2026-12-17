// Brings the assistant's remembered choices (spoken answers, voice, speed, transcript mode) to the
// backend when it is first reached or was restarted (step 12). The backend keeps them between
// sessions, so a voice that is wanted is loaded while the assistant starts. A session that is
// already running keeps its own choices; the page then shows those.
import { useEffect } from 'react'
import { api } from '../api/client.ts'
import { useAppStore } from '../store/appStore.ts'
import { loadAssistant } from '../store/persist.ts'

export function useAssistantSettings(): void {
  const connected = useAppStore((s) => s.ws === 'connected') // lost at every restart

  useEffect(() => {
    if (!connected) return
    const { setSpeech, setTranscript } = useAppStore.getState()
    const { speak, voice, speed, transcript } = loadAssistant()
    const restore = async () => {
      const running = (await api.session()).assistant != null
      const offered = await api.speech()
      const [low, high] = offered.speed_range
      const chosen = {
        ...(speak != null && { enabled: speak }),
        ...(offered.voices.some((v) => v.key === voice) && { voice }),
        ...(speed != null && { speed: Math.min(high, Math.max(low, speed)) }),
      }
      const wanted = !running && offered.available && Object.keys(chosen).length > 0
      setSpeech(wanted ? await api.setSpeech(chosen) : offered)
      if (!running && transcript != null) {
        await api.setTranscript(transcript, true)
        setTranscript(transcript)
      }
    }
    restore().catch(() => undefined) // an older backend: the switches stay as they are
  }, [connected])
}
