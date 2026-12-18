// Spoken answers (step 12): the switch, and when it is on the voice, the speed and the button
// that stops it. The choices are kept in this browser and sent to the backend, which speaks. The
// output device is the same setting as on the Sound Focus tab (step 13).
import { useState } from 'react'
import { useAppStore } from '../../store/appStore.ts'
import { OutputDeviceControls } from '../session/OutputDeviceControls.tsx'
import { changeSpeech, stopSpeaking } from './actions.ts'
import { Switch } from './Switch.tsx'

/** While the slider is dragged only the number changes; letting go sends it. */
function Speed({ value, range }: { value: number; range: [number, number] }) {
  const [dragged, setDragged] = useState<number | null>(null)
  const shown = dragged ?? value
  const send = () => {
    if (dragged !== null && dragged !== value) changeSpeech({ speed: dragged })
    setDragged(null)
  }
  return (
    <label className="flex items-center gap-2 text-xs text-slate-400">
      <span className="w-10">Speed</span>
      <input
        type="range"
        min={range[0]}
        max={range[1]}
        step={0.05}
        value={shown}
        onChange={(event) => setDragged(Number(event.target.value))}
        onPointerUp={send}
        onKeyUp={send}
        onBlur={send}
        aria-label="Speed of the voice"
        aria-valuetext={`${shown.toFixed(2)} times`}
        className="min-w-0 flex-1"
      />
      <span className="w-10 text-right tabular-nums">{shown.toFixed(2)}×</span>
    </label>
  )
}

export function SpeechControls() {
  const speech = useAppStore((s) => s.speech)
  const voice = useAppStore((s) => s.voice.state)
  const enabled = speech?.enabled ?? false
  const available = speech?.available ?? false

  return (
    <div className="space-y-3" data-testid="speech-controls">
      <Switch
        label="Speak answers"
        help={
          speech === null
            ? 'Not available'
            : !available
              ? speech.message
              : voice === 'loading'
                ? 'Loading the voice…'
                : 'Read the answers aloud with a voice on this computer. Talking interrupts it.'
        }
        checked={enabled && available}
        disabled={!available}
        onChange={(on) => changeSpeech({ enabled: on })}
      />
      {available && speech !== null && (
        <div className="space-y-2 pl-12">
          <label className="flex items-center gap-2 text-xs text-slate-400">
            <span className="w-10">Voice</span>
            <select
              value={speech.voice}
              onChange={(event) => changeSpeech({ voice: event.target.value })}
              aria-label="Voice"
              className="min-w-0 flex-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-200"
            >
              {speech.voices.map(({ key, title }) => (
                <option key={key} value={key}>
                  {title}
                </option>
              ))}
            </select>
          </label>
          <Speed value={speech.speed} range={speech.speed_range} />
        </div>
      )}
      {speech !== null && <OutputDeviceControls />}
      {(voice === 'speaking' || voice === 'preparing') && (
        <button
          type="button"
          onClick={stopSpeaking}
          className="w-full rounded border border-rose-700 px-3 py-1 text-xs font-semibold text-rose-200 hover:bg-rose-950"
        >
          Stop speaking
        </button>
      )}
    </div>
  )
}
