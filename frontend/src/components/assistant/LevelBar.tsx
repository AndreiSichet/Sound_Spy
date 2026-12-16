// The microphone's level while listening: one horizontal bar (the loudest channel), drawn
// outside React like the other live pictures.
import { useCallback } from 'react'
import { liveFrames } from '../viz/liveFrames.ts'
import { dbToFraction } from '../viz/scales.ts'
import { useCanvasLoop } from '../viz/useCanvasLoop.ts'

export function LevelBar({ active }: { active: boolean }) {
  const draw = useCallback(
    (ctx: CanvasRenderingContext2D, w: number, h: number) => {
      ctx.clearRect(0, 0, w, h)
      ctx.fillStyle = '#1e293b'
      ctx.fillRect(0, 0, w, h)
      const rms = liveFrames.levelsOf('input')?.rms_dbfs ?? []
      if (!rms.length) return
      ctx.fillStyle = active ? '#34d399' : '#475569'
      ctx.fillRect(0, 0, w * dbToFraction(Math.max(...rms)), h)
    },
    [active],
  )
  const ref = useCanvasLoop(draw)
  return (
    <canvas ref={ref} role="img" aria-label="Microphone level" className="h-2 w-full rounded"
            data-testid="assistant-level" />
  )
}
