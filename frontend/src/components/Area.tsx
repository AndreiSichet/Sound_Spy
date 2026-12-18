// One framed part of a tab with its heading: the same look in both tabs (step 13).
import type { ReactNode } from 'react'

export function AreaTitle({ id, children }: { id: string; children: ReactNode }) {
  return (
    <h3 id={id} className="text-sm font-semibold uppercase tracking-wide text-slate-400">
      {children}
    </h3>
  )
}

export function Area({
  title,
  id,
  aside,
  children,
}: {
  title: string
  id: string
  /** Buttons at the right end of the heading. */
  aside?: ReactNode
  children: ReactNode
}) {
  return (
    <section aria-labelledby={id} className="space-y-4 rounded-md border border-slate-800 p-4">
      <div className="flex min-h-7 items-center justify-between gap-3">
        <AreaTitle id={id}>{title}</AreaTitle>
        {aside}
      </div>
      {children}
    </section>
  )
}
