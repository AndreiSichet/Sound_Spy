// About (step 13): the version, the models in use, what Sound Spy is built on, the documents.
import { useEffect, useState } from 'react'
import { api } from '../../api/client.ts'
import { errorText } from '../../api/errors.ts'
import type { About as Data, Component } from '../../api/types.ts'
import { Dialog } from '../Dialog.tsx'

function Table({ title, items, open = false }: { title: string; items: Component[]; open?: boolean }) {
  return (
    <details open={open} className="rounded border border-slate-800 p-2">
      <summary className="cursor-pointer font-medium text-slate-200">
        {title} ({items.length})
      </summary>
      <table className="mt-2 w-full text-left text-xs">
        <thead className="text-slate-500">
          <tr>
            <th className="py-1 pr-3 font-medium">Name</th>
            <th className="py-1 pr-3 font-medium">For</th>
            <th className="py-1 font-medium">Licence</th>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => (
            <tr key={item.name} className="border-t border-slate-800 align-top">
              <td className="py-1 pr-3 text-slate-100">
                {item.url ? (
                  <a
                    href={item.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="underline decoration-slate-600 underline-offset-2 hover:decoration-slate-300"
                  >
                    {item.name}
                  </a>
                ) : (
                  item.name
                )}
                {item.version && <span className="text-slate-500"> {item.version}</span>}
              </td>
              <td className="py-1 pr-3">{item.purpose}</td>
              <td className="py-1">{item.license}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  )
}

export function About({ onClose }: { onClose: () => void }) {
  const [data, setData] = useState<Data | null>(null)
  const [problem, setProblem] = useState('')

  useEffect(() => {
    let closed = false
    api
      .about()
      .then((found) => !closed && setData(found))
      .catch((error: unknown) => !closed && setProblem(errorText(error)))
    return () => {
      closed = true
    }
  }, [])

  return (
    <Dialog
      title={`Sound Spy${data ? ` ${data.version}` : ''}`}
      wide
      onCancel={onClose}
      choices={[{ label: 'Close', onChoose: onClose, focus: true }]}
    >
      <p>
        Listens through this computer’s microphone and lets you choose what to hear; the same speech
        cleaning feeds a voice assistant that runs on this computer. A project of the
        Telecommunications department, UTCN.
      </p>
      {problem && <p className="mt-2 text-rose-300">{problem}</p>}
      {!data && !problem && <p className="mt-2">Loading…</p>}
      {data && (
        <div className="mt-3 max-h-[60vh] space-y-2 overflow-y-auto pr-1">
          <Table title="Models in use" items={data.models} open />
          <Table title="Code of other projects, adapted" items={data.adapted} />
          <Table title="Programs and services" items={data.programs} />
          <Table title="Python packages" items={data.python} />
          <Table title="Packages of this page" items={data.page} />
          <p className="pt-1">
            Documents:{' '}
            {data.docs.map((name, i) => (
              <span key={name}>
                {i > 0 && ' · '}
                <a
                  href={`${data.repository}/blob/main/${name}`}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="underline underline-offset-2"
                >
                  {name}
                </a>
              </span>
            ))}{' '}
            (also in the project folder)
          </p>
        </div>
      )}
    </Dialog>
  )
}
