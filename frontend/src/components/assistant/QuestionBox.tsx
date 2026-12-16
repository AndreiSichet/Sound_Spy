// Typing a question instead of speaking it (step 09): the same path without recognition, for a
// room that is too loud or a question that is hard to pronounce.
import { useState } from 'react'
import { askText } from './actions.ts'

export function QuestionBox({ ready }: { ready: boolean }) {
  const [text, setText] = useState('')
  const question = text.trim()
  return (
    <form
      className="flex gap-2"
      onSubmit={(event) => {
        event.preventDefault()
        if (!ready || !question) return
        askText(question)
        setText('')
      }}
    >
      <input
        type="text"
        value={text}
        maxLength={2000}
        disabled={!ready}
        onChange={(event) => setText(event.target.value)}
        aria-label="Type a question"
        placeholder={ready ? 'Or type a question' : 'Press Start first'}
        className="min-w-0 flex-1 rounded border border-slate-700 bg-slate-900 px-3 py-2 text-sm disabled:opacity-60"
      />
      <button
        type="submit"
        disabled={!ready || !question}
        className="rounded-md bg-sky-700 px-4 py-2 text-sm font-semibold disabled:opacity-40"
      >
        Ask
      </button>
    </form>
  )
}
