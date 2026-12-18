// If a part of the page breaks, say so and offer a reload instead of an empty page (step 13).
// The sound is made by the backend and goes on.
import { Component, type ReactNode } from 'react'

export class ErrorBoundary extends Component<{ children: ReactNode }, { broken: boolean }> {
  state = { broken: false }

  static getDerivedStateFromError() {
    return { broken: true }
  }

  componentDidCatch(error: unknown) {
    console.error('[page]', error)
  }

  render() {
    if (!this.state.broken) return this.props.children
    return (
      <div role="alert" className="mx-auto max-w-md space-y-4 p-10 text-center text-slate-200">
        <h1 className="text-xl font-bold">This page has a problem</h1>
        <p className="text-sm text-slate-400">
          Sound Spy itself keeps running. Loading the page again usually helps.
        </p>
        <button
          type="button"
          onClick={() => window.location.reload()}
          className="rounded-md bg-emerald-600 px-4 py-2 text-sm font-semibold hover:bg-emerald-500"
        >
          Load again
        </button>
      </div>
    )
  }
}
