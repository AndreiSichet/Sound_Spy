// An answer's Markdown as React elements (step 10). The text comes from a language model, so it is
// treated as untrusted: react-markdown never inserts HTML (tags appear as plain text) and drops
// addresses like `javascript:`; images are not loaded (only their description is shown, so an
// answer cannot make the browser contact another computer); links open in a new tab, without
// telling the other site where the click came from, and only when the user clicks. The numbers of
// the sources, [1], are links to the pages of the `sources` list (step 11, citations.ts).
import { isValidElement, memo, useMemo, type ReactNode } from 'react'
import ReactMarkdown, { type Components, type Options } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { AnswerSource } from '../../api/types.ts'
import { remarkSources } from './citations.ts'
import { CodeBlock } from './CodeBlock.tsx'

function languageOf(children: ReactNode): string {
  if (!isValidElement<{ className?: string }>(children)) return ''
  return /language-([\w+#-]+)/.exec(children.props.className ?? '')?.[1] ?? ''
}

const heading = ({ children }: { children?: ReactNode }) => (
  <p className="mt-3 font-semibold text-slate-100 first:mt-0">{children}</p>
)

const COMPONENTS: Components = {
  h1: heading,
  h2: heading,
  h3: heading,
  h4: heading,
  h5: heading,
  h6: heading,
  p: ({ children }) => <p className="my-2 first:mt-0 last:mb-0">{children}</p>,
  ul: ({ children }) => <ul className="my-2 list-disc space-y-1 pl-5">{children}</ul>,
  ol: ({ children, start }) => (
    <ol start={start} className="my-2 list-decimal space-y-1 pl-5">
      {children}
    </ol>
  ),
  a: ({ children, href, title, node }) => {
    const source = node?.properties['data-source']
    if (source !== undefined) {
      return (
        <a
          href={href}
          title={title}
          target="_blank"
          rel="noopener noreferrer"
          aria-label={`Source ${String(source)}: ${title}`}
          className="mx-px rounded bg-sky-950 px-1 align-text-top text-[0.7em] font-semibold text-sky-300 no-underline hover:bg-sky-800"
        >
          [{children}]
        </a>
      )
    }
    return href ? (
      <a href={href} target="_blank" rel="noopener noreferrer" className="text-sky-300 underline">
        {children}
      </a>
    ) : (
      <span>{children}</span>
    )
  },
  img: ({ alt }) => <span className="italic text-slate-400">[picture: {alt || 'no description'}]</span>,
  blockquote: ({ children }) => (
    <blockquote className="my-2 border-l-2 border-slate-600 pl-3 text-slate-300">{children}</blockquote>
  ),
  table: ({ children }) => (
    <div className="my-2 overflow-x-auto">
      <table className="text-left text-xs [&_td]:border [&_td]:border-slate-700 [&_td]:px-2 [&_td]:py-1 [&_th]:border [&_th]:border-slate-700 [&_th]:px-2 [&_th]:py-1">
        {children}
      </table>
    </div>
  ),
  pre: ({ children }) => <CodeBlock language={languageOf(children)}>{children}</CodeBlock>,
  code: ({ children, className }) => (
    <code className={className ?? 'rounded bg-slate-800 px-1 py-0.5 font-mono text-[0.85em] [pre_&]:bg-transparent [pre_&]:p-0 [pre_&]:text-xs'}>
      {children}
    </code>
  ),
}

const NO_SOURCES: AnswerSource[] = []

export const Markdown = memo(function Markdown({
  text,
  sources = NO_SOURCES,
}: {
  text: string
  sources?: AnswerSource[] | undefined
}) {
  const plugins = useMemo<Options['remarkPlugins']>(
    () => [remarkGfm, [remarkSources, sources]],
    [sources],
  )
  return (
    <div className="break-words text-sm leading-relaxed text-slate-200">
      <ReactMarkdown remarkPlugins={plugins} components={COMPONENTS}>
        {text}
      </ReactMarkdown>
    </div>
  )
})
