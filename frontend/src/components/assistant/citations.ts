// The numbers of the sources in an answer, [1] [2], as links to the pages (step 11). A remark
// plugin: it works on the parsed Markdown, so code blocks and other links are left alone. The
// address always comes from the list of sources the backend sent, never from the answer's text.
import type { AnswerSource } from '../../api/types.ts'

interface Node {
  type: string
  value?: string
  url?: string
  title?: string
  identifier?: string
  data?: { hProperties: Record<string, string> }
  children?: Node[]
}

const MARK = /\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]/g

function marker(source: AnswerSource): Node {
  return {
    type: 'link',
    url: source.url,
    title: `${source.title} (${source.domain})`,
    data: { hProperties: { 'data-source': String(source.number) } },
    children: [{ type: 'text', value: String(source.number) }],
  }
}

/** "a [1], b [2, 3]" -> text, link, text, link, link; unknown numbers stay as they are. */
function split(text: string, pages: Map<number, AnswerSource>): Node[] {
  const out: Node[] = []
  let at = 0
  for (const match of text.matchAll(MARK)) {
    const found = match[1]!.split(',').map((n) => pages.get(Number(n)))
    if (!found.every((s) => s !== undefined)) continue
    if (match.index > at) out.push({ type: 'text', value: text.slice(at, match.index) })
    out.push(...found.map(marker))
    at = match.index + match[0].length
  }
  if (at < text.length) out.push({ type: 'text', value: text.slice(at) })
  return out
}

function walk(node: Node, pages: Map<number, AnswerSource>): void {
  if (!node.children || node.type === 'link') return
  node.children = node.children.flatMap((child) => {
    if (child.type === 'text') return split(child.value ?? '', pages)
    if (child.type === 'linkReference') {
      // "[1]: https://..." written by the model would otherwise decide where [1] leads
      const page = pages.get(Number(child.identifier))
      if (page) return [marker(page)]
    }
    walk(child, pages)
    return [child]
  })
}

export function remarkSources(sources: readonly AnswerSource[]) {
  const pages = new Map(sources.filter((s) => s.url).map((s) => [s.number, s]))
  return (tree: unknown) => {
    if (pages.size) walk(tree as Node, pages)
  }
}
