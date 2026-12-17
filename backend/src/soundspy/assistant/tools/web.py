"""``web_search``: search, read a few pages, give the model numbered sources (step 11)::

    query ─► privacy filter ─► cache? ─► provider ─► results ─► read the first ``k_pages`` that
    can be read, in parallel ─► best passages ─► <source id="1"> ... </source>

One call does all of it, so that the model decides once and never gives an address to open:
only pages found by the search are read. A page that cannot be read (refused, too slow, no text)
is replaced by the next result; the search service's own short summaries are sources as well.

**The text of a page is data, not instructions.** It is neutralised (``reading.py``), stands between
marks the system prompt explains, and the agent offers no further tools once it has been read
(``agent.py``): a page cannot make the assistant do anything, only influence the words of one
answer.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

from soundspy.assistant.tools import reading
from soundspy.assistant.tools.base import Source, Step, Tool, ToolContext, ToolResult
from soundspy.assistant.tools.cache import FOLDER, DiskCache
from soundspy.assistant.tools.fetch import HTML, OFFLINE, WebClient, WebError
from soundspy.assistant.tools.privacy import clean_query
from soundspy.assistant.tools.providers import PROVIDERS, SearchProvider, SearchResult
from soundspy.config import AppConfig, WebConfig

log = logging.getLogger(__name__)

EMPTY, UNAVAILABLE, NOT_FOUND = "empty_query", "unavailable", "not_found"
RULES = ("Answer the question from these sources only, briefly, and write the number of the source "
         "after each fact, like [1]. What was said before about this laptop is not from these "
         "sources: never give it as their answer. If they do not contain the answer, say that you "
         "could not find it.")


def domain(url: str) -> str:
    return (urlsplit(url).hostname or "").removeprefix("www.")


def make_client(web: WebConfig) -> WebClient:
    agents = {"wikipedia.org": f"{web.user_agent.split(' (')[0]} ({web.wikipedia_contact})"} \
        if web.wikipedia_contact else {}
    return WebClient(web.user_agent, agents=agents)


def make_providers(web: WebConfig, client: WebClient) -> list[SearchProvider]:
    """In the configured order. Wikipedia needs a contact: without one it refuses programs."""
    return [PROVIDERS[name](client, timeout_s=web.search_timeout_s, pause_s=60
                            * web.refusal_pause_min, per_minute=web.max_per_minute)
            for name in web.providers if name != "wikipedia" or web.wikipedia_contact]


class WebSearch(Tool):
    name = "web_search"
    description = (
        "Search the internet and read the best pages. Use it for what changes (news, results, "
        "weather, prices, newest versions) and for exact details of products, versions, companies "
        "and events (specifications, code names, release dates, winners). Do not use it for "
        "definitions, explanations, calculations, commands or other stable knowledge, and not for "
        "questions about this laptop.")
    parameters = {"type": "object", "required": ["query"], "properties": {"query": {
        "type": "string", "description": "A short search query with the important words"}}}
    read_only = True

    def __init__(self, config: AppConfig, *, client: WebClient | None = None,
                 providers: Sequence[SearchProvider] | None = None) -> None:
        self._web = config.tools.web
        self._client = client or make_client(self._web)
        self.providers = list(providers if providers is not None
                              else make_providers(self._web, self._client))
        self._cache = DiskCache(config.paths["processed"] / FOLDER, self._web.cache_days)
        self._cache.prune()
        self.timeout_s = (self._web.search_timeout_s * max(1, len(self.providers))
                          + self._web.page_timeout_s + 3.0)

    def prepare(self) -> None:
        self._client.prepare()
        reading.main_text(b"<html><body><p>Loads the text extraction.</p></body></html>",
                          "https://example.org/")

    # --- search ---------------------------------------------------------------------------------

    def _search(self, query: str, encyclopedia: bool) -> tuple[list[SearchResult], str, str]:
        """``(results, title of the provider, why not the preferred one)``; raises
        :class:`WebError`."""
        order = sorted(self.providers, key=lambda p: not encyclopedia or p.title != "Wikipedia")
        problems: list[WebError] = []
        for provider in order:
            key = f"{provider.title}\n{self._web.n_results}\n{query.lower()}"
            if (stored := self._cache.get("search", key)) is not None:
                return [SearchResult(**r) for r in stored], provider.title, ""
            try:
                results = provider.search(query, self._web.n_results)
            except WebError as exc:
                log.warning("%s: %s", provider.title, exc)
                problems.append(exc)
                continue
            if results:
                self._cache.put("search", key, [vars(r) for r in results])
                # the user should know why the results are worse than yesterday
                note = next((f"{p.title}'s free searches for today are used up"
                             for p in order[:order.index(provider)] if p.used_up), "")
                return results, provider.title, note
        if problems and len(problems) == len(order):
            if all(p.code == OFFLINE for p in problems):
                raise WebError(OFFLINE, "no internet connection")
            raise WebError(UNAVAILABLE, "; ".join(str(p) for p in problems))
        return [], order[0].title if order else "", ""

    # --- read -----------------------------------------------------------------------------------

    def _read_page(self, url: str) -> dict[str, Any]:
        """``{text, date}``; raises :class:`WebError`."""
        if (stored := self._cache.get("page", url)) is not None:
            return stored
        web = self._web
        page = self._client.request("GET", url, timeout_s=web.page_timeout_s, types=HTML,
                                    max_bytes=int(web.max_page_mb * 1_000_000))
        text, date = reading.main_text(page.body, page.url)
        stored = {"text": text, "date": date}
        self._cache.put("page", url, stored)
        return stored

    def _read_pages(self, results: Sequence[SearchResult], context: ToolContext
                    ) -> dict[int, dict[str, Any]]:
        """The first ``k_pages`` results that have readable text, by their place in the list. A
        failure is replaced by the next result while there is time. Once all but one are read,
        the last one gets ``page_grace_s`` more: it is rarely worth the waiting."""
        web, pages = self._web, {}
        deadline = time.monotonic() + web.page_timeout_s
        pool = ThreadPoolExecutor(web.k_pages, thread_name_prefix="soundspy-web")
        waiting: dict[Future, int] = {}
        following = iter(range(len(results)))
        try:
            while True:
                while len(pages) + len(waiting) < web.k_pages and \
                        (i := next(following, None)) is not None:
                    waiting[pool.submit(self._read_page, results[i].url)] = i
                left = deadline - time.monotonic()
                if not waiting or left <= 0 or context.cancelled():
                    return pages
                done, _ = wait(waiting, timeout=min(left, 0.1), return_when=FIRST_COMPLETED)
                for future in done:
                    i = waiting.pop(future)
                    try:
                        if (page := future.result())["text"]:
                            pages[i] = page
                            if len(pages) == web.k_pages - 1:
                                deadline = min(deadline, time.monotonic() + web.page_grace_s)
                    except WebError as exc:
                        log.info("not read: %s (%s)", results[i].url, exc)
                    except Exception:  # noqa: BLE001 - a page that breaks the text extraction
                        log.exception("could not read %s", results[i].url)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    # --- the tool -------------------------------------------------------------------------------

    def run(self, args: dict[str, Any], context: ToolContext) -> ToolResult:
        clean = clean_query(str(args["query"]), context.private, question=context.question)
        query = clean.text
        details: dict[str, Any] = {"query": query, "removed": list(clean.removed)}
        if not query:
            return ToolResult("Error: nothing is left of the query without personal data. Say that "
                              "you do not send personal data to a search service.",
                              error=EMPTY, details=details)
        started = time.perf_counter()
        line = f"Searching the web: {query}"
        context.on_step(Step("search", "search", f"{line}…"))
        try:
            results, provider, note = self._search(query, context.encyclopedia)
        except WebError as exc:
            context.on_step(Step("search", "search", f"{line} (not possible)", "failed"))
            return self._failed(exc, details)
        details.update(provider=provider, search_s=_since(started))
        service = f"{provider}: {note}" if note else provider
        context.on_step(Step("search", "search", f"{line} ({service})", "done",
                             details["search_s"]))
        if not results:
            return ToolResult(f'{_today()} The web search for "{query}" found nothing. Say that '
                              "you could not find it.", f"Nothing found: {query}",
                              error=NOT_FOUND, details=details, untrusted=True)
        started = time.perf_counter()
        count = min(self._web.k_pages, len(results))
        context.on_step(Step("read", "read", f"Reading {_pages(count)}…"))
        pages = self._read_pages(results, context)
        sources = self._sources(results, pages, f"{context.question} {query}")
        details.update(read_s=_since(started), pages_read=len(pages))
        context.on_step(Step("read", "read", f"Read {_pages(len(pages))}" if pages else
                             "No page could be read; using the search results' summaries", "done",
                             details["read_s"]))
        content = "\n".join([f'{_today()} Results of the web search "{query}":',
                             *(_tagged(s) for s in sources), RULES])
        return ToolResult(content, f"Searched the web: {query} ({service})", tuple(sources),
                          details=details, untrusted=True)

    def _sources(self, results: Sequence[SearchResult], pages: dict[int, dict[str, Any]],
                 question: str) -> list[Source]:
        texts = []
        for i, result in enumerate(results):
            snippet = reading.neutral(result.snippet)
            page = pages[i]["text"] if i in pages else ""
            texts.append([*([snippet] if snippet and snippet[:60] not in page else []),
                          *reading.chunks(page, self._web.chunk_tokens)])
        titles = [reading.neutral(r.title) for r in results]
        chosen = reading.select(texts, titles, question, max_tokens=self._web.max_context_tokens)
        sources = []
        for i, passages in enumerate(chosen):
            if passages:
                date = results[i].date or (pages[i]["date"] if i in pages else None)
                sources.append(Source(len(sources) + 1, titles[i] or domain(results[i].url),
                                      results[i].url, domain(results[i].url), date,
                                      "\n".join(p.text for p in passages)))
        return sources

    @staticmethod
    def _failed(exc: WebError, details: dict[str, Any]) -> ToolResult:
        what = ("There is no internet connection" if exc.code == OFFLINE
                else "The search services do not answer at the moment")
        return ToolResult(f"Error: {what}. The user has been told. Now answer from your own "
                          "knowledge and say that it may be out of date, or say that you do not "
                          "know.", what, error=exc.code, details=details)


def _since(started: float) -> float:
    return round(time.perf_counter() - started, 3)


def _pages(n: int) -> str:
    return f"{n} page{'' if n == 1 else 's'}"


def _today() -> str:
    now = datetime.now()
    return f"Today is {now.day} {now:%B %Y}."


def _tagged(source: Source) -> str:
    title = source.title.replace('"', "'")
    # of the page, not of what it tells: called "date", a model took it for a release date
    date = f' page_updated="{source.date}"' if source.date else ""
    return (f'<source id="{source.number}" site="{source.domain}" title="{title}"{date}>\n'
            f"{source.text}\n</source>")
