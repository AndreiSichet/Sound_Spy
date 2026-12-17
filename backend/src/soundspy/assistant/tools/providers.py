"""Who finds the pages (step 11). A provider turns a query into titles, addresses and snippets.

* **Firecrawl** (https://firecrawl.dev): a search service made for programs. Its ``/v2/search`` may
  officially be used without an account or key, free, with a daily limit per internet address. The
  number is not published; on 16 Dec 2026 it was reached after about 50 searches, and the service
  asked to wait until the next day. The company sees the query and the internet address.
* **Wikipedia**: the official API, asked as described in Wikimedia's rules: identified, one request
  at a time. Text: CC BY-SA 4.0. Used for encyclopedic questions and when the other one refuses.

DuckDuckGo, planned first, answers programs with a page that asks to prove to be human; the
libraries for it get past that by pretending to be a browser, which Sound Spy does not do
(docs/decisions.md). **A refusal is respected:** the provider is then left alone for
``web.refusal_pause_min`` minutes (or as long as it asks for) and the next one is used.

Another service = a subclass, an entry in ``PROVIDERS`` and its key in
``configs/assistant/tools.yaml``.
"""

from __future__ import annotations

import html
import re
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import ClassVar
from urllib.parse import quote, urlencode

from soundspy.assistant.tools.fetch import FAILED, JSON, REFUSED, WebClient, WebError

MAX_ANSWER_BYTES = 1_000_000
USED_UP_S = 3600.0  # a service that wants to be left alone this long: its free searches are used up


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str = ""
    date: str | None = None


def _plain(text: str) -> str:
    """Without tags, entities and Markdown links."""
    text = html.unescape(re.sub(r"<[^>]+>", "", str(text or "")))
    while (new := re.sub(r"!?\[([^\[\]]*)\]\([^()\s]*\)", r"\1", text)) != text:
        text = new  # from the inside: a picture within a link
    text = re.sub(r"\\(?=\W)|\*\*|__", "", text)
    return " ".join(re.sub(r"(^|\s)[#>|*_`]+(?=\s|\w)", r"\1", text).split())


class SearchProvider(ABC):
    title: ClassVar[str]  # shown to the user
    base: ClassVar[str]

    def __init__(self, client: WebClient, *, timeout_s: float, per_minute: int,
                 pause_s: float, base: str | None = None) -> None:
        self._client, self._timeout_s, self._pause_s = client, timeout_s, pause_s
        self._base = (base or self.base).rstrip("/")
        self._per_minute, self._times = per_minute, deque(maxlen=max(1, per_minute))
        self._silent_until = 0.0
        self._lock = threading.Lock()

    def search(self, query: str, n: int) -> list[SearchResult]:
        """Raises :class:`WebError`; after a refusal, at once for a while."""
        now = time.monotonic()
        with self._lock:
            if now < self._silent_until:
                raise WebError(REFUSED, f"{self.title} asked for a pause")
            if len(self._times) == self._per_minute and now - self._times[0] < 60:
                raise WebError(REFUSED, f"more than {self._per_minute} searches per minute")
            self._times.append(now)
        try:
            results = self._ask(query, n)
        except WebError as exc:
            if exc.code == REFUSED:
                with self._lock:
                    self._silent_until = time.monotonic() + (exc.retry_after_s or self._pause_s)
            raise
        return [r for r in results if r.url.startswith(("http://", "https://"))][:n]

    @property
    def used_up(self) -> bool:
        """It refused, and asked for such a long pause that its daily limit must be reached."""
        with self._lock:
            return self._silent_until - time.monotonic() > USED_UP_S

    @abstractmethod
    def _ask(self, query: str, n: int) -> list[SearchResult]: ...


class Firecrawl(SearchProvider):
    title = "Firecrawl"
    base = "https://api.firecrawl.dev"

    def _ask(self, query: str, n: int) -> list[SearchResult]:
        data = self._client.request(
            "POST", f"{self._base}/v2/search", timeout_s=self._timeout_s, types=JSON,
            max_bytes=MAX_ANSWER_BYTES, body={"query": query, "limit": n, "sources": ["web"]}
        ).json()
        if not isinstance(data, dict) or not data.get("success"):
            raise WebError(FAILED, f"{self.title} reported a problem")
        return [SearchResult(_plain(r.get("title")), str(r.get("url", "")),
                             _plain(r.get("description") or r.get("snippet")), r.get("date"))
                for r in (data.get("data") or {}).get("web") or []]


class Wikipedia(SearchProvider):
    title = "Wikipedia"
    base = "https://en.wikipedia.org"

    def _ask(self, query: str, n: int) -> list[SearchResult]:
        fields = urlencode({"action": "query", "list": "search", "srsearch": query, "srlimit": n,
                            "srprop": "snippet", "format": "json", "formatversion": 2})
        data = self._client.request("GET", f"{self._base}/w/api.php?{fields}", types=JSON,
                                    timeout_s=self._timeout_s, max_bytes=MAX_ANSWER_BYTES).json()
        found = (data.get("query") or {}).get("search") if isinstance(data, dict) else None
        if found is None:
            error = data.get("error") if isinstance(data, dict) else None
            code = str(error.get("code")) if isinstance(error, dict) else "no results field"
            raise WebError(FAILED, f"{self.title} reported a problem ({code})")
        return [SearchResult(str(r["title"]),
                             f"{self._base}/wiki/{quote(str(r['title']).replace(' ', '_'))}",
                             _plain(r.get("snippet"))) for r in found]


PROVIDERS: dict[str, type[SearchProvider]] = {"firecrawl": Firecrawl, "wikipedia": Wikipedia}
