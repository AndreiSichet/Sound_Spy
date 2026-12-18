"""Who finds the pages (step 11). A provider turns a query into titles, addresses and snippets.

* **Firecrawl** (https://firecrawl.dev): a search service made for programs. Its ``/v2/search`` may
  officially be used without an account or key, free, with a daily limit per internet address. The
  number is not published; on 16 Dec 2026 it was reached after about 50 searches, and the service
  asked to wait until the next day. The company sees the query and the internet address. Who has
  an account can set its key in the environment variable ``web.firecrawl_key_env`` names
  (``FIRECRAWL_API_KEY``); it is read from there when it is needed and is stored nowhere.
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
import os
import re
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import ClassVar
from urllib.parse import quote, urlencode

from soundspy.assistant.tools.fetch import (
    FAILED,
    HTML,
    JSON,
    LIMIT,
    OFFLINE,
    REFUSED,
    TIMEOUT,
    WebClient,
    WebError,
)

MAX_ANSWER_BYTES = 1_000_000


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
    about: ClassVar[str] = "/"  # a small page for :meth:`reachable`

    def __init__(self, client: WebClient, *, timeout_s: float, per_minute: int,
                 pause_s: float, base: str | None = None, key_env: str | None = None) -> None:
        """``key_env``: the environment variable that may hold a key for the service."""
        self._client, self._timeout_s, self._pause_s = client, timeout_s, pause_s
        self._key_env = key_env
        self._base = (base or self.base).rstrip("/")
        self._per_minute, self._times = per_minute, deque(maxlen=max(1, per_minute))
        self._silent_until, self._silent_code = 0.0, REFUSED
        self._lock = threading.Lock()

    def search(self, query: str, n: int) -> list[SearchResult]:
        """Raises :class:`WebError`; after a refusal, at once for a while."""
        now = time.monotonic()
        with self._lock:
            if now < self._silent_until:
                raise WebError(self._silent_code, f"{self.title} asked for a pause")
            if len(self._times) == self._per_minute and now - self._times[0] < 60:
                raise WebError(LIMIT, f"more than {self._per_minute} searches per minute")
            self._times.append(now)
        try:
            results = self._ask(query, n)
        except WebError as exc:
            if exc.code in (REFUSED, LIMIT):
                exc.retry_after_s = exc.retry_after_s or self._pause_s
                with self._lock:
                    self._silent_until = time.monotonic() + exc.retry_after_s
                    self._silent_code = exc.code
            raise
        return [r for r in results if r.url.startswith(("http://", "https://"))][:n]

    def reachable(self, timeout_s: float) -> None:
        """Raises :class:`WebError` if the service cannot be reached. No search is made; any
        answer will do."""
        try:
            self._client.request("GET", self._base + self.about, timeout_s=timeout_s,
                                 max_bytes=100_000, types=(*JSON, *HTML, "text/plain"))
        except WebError as exc:
            if exc.code in (OFFLINE, TIMEOUT):
                raise

    def _key(self) -> str | None:
        """The user's own key from the environment; ``None``: use the service without one."""
        key = os.environ.get(self._key_env, "").strip() if self._key_env else ""
        return key if key.isascii() and key.isprintable() and " " not in key and key else None

    @abstractmethod
    def _ask(self, query: str, n: int) -> list[SearchResult]: ...


class Firecrawl(SearchProvider):
    title = "Firecrawl"
    base = "https://api.firecrawl.dev"

    def _ask(self, query: str, n: int) -> list[SearchResult]:
        data = self._client.request(
            "POST", f"{self._base}/v2/search", timeout_s=self._timeout_s, types=JSON,
            max_bytes=MAX_ANSWER_BYTES, body={"query": query, "limit": n, "sources": ["web"]},
            secret=self._key()).json()
        if not isinstance(data, dict) or not data.get("success"):
            raise WebError(FAILED, f"{self.title} reported a problem")
        return [SearchResult(_plain(r.get("title")), str(r.get("url", "")),
                             _plain(r.get("description") or r.get("snippet")), r.get("date"))
                for r in (data.get("data") or {}).get("web") or []]


class Wikipedia(SearchProvider):
    title = "Wikipedia"
    base = "https://en.wikipedia.org"
    about = "/w/api.php?action=query&meta=siteinfo&format=json"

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
