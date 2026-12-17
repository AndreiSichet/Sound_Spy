"""A small internet on this computer for the tests of the web tool (step 11): pages, a search
service in Firecrawl's form and Wikipedia's API, on a free port. Nothing leaves the computer
(rule 11)."""

from __future__ import annotations

import dataclasses
import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest


@dataclass
class Page:
    body: str | bytes = ""
    kind: str = "text/html; charset=utf-8"
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    wait_s: float = 0.0  # before the answer
    drip_s: float = 0.0  # between pieces of 1000 bytes


class FakeWeb(ThreadingHTTPServer):
    Page = Page  # tests cannot import this file
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.pages: dict[str, Page] = {}
        self.results: list[dict[str, Any]] = []  # of the search service
        self.articles: list[str] = []  # titles Wikipedia finds
        self.search_page: Page | None = None  # instead of results: a refusal, a slow answer
        self.requests: list[tuple[str, str, dict[str, str], Any]] = []
        self._thread = threading.Thread(target=self.serve_forever, args=(0.02,), daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    @property
    def queries(self) -> list[str]:
        """What was sent to a search service, in order."""
        return [body["query"] if method == "POST" else parse_qs(urlsplit(path).query)["srsearch"][0]
                for method, path, _, body in self.requests
                if path == "/v2/search" or path.startswith("/w/api.php")]

    @property
    def read(self) -> list[str]:
        """The pages that were asked for."""
        return [p for m, p, _, _ in self.requests if m == "GET" and not p.startswith("/w/api")]

    def add(self, path: str, text: str, *, title: str = "", snippet: str = "", **page: Any) -> str:
        """A page with paragraphs that the search finds; returns its address."""
        body = "".join(f"<p>{part}</p>" for part in text.split("\n"))
        self.pages[path] = Page(f"<html><head><title>{title}</title></head><body><article>{body}"
                                "</article></body></html>", **page)
        self.results.append({"title": title or path, "url": f"{self.url}{path}",
                             "description": snippet})
        return f"{self.url}{path}"

    def handle_error(self, request, client_address) -> None:
        pass  # a client that gave up is part of the tests


class _Handler(BaseHTTPRequestHandler):
    server: FakeWeb

    def log_message(self, *args) -> None:
        pass

    def _send(self, page: Page) -> None:
        body = page.body.encode() if isinstance(page.body, str) else page.body
        time.sleep(page.wait_s)
        try:
            self.send_response(page.status)
            for name, value in {"Content-Type": page.kind, "Content-Length": str(len(body)),
                                **page.headers}.items():
                self.send_header(name, value)
            self.end_headers()
            for i in range(0, len(body), 1000):
                self.wfile.write(body[i:i + 1000])
                time.sleep(page.drip_s)
        except OSError:
            pass

    def _note(self, body: Any = None) -> None:
        self.server.requests.append((self.command, self.path, dict(self.headers), body))

    def do_GET(self) -> None:
        self._note()
        if self.path.startswith("/w/api.php"):
            found = [{"title": t, "snippet": f"about <span>{t}</span>"}
                     for t in self.server.articles]
            return self._send(Page(json.dumps({"query": {"search": found}}), "application/json"))
        return self._send(self.server.pages.get(self.path, Page("gone", status=404)))

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._note(body)
        self._send(self.server.search_page or Page(json.dumps(
            {"success": True, "data": {"web": self.server.results[:body["limit"]]}}),
            "application/json"))


@pytest.fixture
def web():
    server = FakeWeb()
    server._thread.start()
    yield server
    server.shutdown()
    server.server_close()
    server._thread.join(5)


@pytest.fixture
def tools_config(config, tmp_path):
    """The project configuration with the real tool settings, short waits, an own cache folder."""
    from soundspy.config import load_config

    tools = load_config().tools
    tools = dataclasses.replace(tools, web=dataclasses.replace(
        tools.web, search_timeout_s=1.0, page_timeout_s=1.0, page_grace_s=0.3))
    return dataclasses.replace(config, tools=tools,
                               paths={**config.paths, "processed": tmp_path / "processed"})


@pytest.fixture
def make_search(tools_config, web):
    """``make_search(**changes of tools.web)`` -> the web tool, pointed at the fake internet."""
    from soundspy.assistant.tools.fetch import WebClient
    from soundspy.assistant.tools.providers import PROVIDERS
    from soundspy.assistant.tools.web import WebSearch

    def make(base: str | None = None, **changes: Any) -> WebSearch:
        settings = dataclasses.replace(tools_config.tools.web, **changes)
        config = dataclasses.replace(tools_config, tools=dataclasses.replace(
            tools_config.tools, web=settings))
        client = WebClient(settings.user_agent, allow_private=True)
        return WebSearch(config, client=client, providers=[
            PROVIDERS[name](client, timeout_s=settings.search_timeout_s,
                            per_minute=settings.max_per_minute,
                            pause_s=60 * settings.refusal_pause_min, base=base or web.url,
                            key_env=settings.firecrawl_key_env if name == "firecrawl" else None)
            for name in settings.providers])

    return make
