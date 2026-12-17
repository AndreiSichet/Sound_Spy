"""Downloading from the internet (step 11): small, short, and only from public addresses.

* **Who asks.** Every request names the program (``web.user_agent``, no personal data). Wikipedia
  refuses programs that do not say how their operator can be reached; only its servers therefore
  also get ``web.wikipedia_contact`` (the owner's decision).
* **Limits.** A total time per request, a maximum size *after* unpacking (a larger page is cut
  there), only the wanted kinds of content, at most ``MAX_REDIRECTS`` redirections.
* **Only public addresses.** A search result or a redirection could point to this computer or the
  home network ("http://127.0.0.1:11434/..."), where a request can do harm. The address behind every
  name is therefore looked up first, refused unless it is public, and the connection is opened to
  exactly that address (so that the name cannot lead somewhere else a moment later).
* Nothing is sent but the request: no cookies, no referrer, no identification of the user.
* A **key** (``secret``) goes only to the address it was given for, only encrypted, never to where
  that address redirects, and into no message of this module.
"""

from __future__ import annotations

import ipaddress
import json
import socket
import ssl
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

OFFLINE, TIMEOUT, REFUSED, BLOCKED_ADDRESS, WRONG_TYPE, FAILED = (
    "offline", "timeout", "refused", "blocked_address", "wrong_type", "failed")
LIMIT = "limit"  # refused because of too many requests, or because the free ones are used up
MAX_REDIRECTS = 4
HTML = ("text/html", "application/xhtml+xml")
JSON = ("application/json",)


class WebError(RuntimeError):
    def __init__(self, code: str, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.code, self.retry_after_s = code, retry_after_s


@dataclass(frozen=True)
class Download:
    url: str  # after redirections
    status: int
    content_type: str
    body: bytes
    cut: bool  # longer than the maximum: only the beginning

    def json(self) -> Any:
        try:
            return json.loads(self.body)
        except ValueError as exc:
            raise WebError(FAILED, "the answer is not valid JSON") from exc


class WebClient:
    def __init__(self, user_agent: str, *, agents: Mapping[str, str] | None = None,
                 allow_private: bool = False) -> None:
        """``agents``: another User-Agent for a domain and everything below it;
        ``allow_private``: also this computer (tests)."""
        self._agent, self._agents = user_agent, dict(agents or {})
        self._allow_private = allow_private
        self._tls: ssl.SSLContext | None = None

    def agent_for(self, host: str) -> str:
        return next((a for domain, a in self._agents.items()
                     if host == domain or host.endswith("." + domain)), self._agent)

    def prepare(self) -> None:
        """Load what the first secure connection needs (0.3 s)."""
        import certifi
        import urllib3  # noqa: F401

        if self._tls is None:
            self._tls = ssl.create_default_context(cafile=certifi.where())

    def request(self, method: str, url: str, *, timeout_s: float, max_bytes: int,
                types: Sequence[str], body: Any = None, secret: str | None = None) -> Download:
        """``body``: sent as JSON; ``secret``: a key for this server (see above). Raises
        :class:`WebError`."""
        deadline = time.monotonic() + timeout_s
        for _ in range(MAX_REDIRECTS + 1):
            answer = self._once(method, url, deadline, max_bytes, types, body, secret)
            if isinstance(answer, Download):
                return answer
            url, method, body, secret = urljoin(url, answer), "GET", None, None
        raise WebError(FAILED, "too many redirections")

    def _addresses(self, host: str, port: int) -> list[str]:
        try:
            found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except (OSError, UnicodeError) as exc:
            raise WebError(OFFLINE, f"the address of {host} was not found") from exc
        # IPv4 first: a computer often has an IPv6 address without a working connection
        addresses = list(dict.fromkeys(str(a[4][0]) for a in sorted(
            found, key=lambda a: a[0] != socket.AF_INET)))
        if not self._allow_private and not all(
                ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses):
            raise WebError(BLOCKED_ADDRESS, f"{host} is not an address on the public internet")
        return addresses

    def _once(self, method: str, url: str, deadline: float, max_bytes: int,
              types: Sequence[str], body: Any, secret: str | None = None) -> Download | str:
        """One request; a string is the address it redirects to."""
        import urllib3

        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username:
            raise WebError(BLOCKED_ADDRESS, "not a web address")
        try:
            port = parts.port or (443 if parts.scheme == "https" else 80)
            host = parts.hostname.encode("idna").decode("ascii")
        except (ValueError, UnicodeError) as exc:
            raise WebError(FAILED, "not a valid web address") from exc
        if not self._allow_private and port not in (80, 443):
            raise WebError(BLOCKED_ADDRESS, "not the usual port of a web server")
        headers = {"Host": host if port in (80, 443) else f"{host}:{port}",
                   "User-Agent": self.agent_for(host), "Accept": ", ".join(types),
                   "Accept-Language": "en", "Accept-Encoding": "gzip, deflate"}
        data = None
        if body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
        if secret and (parts.scheme == "https" or self._allow_private):
            headers["Authorization"] = f"Bearer {secret}"
        target = quote(parts.path or "/", safe="/%:@!$&'()*+,;=~-._") + (
            "?" + quote(parts.query, safe="/%:@!$&'()*+,;=~-._?") if parts.query else "")
        problem: Exception | None = None
        for address in self._addresses(host, port)[:2]:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            if parts.scheme == "https":
                self.prepare()
                pool = urllib3.HTTPSConnectionPool(address, port, ssl_context=self._tls,
                                                   server_hostname=host, assert_hostname=host)
            else:
                pool = urllib3.HTTPConnectionPool(address, port)
            try:
                with pool:
                    response = pool.urlopen(
                        method, target, body=data, headers=headers, retries=False,
                        redirect=False, preload_content=False, assert_same_host=False,
                        timeout=urllib3.Timeout(connect=min(left, 3.0), read=left))
                    try:
                        return self._read(response, url, deadline, max_bytes, types)
                    finally:
                        response.close()
            except urllib3.exceptions.ConnectTimeoutError as exc:
                problem = WebError(OFFLINE, f"{host} could not be reached")
                problem.__cause__ = exc
            except (urllib3.exceptions.TimeoutError, TimeoutError) as exc:
                raise WebError(TIMEOUT, f"{host} did not answer in time") from exc
            except urllib3.exceptions.NewConnectionError as exc:
                problem = WebError(OFFLINE, f"{host} could not be reached")
                problem.__cause__ = exc
            except (urllib3.exceptions.HTTPError, OSError) as exc:
                raise WebError(FAILED, f"the connection to {host} broke "
                                       f"({type(exc).__name__})") from exc
        raise problem or WebError(TIMEOUT, f"{host} did not answer in time")

    @staticmethod
    def _read(response: Any, url: str, deadline: float, max_bytes: int,
              types: Sequence[str]) -> Download | str:
        status, kind = response.status, response.headers.get("Content-Type", "")
        kind = kind.split(";")[0].strip().lower()
        if status in (301, 302, 303, 307, 308) and response.headers.get("Location"):
            return str(response.headers["Location"])
        if status in (202, 401, 402, 403, 429, 503):  # 202: "prove that you are human"
            wait = str(response.headers.get("Retry-After", ""))
            raise WebError(LIMIT if status in (402, 429) else REFUSED,
                           f"the server refused the request (HTTP {status})",
                           float(wait) if wait.isdigit() else None)
        if status != 200:
            raise WebError(FAILED, f"HTTP {status}")
        if kind and kind not in types:
            raise WebError(WRONG_TYPE, f"not a page with text but {kind}")
        chunks, size = [], 0
        while size <= max_bytes:
            if time.monotonic() > deadline:
                raise WebError(TIMEOUT, "the page took too long")
            chunk = response.read1(65536, decode_content=True)
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        return Download(url, status, kind, b"".join(chunks)[:max_bytes], size > max_bytes)
