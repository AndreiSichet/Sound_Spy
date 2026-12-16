"""Ollama's local HTTP API (step 10).

Ollama (https://ollama.com, MIT License) is a program that runs in the background, keeps language
models on the graphics card and answers on ``http://127.0.0.1:11434``. This module speaks its
plain JSON API with Python's standard library. The official ``ollama`` package was not needed: the
assistant uses five simple requests, and it must be able to **stop** an answer from another
thread at any moment, also while the model still reads the question. Closing the connection does
that (Ollama then stops computing), and ``http.client`` gives access to the connection.

Streams are one JSON object per line. Ollama sends nothing, not even the status line, before the
model wrote its first word, so the wait for the first line has its own, longer timeout
(``load_timeout_s``: the model may have to be loaded first); after that ``request_timeout_s``
applies to every gap.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import re
import select
import socket
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from soundspy.config import LlmConfig
from soundspy.llm.base import (
    FAILED,
    MISSING,
    NOT_RUNNING,
    TIMEOUT,
    ChatDone,
    ChatEvent,
    ChatStats,
    ChatStream,
    LLMClient,
    LLMError,
    Message,
    TextDelta,
    ToolCall,
)

NOT_RUNNING_TEXT = "Ollama isn't running. Start it from the Start menu, then ask again."
QUICK_S = 5.0  # for requests that only read a list


def _s(nanoseconds: Any) -> float:
    return round(float(nanoseconds or 0) / 1e9, 4)


class _Request:
    """One HTTP request whose connection another thread may cut."""

    def __init__(self, host: str, port: int, connect_timeout_s: float) -> None:
        self._conn = http.client.HTTPConnection(host, port, timeout=connect_timeout_s)
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self.cancelled = False

    def send(self, method: str, path: str, body: dict[str, Any] | None,
             timeout_s: float) -> http.client.HTTPResponse:
        try:
            self._conn.connect()
        except OSError as exc:
            raise LLMError(NOT_RUNNING, NOT_RUNNING_TEXT) from exc
        with self._lock:
            self._sock = self._conn.sock
            self._sock.settimeout(timeout_s)
            if self.cancelled:
                raise ConnectionAbortedError
        data = None if body is None else json.dumps(body).encode("utf-8")
        self._conn.request(method, path, data, {"Content-Type": "application/json"})
        # The long wait is the one for the first byte. On Windows `shutdown` does not wake a
        # thread that waits for data, so look for a cancellation in between.
        deadline = time.monotonic() + timeout_s
        while not select.select([self._sock], [], [], 0.05)[0]:
            if self.cancelled:
                raise ConnectionAbortedError
            if time.monotonic() > deadline:
                raise TimeoutError
        return self._conn.getresponse()

    def set_timeout(self, seconds: float) -> None:
        if self._sock is not None:
            self._sock.settimeout(seconds)

    def cancel(self) -> None:
        with self._lock:
            self.cancelled = True
            sock = self._sock
        if sock is not None:  # Ollama notices, stops computing and closes its side
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

    def close(self) -> None:
        self._conn.close()


class OllamaStream(ChatStream):
    def __init__(self, client: OllamaClient, body: dict[str, Any]) -> None:
        self._request = client._request()
        self._events = self._run(client, body)

    @property
    def cancelled(self) -> bool:
        return self._request.cancelled

    def cancel(self) -> None:
        self._request.cancel()

    def __next__(self) -> ChatEvent:
        return next(self._events)

    def _run(self, client: OllamaClient, body: dict[str, Any]) -> Iterator[ChatEvent]:
        text: list[str] = []
        calls: list[ToolCall] = []
        for data in client._lines(self._request, "/api/chat", body):
            message = data.get("message") or {}
            if piece := message.get("content"):
                text.append(piece)
                yield TextDelta(piece)
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                arguments = function.get("arguments")
                calls.append(ToolCall(str(function.get("name", "")),
                                      arguments if isinstance(arguments, dict) else {}))
                yield calls[-1]
            if data.get("done"):
                yield ChatDone("".join(text), tuple(calls), ChatStats(
                    prompt_tokens=int(data.get("prompt_eval_count") or 0),
                    answer_tokens=int(data.get("eval_count") or 0),
                    load_s=_s(data.get("load_duration")),
                    prompt_s=_s(data.get("prompt_eval_duration")),
                    answer_s=_s(data.get("eval_duration")),
                    done_reason=str(data.get("done_reason") or "stop")))
                return


class OllamaClient(LLMClient):
    def __init__(self, config: LlmConfig, model: str | None = None) -> None:
        """``model``: a key of ``llm.models`` (default: the configured one)."""
        self.config = config
        self.spec = config.models[model or config.model]
        url = urlsplit(config.host)
        self._host, self._port = url.hostname or "127.0.0.1", url.port or 11434

    @property
    def name(self) -> str:
        return self.spec.title

    # --- requests ------------------------------------------------------------------------------

    def _request(self) -> _Request:
        return _Request(self._host, self._port, self.config.connect_timeout_s)

    def _error(self, status: int, body: bytes) -> LLMError:
        try:
            detail = str(json.loads(body)["error"])
        except (ValueError, KeyError, TypeError):
            detail = body.decode("utf-8", "replace")[:200] or f"HTTP {status}"
        if status == 404:
            return LLMError(MISSING, f"The language model {self.name} is not installed. In the "
                                     "backend folder, run: soundspy llm pull")
        return LLMError(FAILED, f"Ollama reported a problem: {detail}")

    def _lines(self, request: _Request, path: str, body: dict[str, Any],
               first_s: float | None = None) -> Iterator[dict[str, Any]]:
        """The JSON lines of a streamed reply; ends silently when cancelled."""
        wait = self.config.load_timeout_s if first_s is None else first_s
        try:
            response = request.send("POST", path, body, wait)
            if response.status != 200:
                raise self._error(response.status, response.read())
            request.set_timeout(self.config.request_timeout_s)
            wait = self.config.request_timeout_s
            finished = False
            for line in response:
                if request.cancelled:
                    return
                if not line.strip():
                    continue
                data = json.loads(line)
                if data.get("error"):
                    raise LLMError(FAILED, f"Ollama reported a problem: {data['error']}")
                finished = bool(data.get("done")) or data.get("status") == "success"
                yield data
            if not finished and not request.cancelled:
                raise LLMError(FAILED, "Ollama stopped in the middle of the answer.")
        except TimeoutError as exc:
            if not request.cancelled:
                raise LLMError(TIMEOUT, f"The language model did not answer within {wait:.0f} "
                                        "seconds.") from exc
        except (OSError, http.client.HTTPException, ValueError) as exc:
            if not request.cancelled:
                raise LLMError(FAILED, "The connection to Ollama broke "
                                       f"({type(exc).__name__}).") from exc
        finally:
            request.close()

    def _json(self, method: str, path: str, body: dict[str, Any] | None = None,
              timeout_s: float = QUICK_S) -> dict[str, Any]:
        request = self._request()
        try:
            response = request.send(method, path, body, timeout_s)
            data = response.read()
            if response.status != 200:
                raise self._error(response.status, data)
            return json.loads(data or b"{}")
        except TimeoutError as exc:
            raise LLMError(TIMEOUT, f"Ollama did not answer within {timeout_s:.0f} seconds."
                           ) from exc
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise LLMError(FAILED, f"The connection to Ollama broke ({type(exc).__name__})."
                           ) from exc
        finally:
            request.close()

    # --- chat ----------------------------------------------------------------------------------

    def options(self, **changes: Any) -> dict[str, Any]:
        """The same for every request: another ``num_ctx`` or ``num_gpu`` would make Ollama load
        the model again."""
        c = self.config
        return {**self.spec.options, "num_ctx": c.num_ctx, "num_gpu": c.num_gpu,
                "temperature": c.temperature, "top_p": c.top_p,
                "num_predict": c.max_answer_tokens, **changes}

    def chat(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None = None,
             *, options: dict[str, Any] | None = None) -> OllamaStream:
        body: dict[str, Any] = {
            "model": self.spec.name, "messages": [_as_dict(m) for m in messages], "stream": True,
            "keep_alive": f"{self.config.keep_alive_min:g}m",
            "options": self.options(**(options or {}))}
        if self.spec.thinking:
            body["think"] = False  # the hidden reasoning costs many seconds
        if tools:
            body["tools"] = list(tools)
        return OllamaStream(self, body)

    # --- the server and its models -------------------------------------------------------------

    def version(self) -> str:
        return str(self._json("GET", "/api/version").get("version", "?"))

    def running(self) -> bool:
        try:
            self.version()
        except LLMError:
            return False
        return True

    def installed(self) -> list[str]:
        return [str(m["name"]) for m in self._json("GET", "/api/tags").get("models", [])]

    def is_installed(self, name: str | None = None) -> bool:
        wanted = name or self.spec.name
        return any(n.removesuffix(":latest") == wanted.removesuffix(":latest")
                   for n in self.installed())

    def show(self, name: str | None = None) -> dict[str, Any]:
        return self._json("POST", "/api/show", {"model": name or self.spec.name})

    def files(self, name: str | None = None) -> list[Path]:
        """Where the model's weights are on disk (the server only says so in the model's
        definition)."""
        found = re.findall(r"^FROM\s+(.+sha256[-:][0-9a-f]{64})\s*$",
                           str(self.show(name).get("modelfile", "")), re.MULTILINE)
        return [Path(f.strip().strip('"')) for f in found]

    def loaded(self) -> dict[str, Any] | None:
        """The configured model as it is in memory now: ``size``, ``size_vram`` in bytes (the
        rest runs on the processor), or None."""
        for m in self._json("GET", "/api/ps").get("models", []):
            if str(m.get("name", "")).removesuffix(":latest") == self.spec.name.removesuffix(
                    ":latest"):
                return m
        return None

    def load(self) -> None:
        """Load the model and let it read a short prompt; raises :class:`LLMError`."""
        self._json("POST", "/api/generate", {
            "model": self.spec.name, "keep_alive": f"{self.config.keep_alive_min:g}m",
            "options": self.options(), "stream": False}, self.config.load_timeout_s)

    def unload(self, wait_s: float = 10.0) -> bool:
        """Free the model's memory; waits until it is really free (another model is about to
        need it). False: it was not loaded, or Ollama is not running."""
        try:
            if self.loaded() is None:
                return False
            self._json("POST", "/api/generate",
                       {"model": self.spec.name, "keep_alive": 0, "stream": False}, wait_s)
            deadline = time.monotonic() + wait_s
            while self.loaded() is not None and time.monotonic() < deadline:
                time.sleep(0.05)
        except LLMError:
            return False
        return True

    def pull(self, name: str, progress: Callable[[str, float | None], None]) -> None:
        """Download a model from Ollama's library. ``progress(what, share)``."""
        for data in self._lines(self._request(), "/api/pull", {"model": name, "stream": True},
                                first_s=60.0):
            total = data.get("total")
            progress(str(data.get("status", "")),
                     (data.get("completed") or 0) / total if total else None)

    def create(self, name: str, body: dict[str, Any]) -> None:
        self._json("POST", "/api/create", {"model": name, "stream": False, **body}, 120.0)


def _as_dict(m: Message) -> dict[str, Any]:
    out: dict[str, Any] = {"role": m.role, "content": m.content}
    if m.tool_calls:
        out["tool_calls"] = [{"function": {"name": c.name, "arguments": c.arguments}}
                             for c in m.tool_calls]
    if m.tool_name:
        out["tool_name"] = m.tool_name
    return out
