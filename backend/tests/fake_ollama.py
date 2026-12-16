"""A stand-in for the Ollama server (step 10): the part of its HTTP API that ``soundspy.llm`` uses,
on a free port of this computer. No model, no graphics card, no download.

Every chat request takes the next entry of ``server.replies`` (or ``server.default``)::

    "A GPU is a chip."                     the text, word by word
    Reply(calls=[("get_x", {"item": 1})])  the model asks for tools
    Reply("slow", first_s=0.3, gap_s=0.1)  waits before the first word / between words
    Reply("half", breaks=True)             the connection breaks in the middle
    Reply(error="out of memory", status=500)
    a function (body) -> one of these

``server.chats`` holds the requests, ``server.log`` every call in order, ``server.loaded`` the name
of the model in memory.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass
class Reply:
    text: str = ""
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    first_s: float = 0.0
    gap_s: float = 0.0
    breaks: bool = False
    error: str | None = None
    status: int = 200
    done_reason: str = "stop"


class FakeOllama(ThreadingHTTPServer):
    Reply = Reply  # tests cannot import this file
    daemon_threads = True
    version = "0.40.22"

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.replies: list[str | Reply | Callable[[dict[str, Any]], str | Reply]] = []
        self.default: str | Reply | Callable = "That is a short answer."
        self.installed: dict[str, dict[str, Any]] = {}  # name -> what /api/show says
        self.library: dict[str, dict[str, Any]] = {}  # what can be pulled
        self.loaded: str | None = None
        self.load_s = 0.0
        self.gpu_share = 1.0
        self.size = 2_000_000_000
        self.chats: list[dict[str, Any]] = []
        self.log: list[str] = []
        self.on_call: Callable[[str], None] = lambda what: None
        self.cut_off = threading.Event()  # a client closed the connection during a reply
        self._thread = threading.Thread(target=self.serve_forever, args=(0.02,), daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def install(self, name: str, sha: str = "a" * 64, folder: str = "D:/models") -> None:
        self.installed[name] = {"modelfile": f"# Modelfile\nFROM {folder}/blobs/sha256-{sha}\n",
                                "template": "{{ .Prompt }}", "parser": "p"}

    def start(self) -> FakeOllama:
        self._thread.start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()
        self._thread.join(5)

    def handle_error(self, request, client_address) -> None:
        pass  # a closed connection is part of the tests

    def note(self, what: str) -> None:
        self.log.append(what)
        self.on_call(what)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: FakeOllama

    def log_message(self, *args) -> None:
        pass

    def _json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _line(self, data: Any) -> None:
        body = json.dumps(data).encode() + b"\n"
        self.wfile.write(f"{len(body):x}\r\n".encode() + body + b"\r\n")
        self.wfile.flush()

    def _stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _missing(self, name: str) -> None:
        self._json({"error": f"model '{name}' not found"}, 404)

    def do_GET(self) -> None:
        s = self.server
        if self.path == "/api/version":
            self._json({"version": s.version})
        elif self.path == "/api/tags":
            self._json({"models": [{"name": n} for n in s.installed]})
        elif self.path == "/api/ps":
            self._json({"models": [] if s.loaded is None else [
                {"name": s.loaded, "size": s.size, "size_vram": int(s.size * s.gpu_share),
                 "context_length": 4096}]})
        else:
            self._json({"error": "unknown path"}, 404)

    def do_POST(self) -> None:
        s = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        name = str(body.get("model", ""))
        if self.path == "/api/show":
            return self._json(s.installed[name]) if name in s.installed else self._missing(name)
        if self.path == "/api/create":
            s.note(f"create {name}")
            sha = next(iter(body["files"].values())).removeprefix("sha256:")
            s.install(name, sha)
            return self._json({"status": "success"})
        if self.path == "/api/pull":
            s.note(f"pull {name}")
            self._stream()
            if name not in s.library:
                self._line({"error": "pull model manifest: file does not exist"})
            else:
                for done in (0, 50, 100):
                    self._line({"status": "pulling weights", "total": 100, "completed": done})
                s.installed[name] = s.library[name]
                self._line({"status": "success"})
            self.wfile.write(b"0\r\n\r\n")
            return None
        if name not in s.installed:
            return self._missing(name)
        if self.path == "/api/generate":
            if body.get("keep_alive") == 0:
                s.note(f"unload {name}")
                s.loaded = None
            else:
                time.sleep(s.load_s)
                s.note(f"load {name}")
                s.loaded = name
            return self._json({"done": True})
        return self._chat(name, body)

    def _chat(self, name: str, body: dict[str, Any]) -> None:
        s = self.server
        s.loaded = name
        warm_up = body["options"].get("num_predict") == 1
        s.note("warm-up" if warm_up else "chat")
        if warm_up:
            reply = Reply("Hi")
        else:
            s.chats.append(body)
            reply = s.replies.pop(0) if s.replies else s.default
            if callable(reply):
                reply = reply(body)
            if isinstance(reply, str):
                reply = Reply(reply)
        try:
            time.sleep(reply.first_s)
            if reply.error is not None and reply.status != 200:
                return self._json({"error": reply.error}, reply.status)
            self._stream()
            words = re.findall(r"\s*\S+\s*$|\s*\S+", reply.text)
            for word in words:
                self._line({"message": {"role": "assistant", "content": word}, "done": False})
                time.sleep(reply.gap_s)
            if reply.error is not None:
                self._line({"error": reply.error})
            if reply.breaks:
                self.close_connection = True
                self.connection.close()
                return None
            if reply.calls:
                self._line({"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": n, "arguments": a}} for n, a in reply.calls]},
                    "done": False})
            self._line({"message": {"role": "assistant", "content": ""}, "done": True,
                        "done_reason": reply.done_reason, "prompt_eval_count": 123,
                        "eval_count": len(words), "load_duration": 1_000_000,
                        "prompt_eval_duration": 20_000_000,
                        "eval_duration": 20_000_000 * max(1, len(words))})
            self.wfile.write(b"0\r\n\r\n")
        except OSError:
            s.cut_off.set()
        return None
