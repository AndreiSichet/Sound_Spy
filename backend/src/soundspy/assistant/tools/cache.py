"""The web tool's cache: the only file of this package that writes anything (step 11).

Search results and the text of pages are kept for ``web.cache_days`` (default one day) under
``paths.processed`` on D:, one JSON file each, named by a hash. Asking the same thing twice then
costs neither time nor another request to a service with a daily limit. Files that are too old are
deleted when the program starts, the oldest also when there are more than ``MAX_FILES``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

MAX_FILES = 2000
FOLDER = "assistant_web_cache"


class DiskCache:
    def __init__(self, folder: Path, days: float) -> None:
        self.folder, self.max_age_s = Path(folder), days * 86400.0
        self._lock = threading.Lock()

    def _file(self, kind: str, key: str) -> Path:
        digest = hashlib.sha256(f"{kind}\n{key}".encode()).hexdigest()[:40]
        return self.folder / f"{kind}-{digest}.json"

    def get(self, kind: str, key: str) -> Any | None:
        """The stored value, or None: unknown, too old or unreadable."""
        try:
            data = json.loads(self._file(kind, key).read_text(encoding="utf-8"))
            if data["key"] != key or not 0 <= time.time() - data["time"] < self.max_age_s:
                return None
            return data["value"]
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def put(self, kind: str, key: str, value: Any) -> None:
        """Never fails: without a writable folder there is just no cache."""
        if self.max_age_s <= 0:
            return
        path = self._file(kind, key)
        part = path.with_suffix(f".{threading.get_ident()}.part")
        with self._lock, contextlib.suppress(OSError):
            self.folder.mkdir(parents=True, exist_ok=True)
            part.write_text(json.dumps({"time": time.time(), "key": key, "value": value},
                                       ensure_ascii=False), encoding="utf-8")
            os.replace(part, path)

    def forget(self, kind: str, key: str) -> None:
        with self._lock, contextlib.suppress(OSError):
            self._file(kind, key).unlink(missing_ok=True)

    def prune(self) -> int:
        """Delete what is too old (and the oldest above ``MAX_FILES``); returns how many."""
        deleted = 0
        if self.max_age_s <= 0:  # not used now (evaluation): what is stored stays for the app
            return deleted
        with self._lock, contextlib.suppress(OSError):
            files = sorted(((f.stat().st_mtime, f) for f in self.folder.glob("*-*.*")
                            if f.suffix in (".json", ".part")), reverse=True)
            for i, (modified, file) in enumerate(files):
                if i >= MAX_FILES or time.time() - modified > self.max_age_s:
                    with contextlib.suppress(OSError):
                        file.unlink()
                        deleted += 1
        return deleted
