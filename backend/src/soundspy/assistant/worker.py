"""``JobWorker``: one thread that does slow jobs in order (step 09; answers: step 10).

Recognition takes tenths of a second and an answer takes seconds, far longer than a 20 ms audio
chunk, so neither runs on the audio thread: the recorder only puts the utterance into a queue.
Jobs run one at a time in the order they came; pressing the button again while one is being
transcribed just queues the next one. The assistant has two of these threads: recognition
(``soundspy-asr``) and answers (``soundspy-llm``), so that a question is written down at once also
while an answer is still being stopped.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)

ASR_THREAD, LLM_THREAD = "soundspy-asr", "soundspy-llm"


class JobWorker:
    def __init__(self, handle: Callable[[Any], None],
                 on_change: Callable[[], None] | None = None, name: str = ASR_THREAD) -> None:
        """``handle(job)`` runs on the worker's thread and reports its own failures;
        ``on_change()`` is called there after the number of open jobs changed."""
        self.name = name
        self._handle = handle
        self._on_change = on_change or (lambda: None)
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._open = 0
        self._lock = threading.Lock()
        self._stopping = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=self.name, daemon=True)
        self._thread.start()

    @property
    def pending(self) -> int:
        """Jobs waiting or running."""
        return self._open

    def submit(self, job: Any) -> bool:
        """Queue a job (returns at once); False after ``stop``."""
        with self._lock:
            if self._stopping:
                return False
            self._open += 1
        self._queue.put(job)
        return True

    def _run(self) -> None:
        while (job := self._queue.get()) is not None:
            try:
                if not self._stopping:
                    self._handle(job)
            except Exception:  # noqa: BLE001 - one bad job must not end the worker
                log.exception("a job of %s failed", self.name)
            with self._lock:
                self._open -= 1
            self._on_change()

    def stop(self, timeout: float = 10.0) -> None:
        """Finish the running job, drop the waiting ones, end the thread."""
        with self._lock:
            self._stopping = True
        self._queue.put(None)
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
            if thread.is_alive():
                log.error("the thread %s did not stop within %.0f s", self.name, timeout)
