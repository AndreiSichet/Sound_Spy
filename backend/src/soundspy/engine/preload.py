"""``ModelPreloader``: load and warm the live models once, when the server starts (step 08).

Before step 08 the first session after a server start loaded every model itself (the Waveformer
checkpoint, DeepFilterNet3 with its ONNX export check, the detector) and set up CUDA, about
5-12 s on the laptop, and the first chunks met freshly started models. Now the server starts a
background thread right after the API is up; it

1. loads the **Waveformer** core and runs a few model steps (CUDA's process-wide set-up, the
   traced step graphs, cuDNN's kernel choice: all cached in the process),
2. loads **DeepFilterNet3** (ONNX Runtime session, checked against PyTorch) and runs it,
3. loads the **detector** on the device the live chain will give it (the CPU when the
   Waveformer uses the graphics card) and runs one window,

through the same cached loaders the chain uses, so a session's ``build_chain`` finds them
ready. What is per thread (PyTorch's thread count, a thread's first CUDA call) is still warmed by
the session's own ``chain.start()`` on its worker, now in milliseconds. A session started while
the preloader works waits for it in state ``"warming"`` (``wait``, with progress messages).

A step that fails is recorded and skipped: the session then reports its own fallback (e.g. no
speech enhancer) exactly as without preloading.

**One mode at a time** (step 09). The graphics card has 4 GB, and the language model (step 10)
needs most of it. So the plan belongs to a mode, and :class:`ModelResidency` keeps only the
current mode's models in memory:

=============  ==========================================================================
mode           models
=============  ==========================================================================
``semantic``   Waveformer (graphics card), DeepFilterNet3 and the detector (CPU)
``assistant``  DeepFilterNet3 (CPU), the speech recogniser and, last, the language model
               (graphics card; it lives in Ollama's process, ``llm/models.py``). The voice
               (CPU, step 12) is loaded by ``tts/speech.py``, only if answers are spoken
=============  ==========================================================================

Starting a session of the other mode first frees what only the old mode used, then loads the
rest (DeepFilterNet3 stays: both use it). The language model is the first thing to go, and the
next step waits until its memory is really free. The server preloads ``semantic`` when it starts;
``ModelResidency.close`` frees the language model when it stops (Ollama would keep it). A mode that
is left again while its models are still loading loads no further ones (step 13: without that,
thirty quick changes meant thirty complete loads, one after the other).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from soundspy.config import AppConfig
from soundspy.engine import resources
from soundspy.engine.modes import Mode

log = logging.getLogger(__name__)


@dataclass
class Step:
    name: str  # shown to the user ("the speech enhancer")
    run: Callable[[], None]
    seconds: float | None = None
    error: str | None = None


class ModelPreloader:
    def __init__(self, config: AppConfig, method: str | None = None,
                 mode: Mode | str = Mode.SEMANTIC) -> None:
        self.config = config
        self.mode = Mode(mode)
        self.method = method or config.extraction.method
        self.state = "idle"  # idle | loading | ready | error
        self.current: str | None = None
        self.started_at: float | None = None
        self.seconds: float | None = None
        self.memory: dict[str, Any] | None = None
        self._done = threading.Event()
        self._unwanted = threading.Event()  # the user has gone on to the other mode
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._wf_device: str | None = None
        self.before: Callable[[], Any] | None = None  # e.g. free the other mode's models first
        self.steps = self._plan()

    # --- the plan ------------------------------------------------------------------------------

    def _plan(self) -> list[Step]:
        cfg = self.config
        ext = cfg.extraction
        steps: list[Step] = []
        if self.mode is Mode.ASSISTANT:
            steps = [Step("the speech enhancer", self._speech),
                     Step("the speech recogniser", self._asr)]
            if cfg.llm is not None:
                steps.append(Step("the language model", self._llm))
            return steps
        if self.method in ("hybrid", "neural_tse") and ext.neural_tse.checkpoint is not None:
            steps.append(Step("the Waveformer", self._waveformer))
        if self.method == "hybrid":
            steps.append(Step("the speech enhancer", self._speech))
        if cfg.detection is not None and cfg.detection.checkpoint is not None:
            steps.append(Step("the sound detector", self._detector))
        return steps

    def _waveformer(self) -> None:
        import numpy as np

        from soundspy.extraction.neural_tse import WaveformerStream, load_neural_core

        neural = self.config.extraction.neural_tse
        core = load_neural_core(Path(neural.checkpoint), neural.live.device)
        self._wf_device = core.device.type
        stream = WaveformerStream(core, neural.live)
        stream.configure(48000)
        stream.start()  # traced steps, CUDA set-up, cuDNN's choices
        label = np.zeros(len(core.labels), dtype=np.float32)
        for _ in range(3):
            core.step(np.zeros(core.context + 2 * core.hop + core.lookahead, np.float32), label,
                      core.init_state())

    def _speech(self) -> None:
        from soundspy.config import speech_model_dir
        from soundspy.extraction.speech_enhancer import SpeechEnhancer, load_speech_core

        sp = self.config.extraction.hybrid.speech
        core = load_speech_core(speech_model_dir(self.config), sp.device,
                                post_filter=sp.post_filter, backend=sp.backend,
                                cpu_threads=sp.cpu_threads)
        SpeechEnhancer(core, atten_lim_db=sp.atten_lim_db, cpu_threads=sp.cpu_threads,
                       input_gain_db=sp.input_gain_db).start()

    def _asr(self) -> None:
        from soundspy.asr import whisper

        whisper.load_transcriber(self.config).start()

    def _llm(self) -> None:
        from soundspy.llm import models

        models.load_model(self.config)

    def _detector(self) -> None:
        from soundspy.detection.inference import load_core

        det = self.config.detection
        device = det.live.device
        if (self._wf_device == "cuda" and self.config.extraction.neural_tse.live.detector_on_cpu
                and device == "auto"):
            device = "cpu"  # as engine.factory.detector_device decides for the live chain
        load_core(Path(det.checkpoint), device).warm_up()

    # --- running -------------------------------------------------------------------------------

    def start(self) -> None:
        """Run the plan in a background thread (returns at once)."""
        with self._lock:
            if self._thread is not None:
                return
            self._thread = threading.Thread(target=self.run, name="soundspy-preload",
                                            daemon=True)
        self._thread.start()

    def run(self) -> None:
        """Run the plan on this thread."""
        with self._lock:
            self.state, self.started_at = "loading", time.monotonic()
        failed = False
        if self.before is not None:
            self.before()
            self.before = None  # it knows the preloader before this one, and that one its own
        for step in self.steps:
            if self._unwanted.is_set():
                log.info("loading the models of %s was given up", self.mode.value)
                break
            with self._lock:
                self.current = step.name
            started = time.perf_counter()
            try:
                step.run()
            except Exception as exc:  # noqa: BLE001 - the session reports its own fallback
                step.error = f"{type(exc).__name__}: {exc}"
                failed = True
                log.warning("preloading %s failed: %s", step.name, step.error)
            step.seconds = round(time.perf_counter() - started, 2)
            log.info("preloaded %s in %.1f s", step.name, step.seconds)
        with self._lock:
            self.current = None
            self.seconds = round(time.monotonic() - (self.started_at or time.monotonic()), 2)
            self.state = "error" if failed and all(s.error for s in self.steps) else "ready"
            self.memory = resources.snapshot()
        vram = self.memory.get("vram_reserved_mb")
        log.info("models ready in %.1f s (RAM %s MB, graphics card %s)", self.seconds,
                 self.memory.get("ram_mb"), "not used" if vram is None else f"{vram} MB")
        self._done.set()

    def give_up(self) -> None:
        """Load no further models; the one being loaded now is finished (nothing can stop that)."""
        self._unwanted.set()

    @property
    def unwanted(self) -> bool:
        return self._unwanted.is_set()

    @property
    def done(self) -> bool:
        return self._done.is_set() or (not self.steps and self.before is None)

    def wait(self, progress: Callable[[str], None] | None = None,
             stopping: Callable[[], bool] | None = None, timeout: float | None = None) -> bool:
        """Wait until the plan has run (True) or ``stopping()`` / the timeout (False); reports
        ``progress("Preparing models: <step> (k/n)")`` whenever the step changes."""
        deadline = None if timeout is None else time.monotonic() + timeout
        shown = None
        while not self.done:
            if stopping is not None and stopping():
                return False
            if deadline is not None and time.monotonic() >= deadline:
                return False
            message = self.message
            if progress is not None and message != shown:
                progress(message)
                shown = message
            self._done.wait(0.1)
        return True

    @property
    def message(self) -> str:
        with self._lock:
            done = sum(1 for s in self.steps if s.seconds is not None)
            current = self.current
        if current is None:
            return "Preparing models"
        return f"Preparing models: loading {current} ({done + 1}/{len(self.steps)})"

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": self.mode.value,
                "state": self.state if self.steps else "ready",
                "current": self.current,
                "done": sum(1 for s in self.steps if s.seconds is not None),
                "total": len(self.steps),
                "seconds": self.seconds,
                "steps": [{"name": s.name, "seconds": s.seconds, "error": s.error}
                          for s in self.steps],
                "memory": self.memory,
            }


def release_models(mode: Mode | str, config: AppConfig) -> None:
    """Free the models that only ``mode`` uses (graphics card first of all)."""
    import gc
    import sys

    free: list[Callable[[], Any]] = []  # once nothing refers to the models any more
    if Mode(mode) is Mode.ASSISTANT:
        from soundspy.asr import whisper

        if config.llm is not None:
            from soundspy.llm import models

            models.unload_model(config)
        whisper.unload_transcriber()
        if "soundspy.tts.kokoro" in sys.modules:
            from soundspy.tts.kokoro import unload_synthesizer

            unload_synthesizer()
    elif "torch" in sys.modules:  # without it no such model was ever loaded
        from soundspy.detection.inference import unload_cores
        from soundspy.extraction.neural_tse import forget_traces, unload_neural_cores

        unload_neural_cores()
        free.append(forget_traces)
        unload_cores("cuda")  # the detector normally runs on the CPU and may stay
    gc.collect()  # a finished session's chain may be part of a reference cycle
    for action in free:
        action()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()  # PyTorch keeps freed memory for itself otherwise


class ModelResidency:
    """Which mode's models are in memory; switching frees the old mode's, loads the new one's."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.current: ModelPreloader | None = None
        self._lock = threading.Lock()

    @property
    def mode(self) -> str | None:
        return self.current.mode.value if self.current is not None else None

    def switch(self, mode: Mode | str, method: str | None = None) -> ModelPreloader:
        """The preloader of ``mode``, started in the background (returns at once when its models
        are there or on their way). Only call it while no session of another mode runs."""
        mode = Mode(mode)
        with self._lock:
            current = self.current
            if current is not None and current.mode is mode:
                return current
            preloader = ModelPreloader(self.config, method, mode)
            if current is not None:
                current.give_up()

            def free_the_other_mode() -> None:
                if current is not None:  # e.g. the server's preloading is still under way
                    current.wait()
                if preloader.unwanted:  # the next one waits for this one, and frees what is there
                    return
                for other in Mode:
                    if other is not mode:
                        release_models(other, self.config)

            preloader.before = free_the_other_mode
            self.current = preloader
            preloader.start()
            return preloader

    def prepare(self, mode: Mode | str, progress: Callable[[str], None] | None = None,
                stopping: Callable[[], bool] | None = None) -> None:
        """A session's first warm-up step: its mode's models, nothing else."""
        preloader = self.switch(mode)
        if not preloader.done:
            preloader.wait(progress, stopping)

    def status(self) -> dict[str, Any] | None:
        return self.current.status() if self.current is not None else None

    def close(self) -> None:
        """The app stops. Its own models end with the process; the language model lives in
        Ollama's, which would keep it on the graphics card."""
        if self.mode == Mode.ASSISTANT.value and self.config.llm is not None:
            from soundspy.llm import models

            models.unload_model(self.config)
