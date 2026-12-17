"""``WhisperTranscriber``: OpenAI's Whisper run by faster-whisper / CTranslate2 (step 09).

Whisper hears 16 kHz audio as a log-mel spectrogram in windows of 30 s and writes the text token
by token. CTranslate2 runs the same weights 3-5 times faster than PyTorch with far less memory
(8-bit weights, ``compute_type``), on the graphics card or the CPU.

* **One utterance = one call** (``transcribe``): resampled with the project's resampler, English,
  ``beam_size`` candidates, no dependence on earlier text (``condition_on_previous_text`` off:
  each question stands alone). The generator faster-whisper returns is consumed here, so the
  measured ``elapsed_s`` is the real time.
* **Windows and CUDA.** CTranslate2 looks for ``cublas64_12.dll`` when the first GPU operation
  runs and fails with "not found or cannot be loaded" if nothing brought it. The CUDA build of
  PyTorch ships exactly that DLL; :func:`preload_cublas` loads it from there by its full path
  (without importing PyTorch), so no NVIDIA package has to be installed.
* **Device.** ``auto``: the graphics card if CTranslate2 sees one and one short test recognition
  works, else the CPU (the reason is kept in ``note``).
* **Names it does not know** (``hotwords``, step 12) are only used in a second look at an utterance
  in which something resembles one of them (``hints.py``); the encoder's work is done once.
* **One model in memory.** :func:`load_transcriber` caches it; :func:`unload_transcriber` frees
  it when the app goes back to Sound Focus (``engine/preload.py``).
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path

import numpy as np

from soundspy.asr import hints
from soundspy.asr.base import AsrUnavailable, Segment, Transcriber, Transcript
from soundspy.asr.reject import reject_reason
from soundspy.config import AppConfig, AsrConfig
from soundspy.core.audio import AudioBuffer
from soundspy.dsp.resample import resample

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000


def preload_cublas() -> str | None:
    """Make ``cublas64_12.dll`` available to CTranslate2 (Windows). Returns where it came from,
    ``None`` if it was not found (CTranslate2 then searches ``PATH`` itself)."""
    if sys.platform != "win32":
        return None
    import ctypes
    import importlib.util
    import os

    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        return None
    folder = Path(next(iter(spec.submodule_search_locations))) / "lib"
    dll = folder / "cublas64_12.dll"
    if not dll.is_file():
        return None
    os.add_dll_directory(str(folder))  # cublasLt, which cublas loads itself
    try:
        ctypes.WinDLL(str(dll))  # stays loaded: later searches by name find it
    except OSError as exc:
        log.warning("cannot load %s: %s", dll, exc)
        return None
    return str(dll)


def cuda_available() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # noqa: BLE001 - no package, no driver: no GPU for this
        return False


def asr_available(config: AppConfig) -> str | None:
    """``None`` if speech recognition can run, else why not (for the page). Loads nothing."""
    import importlib.util

    from soundspy.asr.models import model_folder

    if importlib.util.find_spec("faster_whisper") is None:
        return 'speech recognition is not installed (pip install -e ".[asr]")'
    try:
        model_folder(config)
    except AsrUnavailable as exc:
        return str(exc)
    return None


class WhisperTranscriber(Transcriber):
    def __init__(self, folder: Path, config: AsrConfig, *, name: str | None = None,
                 device: str | None = None) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise AsrUnavailable('speech recognition is not installed (pip install -e ".[asr]")'
                                 ) from exc

        class Model(WhisperModel):
            """Keeps the encoder's last result: a second look at the same audio starts there."""

            last: tuple[np.ndarray, object] | None = None

            def encode(self, features: np.ndarray) -> object:
                if self.last is None or not np.array_equal(self.last[0], features):
                    self.last = (np.array(features), super().encode(features))
                return self.last[1]

        self.config = config
        self.name = name or config.model
        self.note: str | None = None
        wanted = device or config.device
        if wanted == "auto":
            wanted = "cuda" if cuda_available() else "cpu"
            auto = True
        else:
            auto = False

        def load(kind: str):
            if kind == "cuda":
                preload_cublas()
            compute = config.compute_type_cuda if kind == "cuda" else config.compute_type_cpu
            return Model(str(folder), device=kind, compute_type=compute,
                         cpu_threads=config.cpu_threads, num_workers=1)

        self.device = wanted
        try:
            self._model = load(wanted)
            if wanted == "cuda":
                self._recognise(np.zeros(SAMPLE_RATE, dtype=np.float32))  # finds a missing DLL
        except Exception as exc:  # noqa: BLE001 - driver, DLL or memory problem
            if not (auto and wanted == "cuda"):
                raise AsrUnavailable(f"cannot load the speech recognition model '{self.name}' on "
                                     f"{wanted}: {exc}") from exc
            self.note = f"the graphics card cannot run it ({exc}); using the processor"
            log.warning("speech recognition: %s", self.note)
            self.device = "cpu"
            self._model = load("cpu")

    def _recognise(self, samples: np.ndarray, *, hotwords: str | None = None) -> list:
        cfg = self.config
        segments, _ = self._model.transcribe(
            samples, language="en", task="transcribe", beam_size=cfg.beam_size,
            temperature=list(cfg.temperatures), vad_filter=cfg.vad_filter,
            initial_prompt=cfg.initial_prompt, hotwords=hotwords,
            condition_on_previous_text=False, without_timestamps=False)
        return list(segments)  # the generator does the work

    def start(self) -> None:
        """Two short recognitions: the first call sets up the card's kernels."""
        noise = 1e-3 * np.random.default_rng(0).standard_normal(SAMPLE_RATE).astype(np.float32)
        for _ in range(2):
            self._recognise(noise)

    def transcribe(self, audio: AudioBuffer) -> Transcript:
        if audio.num_channels != 1:
            raise ValueError(f"speech recognition takes one channel, got {audio.num_channels} "
                             "(put a ChannelReducer before it)")
        started = time.perf_counter()
        samples = resample(audio, SAMPLE_RATE).samples.reshape(-1)
        samples = np.ascontiguousarray(samples, dtype=np.float32)
        try:
            found = self._recognise(samples)
            first = self._transcript(found, [s.text.strip() for s in found], audio, started)
            if not self.config.hotwords or reject_reason(first, self.config.reject) is not None:
                return first
            texts = self._with_names([s.text for s in first.segments], samples)
            return self._transcript(found, texts, audio, started)
        finally:
            self._model.last = None  # an utterance's data on the graphics card

    def _transcript(self, found: list, texts: list[str], audio: AudioBuffer, started: float
                    ) -> Transcript:
        segments = tuple(Segment(round(s.start, 2), round(s.end, 2), text)
                         for s, text in zip(found, texts, strict=True))
        weights = np.array([max(s.end - s.start, 1e-3) for s in found])
        logprob = no_speech = None
        if found:
            logprob = float(np.average([s.avg_logprob for s in found], weights=weights))
            no_speech = float(np.average([s.no_speech_prob for s in found], weights=weights))
        return Transcript(
            text=" ".join(s.text for s in segments if s.text).strip(), segments=segments,
            avg_logprob=None if logprob is None else round(logprob, 4),
            no_speech_prob=1.0 if no_speech is None else round(no_speech, 4),
            duration_s=round(audio.num_frames / audio.sample_rate, 3), model=self.name,
            device=self.device, elapsed_s=round(time.perf_counter() - started, 4))

    def _with_names(self, texts: list[str], samples: np.ndarray) -> list[str]:
        """The text of every segment with the names of ``hotwords`` (``hints.py``)."""
        names, threshold = self.config.hotwords, self.config.hint_similarity
        places = [i for i, text in enumerate(texts) for _ in text.split()]
        words = hints.spelled(" ".join(texts).split(), names)
        kept = [w for w in words if w]
        if hints.suspicious(" ".join(kept), names, threshold):
            second = self._recognise(samples, hotwords=" ".join(names))
            new = iter(hints.merged(kept, " ".join(s.text.strip() for s in second), names,
                                    threshold))
            words = [next(new) if w else "" for w in words]
        return [" ".join(w for w, place in zip(words, places, strict=True) if place == i and w)
                for i in range(len(texts))]


_LOADED: dict[tuple, WhisperTranscriber] = {}
_LOCK = threading.Lock()


def load_transcriber(config: AppConfig) -> Transcriber:
    """The configured model, loaded once (warm it with ``start()``)."""
    from soundspy.asr.models import model_folder

    folder = model_folder(config)
    key = (str(folder), config.asr)
    with _LOCK:
        found = _LOADED.get(_key(key))
        if found is None:
            _LOADED.clear()  # one model in memory
            found = WhisperTranscriber(folder, config.asr)
            _LOADED[_key(key)] = found
    return found


def _key(key: tuple) -> tuple:
    folder, asr = key
    return (folder, asr.model, asr.device, asr.beam_size, asr.temperatures, asr.vad_filter,
            asr.initial_prompt, asr.hotwords, asr.hint_similarity, asr.compute_type_cuda,
            asr.compute_type_cpu, asr.cpu_threads)


def unload_transcriber() -> bool:
    """Forget the cached model: its memory is freed with the last reference to it."""
    with _LOCK:
        had = bool(_LOADED)
        _LOADED.clear()
    return had
