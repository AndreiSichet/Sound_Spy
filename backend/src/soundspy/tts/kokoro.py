"""The voice: Kokoro-82M (step 12), a small neural text-to-speech model, with ONNX Runtime.

::

    words ─► sounds (phonemes.py) ─► numbers ─► model(sounds, voice, speed) ─► 24 kHz audio

* A **voice** is a table of 510 vectors that describe the speaker; which one is used depends on the
  number of sounds (short sentences are spoken differently from long ones).
* The model computes a whole piece at once, 0.3 to 0.5 s per second of speech on the processor
  (while it is loaded, Windows must not throttle the process: ``engine/cpu.full_speed``). The
  graphics card is left to the recogniser and the language model.
* It puts 330 ms of silence before and 540 ms behind the speech. Both are cut off: the first would
  delay every answer, the second would make the pauses between sentences too long.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import numpy as np

from soundspy.config import AppConfig, TtsConfig
from soundspy.core.audio import AudioBuffer
from soundspy.engine import cpu
from soundspy.tts.base import Cancelled, Synthesizer, TtsUnavailable
from soundspy.tts.phonemes import Phonemizer

log = logging.getLogger(__name__)

SAMPLE_RATE = 24000
LONGEST = 480  # sounds in one piece; the model takes 510
SILENT = 10.0 ** (-50 / 20)  # relative to the loudest part
FRAME = 120  # 5 ms


def trimmed(x: np.ndarray, lead_s: float, tail_s: float = 0.05) -> np.ndarray:
    """Without the silence before and behind the speech, except ``lead_s`` and ``tail_s``."""
    frames = x[:x.size // FRAME * FRAME].reshape(-1, FRAME)
    if not frames.size:
        return x[:0]
    level = np.sqrt(np.einsum("ij,ij->i", frames, frames) / FRAME)  # of every 5 ms
    loud = np.flatnonzero(level > SILENT * max(float(level.max()), 1e-4))
    if not loud.size:
        return x[:0]
    start = max(0, loud[0] * FRAME - round(lead_s * SAMPLE_RATE))
    return x[start:(loud[-1] + 1) * FRAME + round(tail_s * SAMPLE_RATE)]


class KokoroSynthesizer(Synthesizer):
    name = "Kokoro"
    sample_rate = SAMPLE_RATE

    def __init__(self, folder: Path, config: TtsConfig) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise TtsUnavailable('spoken answers are not installed (pip install -e ".[ml,tts]")'
                                 ) from exc
        self.config = config
        self._phonemizer = Phonemizer(folder, config.pronunciations)
        tokenizer = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
        self._ids: dict[str, int] = tokenizer["model"]["vocab"]
        self._voices = {key: np.fromfile(folder / v.file, np.float32).reshape(-1, 1, 256)
                        for key, v in config.voices.items()}
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = config.threads, 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        # Every sentence has a length of its own. The pool keeps the memory between sentences;
        # without it Windows hands out 3 GB in fresh pages each time (a third of the time).
        options.enable_cpu_mem_arena, options.enable_mem_pattern = True, False
        model = next(f for f in config.files if f.endswith(".onnx"))
        self._session = ort.InferenceSession(str(folder / model), options,
                                             providers=["CPUExecutionProvider"])
        self._lock = threading.Lock()  # an answer and a "Play" could ask at the same time
        self._new_run, self._running = ort.RunOptions, None

    def start(self) -> None:
        self.synthesize("Ready.")

    def cancel(self) -> None:
        if (run := self._running) is not None:
            run.terminate = True

    def synthesize(self, text: str, *, voice: str | None = None, speed: float = 1.0
                   ) -> AudioBuffer:
        voice = voice if voice in self._voices else self.config.voice
        with self._lock:
            run = self._running = self._new_run()
            sounds = self._phonemizer(text, british=self.config.voices[voice].british)
            ids = [self._ids[c] for c in sounds if c in self._ids]
            try:
                parts = [self._run(ids[i:i + LONGEST], voice, speed, run)
                         for i in range(0, len(ids), LONGEST)]
            except Exception as exc:
                if run.terminate:
                    raise Cancelled from exc
                raise
            finally:
                self._running = None
        x = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        return AudioBuffer(x.reshape(-1, 1), SAMPLE_RATE)

    def _run(self, ids: list[int], voice: str, speed: float, run) -> np.ndarray:
        wave, = self._session.run(None, {
            "input_ids": np.array([[0, *ids, 0]], np.int64),
            "style": self._voices[voice][len(ids)],
            "speed": np.array([speed], np.float32)}, run)[:1]
        if not np.isfinite(wave).all():  # the half-precision model: every ninth sentence
            raise RuntimeError("the voice model computed no sound")
        return trimmed(wave.reshape(-1).astype(np.float32), self.config.lead_ms / 1000.0)


_LOADED: dict[str, KokoroSynthesizer] = {}
_LOCK = threading.Lock()


def load_synthesizer(config: AppConfig) -> Synthesizer:
    """The configured voice, loaded once (2-4 s, 0.5 GB of memory)."""
    from soundspy.tts.models import model_folder

    folder = model_folder(config)
    with _LOCK:
        found = _LOADED.get(str(folder))
        if found is None:
            found = _LOADED[str(folder)] = KokoroSynthesizer(folder, config.tts)
            cpu.full_speed(True)
            found.start()
    return found


def loaded_synthesizer() -> Synthesizer | None:
    """The voice if it is in memory."""
    return next(iter(_LOADED.values()), None)


def unload_synthesizer() -> bool:
    with _LOCK:
        had = bool(_LOADED)
        _LOADED.clear()
        if had:
            cpu.full_speed(False)
    return had
