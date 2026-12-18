"""Shared pytest fixtures and configuration.

- Replaces ``sounddevice`` with ``FakeSoundDevice`` before any test module is imported, so tests
  never touch audio hardware (CLAUDE.md rule 11). The fake models a Windows laptop: the same
  built-in microphone under MME (name truncated to 31 characters, 44.1 kHz) and under WASAPI
  (full name, 48 kHz), a 6-channel StudioMix array, and output devices. Its ``InputStream`` calls
  the callback from a thread with deterministic per-channel delayed noise.
- Skips tests marked ``gpu`` / ``data`` unless ``--run-gpu`` / ``--run-data`` is given.
- Config fixtures; ``app_config`` points the database and ``data/raw`` at a temporary folder.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
import threading
import time
import types
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent

LAPTOP_MIC = "Microphone Array (Intel® Smart Sound Technology for Digital Microphones)"
STUDIOMIX = "StudioMix 4 Mic Array (UAC1.0)"
FAKE_CHANNEL_DELAY = 3  # samples between consecutive channels of the default signal
FAKE_NOISE_AMPLITUDE = 0.1
STALE_HANDLE_ERROR = "Error starting stream: Unanticipated host error [PaErrorCode -9999]"

SignalFn = Callable[[int, int, int, int], np.ndarray]

_NOISE = np.random.default_rng(1234).standard_normal(1 << 18).astype(np.float32)


def delayed_noise(start: int, frames: int, channels: int, samplerate: int) -> np.ndarray:
    """Noise where channel c is channel 0 delayed by ``c * FAKE_CHANNEL_DELAY`` samples."""
    n = np.arange(start, start + frames)[:, None]
    delays = np.arange(channels)[None, :] * FAKE_CHANNEL_DELAY
    return FAKE_NOISE_AMPLITUDE * _NOISE[(n - delays) % _NOISE.size]


def channel_constant(start: int, frames: int, channels: int, samplerate: int) -> np.ndarray:
    """Every sample of device channel c equals c / 10 (shows which channels were kept)."""
    return np.tile(np.arange(channels, dtype=np.float32) / 10, (frames, 1))


def frame_ramp(start: int, frames: int, channels: int, samplerate: int) -> np.ndarray:
    """Every sample equals its absolute frame number (shows which frames were delivered)."""
    column = np.arange(start, start + frames, dtype=np.float32)[:, None]
    return np.repeat(column, channels, axis=1)


class PortAudioError(Exception):
    pass


class CallbackStop(Exception):  # noqa: N818 - same name as in sounddevice
    pass


class CallbackAbort(Exception):  # noqa: N818
    pass


class WasapiSettings:
    def __init__(self, exclusive: bool = False, auto_convert: bool = False) -> None:
        self.exclusive = exclusive
        self.auto_convert = auto_convert


class FakeInputStream:
    latency = 0.01

    def __init__(
        self,
        fake: FakeSoundDevice,
        *,
        device: int | None = None,
        channels: int | None = None,
        samplerate: float | None = None,
        dtype: str = "float32",
        callback=None,
        blocksize: int = 0,
        extra_settings=None,
        **_: object,
    ) -> None:
        info = fake.devices[device]
        if fake.fail_input_opens > 0:  # like stale WASAPI handles after a jack was plugged
            fake.fail_input_opens -= 1
            raise PortAudioError(STALE_HANDLE_ERROR)
        if channels is None or channels > info["max_input_channels"]:
            raise PortAudioError(f"Invalid number of channels [PaErrorCode -9998]: {channels}")
        hostapi = fake.hostapis[info["hostapi"]]["name"]
        native = int(info["default_samplerate"])
        auto_convert = bool(getattr(extra_settings, "auto_convert", False))
        if hostapi == "Windows WASAPI" and int(samplerate) != native and not auto_convert:
            # Real WASAPI shared mode only accepts the device's own rate.
            raise PortAudioError("Invalid sample rate [PaErrorCode -9997]")
        self.fake = fake
        self.device = device
        self.channels = channels
        self.samplerate = int(samplerate)
        self.dtype = dtype
        self.callback = callback
        self.blocksize = blocksize or 256
        self.extra_settings = extra_settings
        self.closed = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        fake.streams.append(self)

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="fake-input-stream", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        fake, frame, block = self.fake, 0, 0
        period = self.blocksize / self.samplerate / fake.speed
        while not self._stop.is_set():
            if fake.stall_after_frames is not None and frame >= fake.stall_after_frames:
                time.sleep(0.005)
                continue
            data = np.array(
                fake.signal(frame, self.blocksize, self.channels, self.samplerate),
                dtype=np.float32,
            )
            if frame < fake.leading_zero_frames:  # like WASAPI's start-up silence
                data[: fake.leading_zero_frames - frame] = 0.0
            overflow = bool(fake.overflow_every) and block % fake.overflow_every == 0
            status = types.SimpleNamespace(input_overflow=overflow)
            try:
                self.callback(data, self.blocksize, None, status)
            except (CallbackStop, CallbackAbort):
                break
            frame += self.blocksize
            block += 1
            time.sleep(period)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)

    def close(self) -> None:
        self.stop()
        self.closed = True


class FakeOutputStream:
    """Pulls frames through the callback like a sound card and keeps everything it 'played'.

    With ``fake.output_autorun`` False no thread is started; tests call ``pull(frames)`` to run
    exactly one callback, which makes sink tests deterministic.
    """

    latency = 0.012

    def __init__(
        self,
        fake: FakeSoundDevice,
        *,
        device: int | None = None,
        channels: int | None = None,
        samplerate: float | None = None,
        dtype: str = "float32",
        callback=None,
        blocksize: int = 0,
        extra_settings=None,
        **_: object,
    ) -> None:
        info = fake.devices[device]
        if fake.fail_output_opens > 0:
            fake.fail_output_opens -= 1
            raise PortAudioError(STALE_HANDLE_ERROR)
        if channels is None or channels > info["max_output_channels"]:
            raise PortAudioError(f"Invalid number of channels [PaErrorCode -9998]: {channels}")
        hostapi = fake.hostapis[info["hostapi"]]["name"]
        auto_convert = bool(getattr(extra_settings, "auto_convert", False))
        if hostapi == "Windows WASAPI" and int(samplerate) != int(info["default_samplerate"]) \
                and not auto_convert:
            raise PortAudioError("Invalid sample rate [PaErrorCode -9997]")
        self.fake = fake
        self.device, self.channels, self.samplerate = device, channels, int(samplerate)
        self.callback = callback
        self.blocksize = blocksize or 256
        self.extra_settings = extra_settings
        self.played: list[np.ndarray] = []
        self.closed = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        fake.streams.append(self)

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def pull(self, frames: int | None = None) -> np.ndarray:
        frames = frames or self.blocksize
        out = np.full((frames, self.channels), np.nan, dtype=np.float32)
        self.callback(out, frames, None, types.SimpleNamespace(output_underflow=False))
        self.played.append(out.copy())
        return out

    def played_audio(self) -> np.ndarray:
        if not self.played:
            return np.empty((0, self.channels), dtype=np.float32)
        return np.concatenate(self.played)

    def start(self) -> None:
        if self.fake.output_autorun:
            self._thread = threading.Thread(
                target=self._run, name="fake-output-stream", daemon=True
            )
            self._thread.start()

    def _run(self) -> None:
        period = self.blocksize / self.samplerate / self.fake.speed
        while not self._stop.is_set():
            try:
                self.pull()
            except (CallbackStop, CallbackAbort):
                break
            time.sleep(period)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)

    def close(self) -> None:
        self.stop()
        self.closed = True


class FakeDuplexStream:
    """A full-duplex stream wired as an acoustic loopback (step 08): the input hears the
    output ``fake.loopback_delay_frames`` later at ``fake.loopback_gain``, plus quiet noise, and
    optionally a second arrival ``fake.loopback_echo = (extra_frames, gain)`` (an app playing
    the microphone back). Runs block by block on a thread, as fast as the test allows."""

    def __init__(self, fake: FakeSoundDevice, *, device=None, channels=None, samplerate=None,
                 dtype: str = "float32", callback=None, blocksize: int = 0, **_: object) -> None:
        self.fake = fake
        self.device = device
        self.channels = channels
        self.samplerate = int(samplerate)
        self.callback = callback
        self.blocksize = blocksize or 480
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        fake.streams.append(self)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="fake-duplex", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        fake, block = self.fake, self.blocksize
        cin, cout = self.channels
        history = np.zeros(0, dtype=np.float32)
        rng = np.random.default_rng(3)
        produced = 0
        while not self._stop.is_set():
            outdata = np.zeros((block, cout), dtype=np.float32)
            n = np.arange(produced, produced + block)
            heard = np.zeros(block, dtype=np.float32)
            for delay, gain in ((fake.loopback_delay_frames, fake.loopback_gain),
                                *([fake.loopback_echo] if fake.loopback_echo else [])):
                idx = n - delay
                ok = (idx >= 0) & (idx < history.size)
                heard[ok] += gain * history[idx[ok]]
            # the room's noise; it grows by ``loopback_growth_db_per_s`` (feedback building up)
            level = 1e-4 * 10 ** (fake.loopback_growth_db_per_s * produced / self.samplerate / 20)
            indata = np.repeat((heard + level * rng.standard_normal(block)).astype(np.float32)
                               [:, None], cin, axis=1)
            try:
                self.callback(indata, outdata, block, None, None)
            except (CallbackStop, CallbackAbort):
                break
            history = np.concatenate((history, outdata[:, 0]))
            produced += block

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)

    def close(self) -> None:
        self.stop()


class FakeSoundDevice(types.ModuleType):
    """Stand-in for the ``sounddevice`` module (see module docstring)."""

    PortAudioError = PortAudioError
    CallbackStop = CallbackStop
    CallbackAbort = CallbackAbort
    WasapiSettings = WasapiSettings

    def __init__(self) -> None:
        super().__init__("sounddevice")
        self.reset()

    def reset(self) -> None:
        def dev(name, hostapi, ins, outs, rate):
            return {
                "name": name,
                "hostapi": hostapi,
                "max_input_channels": ins,
                "max_output_channels": outs,
                "default_samplerate": float(rate),
            }

        self.devices = [
            dev("Microsoft Sound Mapper - Input", 0, 2, 0, 44100),
            dev(LAPTOP_MIC[:31], 0, 2, 0, 44100),  # MME truncates names to 31 characters
            dev(STUDIOMIX[:31], 0, 6, 0, 16000),
            dev("Microsoft Sound Mapper - Output", 0, 0, 2, 44100),
            dev("Speakers (Realtek(R) Audio)", 0, 0, 2, 44100),
            dev(LAPTOP_MIC, 1, 2, 0, 48000),
            dev(STUDIOMIX, 1, 6, 0, 16000),
            dev("Speakers (Realtek(R) Audio)", 1, 0, 2, 48000),
            dev("Headphones (USB Audio)", 1, 0, 2, 48000),
        ]
        for i, d in enumerate(self.devices):
            d["index"] = i
        self.hostapis = [
            {"name": "MME", "devices": [0, 1, 2, 3, 4], "default_input_device": 1,
             "default_output_device": 4},
            {"name": "Windows WASAPI", "devices": [5, 6, 7, 8], "default_input_device": 5,
             "default_output_device": 7},
        ]
        # PortAudio's defaults come from the default host API, which is MME on Windows.
        self.default = types.SimpleNamespace(device=[1, 4], samplerate=None, channels=None)
        self.signal: SignalFn = delayed_noise
        self.speed = 20.0  # stream runs this many times faster than real time
        self.stall_after_frames: int | None = None
        self.overflow_every = 0
        self.leading_zero_frames = 0  # digital silence at the start of every stream
        self.output_autorun = True  # False: output callbacks only via stream.pull()
        self.fail_input_opens = 0  # the next N InputStream(...) calls raise PortAudioError
        self.fail_output_opens = 0
        self.refreshes = 0  # how often PortAudio was re-initialised (_terminate + _initialize)
        self.loopback_delay_frames = 1234  # FakeDuplexStream: output -> input (step 08)
        self.loopback_gain = 0.5
        self.loopback_echo: tuple[int, float] | None = None
        self.loopback_growth_db_per_s = 0.0  # the noise growing (feedback; step 08 follow-up)
        self.streams: list[FakeInputStream | FakeOutputStream] = []

    SIGNALS: dict[str, SignalFn] = {
        "delayed_noise": delayed_noise,
        "channel_constant": channel_constant,
        "frame_ramp": frame_ramp,
    }

    def use_signal(self, name: str) -> None:
        """Select the test signal by name (tests cannot import conftest directly)."""
        self.signal = self.SIGNALS[name]

    def query_devices(self, device=None, kind=None):
        if device is not None:
            return dict(self.devices[device])
        if kind == "input":
            return dict(self.devices[self.default.device[0]])
        if kind == "output":
            return dict(self.devices[self.default.device[1]])
        return [dict(d) for d in self.devices]

    def query_hostapis(self, index=None):
        return [dict(h) for h in self.hostapis] if index is None else dict(self.hostapis[index])

    def _terminate(self) -> None:
        pass

    def _initialize(self) -> None:
        self.refreshes += 1

    def InputStream(self, **kwargs):  # noqa: N802 - mirrors the sounddevice class name
        return FakeInputStream(self, **kwargs)

    def OutputStream(self, **kwargs):  # noqa: N802
        return FakeOutputStream(self, **kwargs)

    def output_streams(self) -> list[FakeOutputStream]:
        return [s for s in self.streams if isinstance(s, FakeOutputStream)]

    def _no_hardware(self, *args, **kwargs):
        raise RuntimeError("fake sounddevice: blocking capture/playback is not available in tests")

    rec = playrec = play = wait = _no_hardware

    def Stream(self, **kwargs):  # noqa: N802 - full duplex: the acoustic loopback (step 08)
        return FakeDuplexStream(self, **kwargs)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-gpu", action="store_true", help="run tests marked 'gpu'")
    parser.addoption("--run-data", action="store_true", help="run tests marked 'data'")


def pytest_configure(config: pytest.Config) -> None:
    sys.modules["sounddevice"] = FakeSoundDevice()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for marker, option in (("gpu", "--run-gpu"), ("data", "--run-data")):
        if config.getoption(option):
            continue
        skip = pytest.mark.skip(reason=f"needs {option}")
        for item in items:
            # Real markers only: ``item.keywords`` also contains folder names (tests/data).
            if item.get_closest_marker(marker) is not None:
                item.add_marker(skip)


@pytest.fixture(autouse=True)
def _reset_fake_sounddevice():
    """Each test starts with the default fake devices and no running streams."""
    fake = sys.modules["sounddevice"]
    fake.reset()
    yield
    for stream in fake.streams:
        stream.close()


@pytest.fixture
def fake_sounddevice() -> FakeSoundDevice:
    """The fake ``sounddevice`` module installed for the test session."""
    return sys.modules["sounddevice"]


@pytest.fixture
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture
def configs_dir() -> Path:
    return BACKEND_DIR / "configs"


@pytest.fixture
def config():
    """The real project configuration (laptop profile), without the trained models.

    ``detection.checkpoint = None`` and ``extraction.neural_tse.checkpoint = None`` with the
    baseline as the method (and no ``evaluation.compare_checkpoint``, no benchmark sets): once
    the trained files exist, chains built from the real config would otherwise load them (on
    the GPU if there is one, against rule 11). Tests that need a model use ``stub_experiment``
    (detection) or ``tiny_neural`` (extraction).
    """
    from soundspy.config import load_config

    config = load_config()
    evaluation = dataclasses.replace(  # no earlier model, no benchmark sets (step 07b)
        config.extraction.evaluation, compare_checkpoint=None, bench_absent=0, bench_pair_n=0,
        bench_librispeech=0)
    hybrid = config.extraction.hybrid  # no speech enhancer either (step 07c): see tiny_speech
    hybrid = dataclasses.replace(hybrid, speech=dataclasses.replace(
        hybrid.speech, model_dir=PROJECT_ROOT / "no-speech-model-in-tests"))
    extraction = dataclasses.replace(
        config.extraction, method="mask_baseline", evaluation=evaluation,
        neural_tse=dataclasses.replace(config.extraction.neural_tse, checkpoint=None),
        hybrid=hybrid)
    asr = dataclasses.replace(config.asr, model_dir=PROJECT_ROOT / "no-asr-model-in-tests")
    return dataclasses.replace(
        config, extraction=extraction, asr=asr,  # step 09: see stub_asr
        llm=None,  # step 10: never the Ollama of this computer, see fake_ollama
        tools=None,  # step 11: never the internet, see the tests in assistant/
        tts=None,  # step 12: no voice, see stub_voice
        detection=dataclasses.replace(config.detection, checkpoint=None))


def _load_fake_ollama():
    """``tests`` is not an importable folder (importlib mode, see pyproject.toml)."""
    name = "fake_ollama"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, BACKEND_DIR / "tests" / "fake_ollama.py")
        sys.modules[name] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sys.modules[name]


@pytest.fixture
def fake_ollama(monkeypatch):
    """Step 10: an Ollama server without models (``tests/fake_ollama.py``). ``server.use(config)``
    returns the configuration with the real ``llm`` settings, the fake's address and short
    timeouts; its configured model is installed."""
    from soundspy.config import load_config
    from soundspy.llm import models

    monkeypatch.setattr(models, "ollama_memory_mb", lambda: 0.0)  # not this computer's Ollama
    server = _load_fake_ollama().FakeOllama().start()
    real = load_config().llm

    def use(config, **changes):
        llm = dataclasses.replace(real, host=server.url, load_timeout_s=5.0,
                                  request_timeout_s=5.0, **changes)
        server.install(llm.models[llm.model].name, llm.models[llm.model].weights)
        return dataclasses.replace(config, llm=llm)

    server.use = use
    yield server
    server.stop()


TINY_WAVEFORMER = dict(sample_rate=16_000, L=4, enc_dim=16, num_enc_layers=3, dec_dim=8,
                       num_dec_layers=1, dec_buf_len=3, dec_chunk_size=3, out_buf_len=2,
                       use_pos_enc=True)


def make_tiny_neural(config, folder: Path, *, seed: int = 0, method: str = "neural_tse"):
    """``config`` with a tiny random Waveformer (CPU, 16 kHz, 12-sample steps) as the neural
    extractor: its checkpoint is written under ``folder`` and selected as the method."""
    import torch

    from soundspy.config import WaveformerConfig
    from soundspy.extraction.neural_model import build_net, save_checkpoint

    model = WaveformerConfig(**TINY_WAVEFORMER)
    labels = list(config.labels)
    torch.manual_seed(seed)
    net = build_net(model, len(labels)).eval()
    checkpoint = folder / "experiments" / "tse_tiny" / "checkpoints" / "best.pt"
    save_checkpoint(checkpoint, net, model, labels, {"epoch": 1})
    neural = config.extraction.neural_tse
    neural = dataclasses.replace(
        neural, model=model, checkpoint=checkpoint,
        live=dataclasses.replace(neural.live, device="cpu", cpu_threads=1, compile=False),
        gate=dataclasses.replace(neural.gate, enabled=False))  # tests that need it switch it on
    extraction = dataclasses.replace(config.extraction, method=method, neural_tse=neural)
    return dataclasses.replace(config, extraction=extraction)


@pytest.fixture
def tiny_neural(config, tmp_path: Path):
    """The project configuration with a tiny random neural extractor (see ``make_tiny_neural``)."""
    return make_tiny_neural(config, tmp_path)


@pytest.fixture
def neural_kit():
    """Helpers for tests that need a tiny neural extractor on another config."""
    return types.SimpleNamespace(make=make_tiny_neural, model=dict(TINY_WAVEFORMER))


# step 07c: a tiny network with DeepFilterNet3's layout (48 kHz, the real DSP: 960 / 480)
TINY_DFN = dict(conv_ch=8, emb_hidden_dim=16, df_hidden_dim=16, enc_linear_groups=8,
                linear_groups=4)


def write_tiny_speech_model(folder: Path, *, seed: int = 0) -> Path:
    """A model folder like the published one (``config.ini`` + ``checkpoints/``) holding a
    tiny random DeepFilterNet3-shaped network. Returns the folder."""
    import configparser

    import torch

    from soundspy.extraction.models.deepfilternet import DfParams
    from soundspy.extraction.speech_model import build_model

    p = DfParams(**TINY_DFN)
    torch.manual_seed(seed)
    net = build_model(p).eval()
    with torch.no_grad():  # non-trivial normalisation statistics
        for module in net.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.uniform_(-0.1, 0.1)
                module.running_var.uniform_(0.5, 1.5)
    model_dir = folder / "DeepFilterNet3"
    (model_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), model_dir / "checkpoints" / "model_1.ckpt.best")
    ini = configparser.ConfigParser()
    text = lambda v: ",".join(map(str, v)) if isinstance(v, tuple) else str(v)  # noqa: E731
    ini["df"] = {k: text(getattr(p, k)) for k in (
        "sr", "fft_size", "hop_size", "nb_erb", "nb_df", "norm_tau", "lsnr_max", "lsnr_min",
        "min_nb_erb_freqs", "df_order", "df_lookahead")}
    ini["deepfilternet"] = {k: text(getattr(p, k)) for k in (
        "conv_lookahead", "conv_ch", "conv_kernel", "convt_kernel", "conv_kernel_inp",
        "emb_hidden_dim", "emb_num_layers", "enc_linear_groups", "linear_groups",
        "df_hidden_dim", "df_num_layers", "df_pathway_kernel_size_t", "df_gru_skip",
        "emb_gru_skip", "enc_concat")}
    with (model_dir / "config.ini").open("w", encoding="utf-8") as fh:
        ini.write(fh)
    return model_dir


def make_tiny_speech(config, folder: Path, *, backend: str = "torch", seed: int = 0):
    """``config`` with the tiny speech enhancer (``write_tiny_speech_model``) as the hybrid's
    speech route (CPU)."""
    model_dir = write_tiny_speech_model(folder / "speech", seed=seed)
    hybrid = config.extraction.hybrid
    hybrid = dataclasses.replace(hybrid, performance_cores=False, speech=dataclasses.replace(
        hybrid.speech, model_dir=model_dir, backend=backend, device="cpu"))
    return dataclasses.replace(config, extraction=dataclasses.replace(config.extraction,
                                                                      hybrid=hybrid))


@pytest.fixture
def speech_kit():
    """Helpers for tests that need the tiny speech enhancer."""
    return types.SimpleNamespace(make=make_tiny_speech, write=write_tiny_speech_model,
                                 params=dict(TINY_DFN))


AUDIO_THREAD_NAMES = ("soundspy-session", "fake-input-stream", "fake-output-stream",
                      "soundspy-detector", "soundspy-runs", "soundspy-asr", "soundspy-llm",
                      "soundspy-tts", "soundspy-tts-watch")


@pytest.fixture
def no_leaked_threads():
    """Fail a test that leaves a session worker or a (fake) audio stream thread running.

    Runs its check before the autouse fixture closes leftover fake streams, so the code under
    test must have stopped them itself.
    """
    before = {t.ident for t in threading.enumerate()}
    yield
    deadline = time.monotonic() + 3.0
    while True:
        leaked = [
            t.name
            for t in threading.enumerate()
            if t.ident not in before and t.is_alive() and t.name in AUDIO_THREAD_NAMES
        ]
        if not leaked or time.monotonic() > deadline:
            break
        time.sleep(0.02)
    assert not leaked, f"threads still running after the test: {leaked}"


@pytest.fixture
def app_config(config, tmp_path: Path):
    """Project configuration with the database, ``data/raw`` and ``outputs`` in a temporary
    folder (processing runs are written to ``outputs/processed``).

    No detection model (``detection.checkpoint = None``): sessions start without the detector
    and warn, so tests never load a real trained model (use ``stub_experiment`` for one).
    """
    db_url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    paths = {**config.paths, "raw": tmp_path / "raw", "outputs": tmp_path / "outputs",
             "assistant": tmp_path / "assistant"}
    detection = dataclasses.replace(config.detection, checkpoint=None)
    api = dataclasses.replace(config.api, preload_models=False)  # tests opt in (step 08)
    return dataclasses.replace(config, database_url=db_url, paths=paths, detection=detection,
                               api=api)


@pytest.fixture
def stub_asr(monkeypatch):
    """Step 09: a stand-in for Whisper. ``stub.text`` / ``stub.no_speech_prob`` /
    ``stub.delay_s`` decide what it answers and how long it takes; ``stub.heard`` collects the
    audio it was given. No model, no package and no graphics card are touched."""
    from soundspy.asr import whisper
    from soundspy.asr.base import Segment, Transcriber, Transcript

    class StubTranscriber(Transcriber):
        name, device = "stub", "cpu"

        def __init__(self) -> None:
            self.text, self.no_speech_prob, self.avg_logprob = "what time is it", 0.01, -0.2
            self.delay_s, self.error = 0.0, None
            self.heard: list = []
            self.loads = self.unloads = self.warmed = 0
            self.threads: set[str] = set()

        def start(self) -> None:
            self.warmed += 1

        def transcribe(self, audio):
            self.threads.add(threading.current_thread().name)
            time.sleep(self.delay_s)
            if self.error is not None:
                raise self.error
            self.heard.append(audio)
            seconds = audio.num_frames / audio.sample_rate
            return Transcript(self.text, (Segment(0.0, round(seconds, 2), self.text),),
                              self.avg_logprob, self.no_speech_prob, round(seconds, 3),
                              self.name, self.device, self.delay_s)

    stub = StubTranscriber()

    def load(config):
        stub.loads += 1
        return stub

    def unload():
        stub.unloads += 1
        return True

    monkeypatch.setattr(whisper, "load_transcriber", load)
    monkeypatch.setattr(whisper, "unload_transcriber", unload)
    monkeypatch.setattr(whisper, "asr_available", lambda config: None)
    return stub


@pytest.fixture
def stub_voice(monkeypatch):
    """Step 12: a voice without a model. ``stub.use(config)`` returns the configuration with the
    real ``tts`` settings. Every piece lasts ``seconds`` and is a constant 0.5, so the samples show
    what was played; ``said`` collects (text, voice, speed). With ``hold`` set, ``synthesize``
    computes until that is taken back or it is cancelled; ``error`` is raised by it, ``load_error``
    by loading."""
    from soundspy.api.services import session_manager
    from soundspy.config import load_config
    from soundspy.core.audio import AudioBuffer
    from soundspy.tts import kokoro
    from soundspy.tts.base import Cancelled, Synthesizer

    class StubVoice(Synthesizer):
        name, sample_rate = "stub", 24_000

        def __init__(self) -> None:
            self.said: list[tuple[str, str | None, float]] = []
            self.seconds, self.hold = 0.2, False
            self.error = self.load_error = None
            self.loads = self.cancelled = 0
            self.threads: set[str] = set()
            self._cancel = threading.Event()

        @property
        def texts(self) -> list[str]:
            return [text for text, _, _ in self.said]

        def cancel(self) -> None:
            self._cancel.set()

        def synthesize(self, text, *, voice=None, speed=1.0):
            self._cancel.clear()
            self.threads.add(threading.current_thread().name)
            self.said.append((text, voice, speed))
            while self.hold:
                if self._cancel.wait(0.002):
                    self.cancelled += 1
                    raise Cancelled
            if self.error is not None:
                raise self.error
            frames = round(self.seconds * self.sample_rate)
            return AudioBuffer(np.full((frames, 1), 0.5, np.float32), self.sample_rate)

    stub = StubVoice()

    def load(config):
        stub.loads += 1
        if stub.load_error is not None:
            raise stub.load_error
        return stub

    real = load_config().tts
    stub.use = lambda config, **changes: dataclasses.replace(
        config, tts=dataclasses.replace(real, **changes))
    monkeypatch.setattr(kokoro, "load_synthesizer", load)
    monkeypatch.setattr(session_manager, "voice_missing", lambda config: (
        "spoken answers are not set up" if config.tts is None else ""))
    return stub


@pytest.fixture
def start_running():
    """Step 08: ``POST /api/session/start`` answers while the session is still ``warming``;
    this starts one and waits until it runs, returning the running status."""

    def start(client, body, timeout: float = 15.0) -> dict:
        response = client.post("/api/session/start", json=body)
        assert response.status_code == 200, response.text
        status = response.json()
        assert status["state"] in ("warming", "running"), status
        deadline = time.monotonic() + timeout
        while status["state"] == "warming" and time.monotonic() < deadline:
            time.sleep(0.02)
            status = client.get("/api/session").json()
        assert status["state"] == "running", status
        return status

    return start


@pytest.fixture
def stub_experiment(config, tmp_path: Path):
    """A trained-looking detection experiment with the tiny ``stub`` backbone (CPU, no data).

    Returns ``(config, experiment_dir)``; ``config.detection.checkpoint`` points at its
    ``best.pt`` (16 kHz, 1 s window, 1 s context, threshold 0.5 for every class).
    """
    import json

    from soundspy.detection.model import AudioSetRows, DetectorNet, ModelSpec, save_checkpoint

    labels = list(config.labels)
    rows = AudioSetRows({lab: [i] for i, lab in enumerate(labels)},
                        {lab: [i, i + 10] for i, lab in enumerate(labels)})
    spec = ModelSpec("stub", labels, 16_000, 1.0, rows, {}, 1.0)
    model = DetectorNet(spec).eval()
    exp = tmp_path / "experiments" / "stub_v1"
    save_checkpoint(exp / "checkpoints" / "best.pt", model, {"epoch": 1})
    (exp / "thresholds.json").write_text(
        json.dumps({"thresholds": {lab: 0.5 for lab in labels}}), encoding="utf-8")
    detection = dataclasses.replace(config.detection, checkpoint=exp / "checkpoints" / "best.pt",
                                    live=dataclasses.replace(config.detection.live, device="cpu"))
    paths = {**config.paths, "experiments": tmp_path / "experiments"}
    return dataclasses.replace(config, detection=detection, paths=paths), exp
