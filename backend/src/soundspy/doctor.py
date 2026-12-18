"""The health check (step 13): is everything there that Sound Spy needs, and if not, what exactly
to do. ``soundspy doctor``, ``start.ps1`` and the page's *System check* show the same list.

Every :class:`Check` is ``ok``, ``warning`` (Sound Spy works, something is missing or worse) or
``error`` (one of the two modes does not work), with the fix as commands or steps. Nothing is
changed, downloaded or started. A check that fails itself becomes a warning: the list is always
complete.

| id | looks at |
|---|---|
| microphone, output | what the device profile and the output setting resolve to |
| enhancements | Windows' own "audio enhancements" of that microphone (registry) |
| card | NVIDIA driver, memory of the card, how much of it other programs use |
| ollama, language_model | running? installed? in the folder the configuration names? |
| ollama_memory | does it keep old questions, up to 8 GB of the computer's memory? |
| detection, waveformer, deepfilternet, whisper, voice | the model files, with their SHA-256 |
| memory | free RAM |
| disks | free space where recordings and where models and caches go |
| internet, search | a request to Wikipedia and to the search service; the last known refusal |
| page | the built page (``frontend/dist``) |

``checksums=False`` leaves the SHA-256 out (about a gigabyte is read otherwise). ``network=False``
makes no request and only looks whether a network is connected; so do ``start.ps1`` and the check
the page makes by itself: nothing goes out that the user did not ask for. ``search=True`` makes one
real search, the only way to see whether the free searches of the day are used up.
"""

from __future__ import annotations

import hashlib
import logging
import sys
import threading
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from soundspy.config import AppConfig, ConfigError, load_yaml, speech_model_dir, whisper_model_dir
from soundspy.io import disk

log = logging.getLogger(__name__)

OK, WARNING, ERROR = "ok", "warning", "error"


@dataclass(frozen=True)
class Check:
    id: str
    title: str
    state: str  # ok | warning | error
    text: str  # what was found
    fix: tuple[str, ...] = ()  # what to do, one step or command per line

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "fix": list(self.fix)}


def load_settings(config: AppConfig) -> dict[str, Any]:
    data = load_yaml(Path(config.configs_dir) / "health.yaml")
    try:
        for section, keys in (("card", ("min_total_mb", "assistant_mb", "focus_mb")),
                              ("ram", ("free_gb",)), ("internet", ("timeout_s",))):
            for key in keys:
                if not float(data[section][key]) > 0:
                    raise ValueError(f"{section}.{key} must be above 0")
        for key in ("detection", "waveformer"):
            if len(str(data["own_models"][key])) != 64:
                raise ValueError(f"own_models.{key} must be a SHA-256")
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"health.yaml: {exc!r}") from exc
    return data


def command(arguments: str) -> str:
    """``soundspy <arguments>`` as it works in the user's PowerShell."""
    from soundspy.llm.models import command as full

    return full(arguments)


# --- sound ----------------------------------------------------------------------------------------


def microphone(config: AppConfig) -> Check:
    from soundspy.io.devices import DeviceResolutionError, resolve_input

    profile = config.device_profile
    try:
        found = resolve_input(profile)
    except DeviceResolutionError as exc:
        return Check("microphone", "Microphone", ERROR,
                     f"the microphone of the profile '{profile.name}' was not found ({exc})",
                     ("Plug it in or switch it on in Windows Settings > System > Sound > Input, "
                      "then press Rescan devices",
                      f"To use another microphone: {command('devices')} lists them; its name goes "
                      f"into backend\\configs\\devices\\{profile.name}.yaml (device)"))
    return Check("microphone", "Microphone", OK,
                 f"{found.device.name} ({found.device.hostapi}, {found.sample_rate / 1000:g} kHz)")


def output(config: AppConfig) -> Check:
    from soundspy.io.devices import DeviceResolutionError, resolve_output

    try:
        found = resolve_output(config.output.device)
    except DeviceResolutionError as exc:
        return Check("output", "Headphones or speakers", WARNING,
                     f"the output device was not found ({exc}); nothing can be heard",
                     ("Plug it in and press Rescan devices, or choose another output in Sound "
                      "Focus",))
    return Check("output", "Headphones or speakers", OK, f"{found.name} ({found.hostapi})")


CAPTURE = r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Capture"
CONNECTION = "{a45c254e-df1c-4efd-8020-67d146a850e0},2"  # "Microphone Array"
ADAPTER = "{b3f8fa53-0004-438e-9003-51a46e139bfc},6"  # "Realtek(R) Audio"
NO_EFFECTS = "{1da5d803-d492-4edd-8c23-e0c0ffee7f0e},5"  # 1 = enhancements off


def enhancements_off(name: str) -> bool | None:
    """Whether Windows' audio enhancements are switched off for a microphone; ``None``: Windows
    does not say. A name is "connection (adapter)"; unplugged devices (state not 1) are skipped."""
    if sys.platform != "win32":
        return None
    import winreg

    def values(path: str) -> dict[str, Any]:
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
                return {n: v for n, v, _ in (winreg.EnumValue(key, i) for i in
                                             range(winreg.QueryInfoKey(key)[1]))}
        except OSError:
            return {}

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, CAPTURE) as key:
            ids = [winreg.EnumKey(key, i) for i in range(winreg.QueryInfoKey(key)[0])]
    except OSError:
        return None
    for device in ids:
        if values(f"{CAPTURE}\\{device}").get("DeviceState") != 1:
            continue
        told = values(f"{CAPTURE}\\{device}\\Properties")
        if name == f"{told.get(CONNECTION)} ({told.get(ADAPTER)})":
            return values(f"{CAPTURE}\\{device}\\FxProperties").get(NO_EFFECTS) == 1
    return None


def enhancements(config: AppConfig) -> Check:
    from soundspy.io.devices import DeviceResolutionError, resolve_input

    title = "Windows audio enhancements"
    fix = ("Windows Settings > System > Sound > Input > your microphone > Audio enhancements: Off",
           f"Then try it: {command('check-mic')}")
    try:
        off = enhancements_off(resolve_input(config.device_profile).device.name)
    except DeviceResolutionError:
        off = None
    if off:
        return Check("enhancements", title, OK, "off for this microphone, as they should be")
    if off is None:
        return Check("enhancements", title, OK, "Windows does not say whether they are off; if "
                     "voices sound cut or thin, switch them off", fix)
    return Check("enhancements", title, WARNING, "on: Windows changes the sound (it suppresses "
                 "what it takes for noise) before Sound Spy gets it", fix)


# --- graphics card and language model -------------------------------------------------------------


def card(config: AppConfig, *, ours_mb: float = 0.0) -> Check:
    """``ours_mb``: what Sound Spy itself (with its language model) uses of the card now."""
    import pynvml

    title, limits = "Graphics card", load_settings(config)["card"]
    slow = "Sound Focus then runs on the processor; the Assistant is very slow without a card"
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return Check("card", title, WARNING, f"no NVIDIA card or driver was found. {slow}",
                     ("Install the driver: https://www.nvidia.com/drivers",))
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name, driver = pynvml.nvmlDeviceGetName(handle), pynvml.nvmlSystemGetDriverVersion()
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
    finally:
        pynvml.nvmlShutdown()
    total, used = memory.total / 2**20, memory.used / 2**20
    others = max(0.0, used - ours_mb)
    text = (f"{name}, driver {driver}, {total:,.0f} MB, {total - used:,.0f} MB free"
            + (f" ({ours_mb:,.0f} MB used by Sound Spy)" if ours_mb else ""))
    if total < limits["min_total_mb"]:
        return Check("card", title, WARNING, f"{text}. The Assistant was made for 4 GB: a part of "
                     "its language model will run on the processor (slow)")
    for need, mode in ((limits["focus_mb"], "Sound Focus"), (limits["assistant_mb"],
                                                             "the Assistant")):
        if total - others < need:
            return Check("card", title, WARNING, f"{text}. Other programs use {others:,.0f} MB; "
                         f"{mode} needs {need:,.0f} MB",
                         ("Close programs that use the graphics card (games, video editors, "
                          "browsers with video)", "Which ones: Task Manager > Details > GPU"))
    return Check("card", title, OK, text)


def language_model(config: AppConfig) -> Iterator[Check]:
    from soundspy.llm import models

    title, name = "Ollama", "Language model"
    found = models.status(config)
    if found.version is None:
        fix = tuple(line.strip() for line in models.advice(config, found))
        yield Check("ollama", title, ERROR, "not running: the Assistant writes questions down but "
                    "cannot answer them", fix)
        return
    yield Check("ollama", title, OK, f"version {found.version} is running ({config.llm.host})")
    spec = config.llm.models[config.llm.model]
    fix = tuple(line.strip() for line in models.advice(config, found))
    if found.state != "ready":
        yield Check("language_model", name, ERROR, f"{spec.title} is not installed", fix)
    elif fix:
        yield Check("language_model", name, WARNING, fix[0], fix[1:])
    else:
        yield Check("language_model", name, OK, f"{spec.title} is installed in "
                    f"{found.files[0].parent if found.files else 'Ollama'}"
                    + (", loaded" if found.loaded else ""))
    if models.keeps_old_questions():
        yield Check("ollama_memory", "Ollama's memory", WARNING, "it keeps old questions in the "
                    f"computer's memory, up to 8 GB; above {config.llm.max_ram_gb:g} GB the "
                    "Assistant loads the model again, which takes about 10 seconds",
                    tuple(line.strip() for line in models.cache_commands()))
    else:
        yield Check("ollama_memory", "Ollama's memory", OK, "old questions are not kept "
                    f"({models.CACHE_SETTING})")


# --- model files ----------------------------------------------------------------------------------

_HASHES: dict[tuple[str, int, int], str] = {}
_HASH_LOCK = threading.Lock()


def sha256(path: Path) -> str:
    """Of a file; remembered as long as it does not change."""
    state = path.stat()
    key = (str(path), state.st_size, state.st_mtime_ns)
    with _HASH_LOCK:
        if key not in _HASHES:
            with path.open("rb") as fh:
                _HASHES[key] = hashlib.file_digest(fh, "sha256").hexdigest()
        return _HASHES[key]


def _files(id: str, title: str, folder: Path, files: dict[str, str | None], found: str,
           fix: tuple[str, ...], *, checksums: bool, state: str = ERROR,
           without: str = "") -> Check:
    """One model: are its files there, and are they the right ones? ``files``: path below
    ``folder`` -> SHA-256 (``None``: only its presence counts)."""
    missing = [f for f in files if not (folder / f).is_file()]
    if missing:
        return Check(id, title, state, f"{missing[0]} is missing in {folder}"
                     + (f": {without}" if without else ""), fix)
    for file, wanted in files.items():
        if checksums and wanted and sha256(folder / file) != wanted:
            return Check(id, title, state, f"{folder / file} is damaged or another version",
                         (f"Delete the file {folder / file}", *fix))
    return Check(id, title, OK, f"{found}{', files checked' if checksums else ''}")


def own_model(config: AppConfig, id: str, title: str, file: Path | None, train: str, without: str,
              checksums: bool) -> Check:
    """One of the two models trained in this project."""
    if file is None:
        return Check(id, title, WARNING, f"none is configured: {without}")
    if not Path(file).is_file():
        return Check(id, title, ERROR, f"{file} is missing: {without}",
                     (f"Copy best.pt from the computer it was trained on to {file} (the "
                      "repository does not contain it)", f"Or train it: {command(train)}"))
    if checksums and sha256(Path(file)) != load_settings(config)["own_models"][id]:
        return Check(id, title, WARNING, f"{file} is not the file the results in "
                     "docs/evaluation.md were measured with",
                     ("If you trained a new model: put its SHA-256 into backend\\configs\\health."
                      "yaml (own_models)",))
    return Check(id, title, OK, f"{file}{', file checked' if checksums else ''}")


def model_files(config: AppConfig, checksums: bool) -> Iterator[Check]:
    from soundspy.tts import models as tts

    if config.detection is not None:
        yield own_model(config, "detection", "Sound detection model", config.detection.checkpoint,
                        "train detection", "no detected sounds and no automatic gates", checksums)
    if config.extraction is not None:
        neural, speech = config.extraction.neural_tse, config.extraction.hybrid.speech
        yield own_model(config, "waveformer", "Sound extraction model", neural.checkpoint,
                        "train extraction", "Sound Focus can only bring out speech", checksums)
        folder = speech_model_dir(config)
        yield _files("deepfilternet", "Speech enhancement model", folder.parent,
                     {f"{folder.name}/config.ini": None, speech.model_file: speech.model_sha256}
                     if (folder.parent / speech.model_file).is_file() or not folder.is_dir()
                     else {f"{folder.name}/config.ini": None},
                     f"DeepFilterNet3 in {folder}", (command("data download deepfilternet"),),
                     checksums=checksums, without="speech is neither enhanced in Sound Focus nor "
                                                  "for the Assistant")
    if config.asr is not None:
        yield _files("whisper", "Speech recognition model", whisper_model_dir(config),
                     dict(config.asr.models[config.asr.model].files),
                     f"Whisper {config.asr.model} in {whisper_model_dir(config)}",
                     (command("data download whisper"),), checksums=checksums,
                     without="the Assistant cannot start")
    if config.tts is not None:
        pinned = {**config.tts.files, **{v.file: v.sha256 for v in config.tts.voices.values()}}
        yield _files("voice", "Voice", tts.tts_dir(config),
                     {**dict.fromkeys(tts.missing_files(config)), **pinned},
                     f"Kokoro in {tts.tts_dir(config)}", (command("data download tts"),),
                     checksums=checksums, state=WARNING, without="answers are not spoken")


# --- memory, disks, internet, page ----------------------------------------------------------------


def memory(config: AppConfig, *, loaded: bool = False) -> Check:
    """Free RAM. ``loaded``: Sound Spy's models are in memory already."""
    import psutil

    title, need = "Memory (RAM)", load_settings(config)["ram"]["free_gb"]
    now = psutil.virtual_memory()
    text = f"{now.available / 2**30:.1f} GB of {now.total / 2**30:.0f} GB are free"
    if loaded or now.available / 2**30 >= need:
        return Check("memory", title, OK, text)
    return Check("memory", title, WARNING, f"{text}; the Assistant needs about {need:g} GB, "
                 "otherwise the sound can drop out or a model does not load",
                 ("Close other programs. Which ones are big: Task Manager > Details > Memory",
                  "Docker and WSL keep memory: quit Docker Desktop, then: wsl --shutdown"))


def disks(config: AppConfig) -> Iterator[Check]:
    places: dict[str, tuple[Path, list[str]]] = {}
    for key, what in (("raw", "recordings"), ("assistant", "conversations"),
                      ("model_cache", "models"), ("processed", "caches")):
        path = Path(config.paths[key])
        places.setdefault(disk.drive(path), (path, []))[1].append(what)
    for i, (drive, (path, what)) in enumerate(places.items()):
        id, title, used = f"disk_{i + 1}", f"Free space, {drive}", f"({', '.join(what)})"
        try:
            free = disk.free_bytes(path) / disk.GB
        except OSError:
            yield Check(id, title, ERROR, f"{drive} is not there ({path})",
                        ("Connect the drive, or change paths in backend\\configs\\default.yaml",))
            continue
        fix = ("Windows Settings > System > Storage: free some space",)
        if free < config.disk.min_free_gb:
            yield Check(id, title, ERROR, f"{free:.1f} GB {used}: nothing more is recorded "
                        f"below {config.disk.min_free_gb:g} GB", fix)
        elif free < config.disk.warn_free_gb:
            yield Check(id, title, WARNING, f"{free:.1f} GB {used}", fix)
        else:
            yield Check(id, title, OK, f"{free:.0f} GB {used}")


def internet(config: AppConfig, *, network: bool = True, search: bool = False
             ) -> Iterator[Check]:
    """Only web questions need it."""
    from soundspy.assistant.tools import system_info, web
    from soundspy.assistant.tools.fetch import OFFLINE, WebError

    if config.tools is None or not config.tools.web.providers:
        return
    offline = Check("internet", "Internet", WARNING, "not reachable: web questions cannot be "
                    "answered; everything else works",
                    ("Connect to a network; for a demonstration without one, ask the demo "
                     f"questions on the day before: {command('assistant warm-cache')}",))
    if not network:
        connected = "Connected to a network: yes" in system_info.network()[0]
        yield Check("internet", "Internet", OK, "a network is connected (no request was made)"
                    ) if connected else offline
        return
    timeout = float(load_settings(config)["internet"]["timeout_s"])
    client = web.make_client(config.tools.web)
    titles = []
    for provider in web.make_providers(config.tools.web, client):
        try:
            provider.reachable(timeout)
            titles.append(provider.title)
        except WebError as exc:
            log.info("%s is not reachable: %s", provider.title, exc)
            if exc.code == OFFLINE:
                break
    if not titles:
        yield offline
        return
    yield Check("internet", "Internet", OK, "reachable")
    title, first = "Web search", config.tools.web.providers[0].capitalize()
    if search:
        try:
            web.WebSearch(config).try_service()
        except WebError as exc:
            log.info("the test search failed: %s", exc)
    known = web.WebSearch(config).last_known(first)
    later = ("Wikipedia is used instead (weak on prices, news and versions) until the service "
             "answers again; stored searches go on working",)
    if known is not None and known["state"] != OK:
        yield Check("search", title, WARNING, f"{first}: {known['text']}", later)
    elif first not in titles:
        yield Check("search", title, WARNING, f"{first} is not reachable", later)
    else:
        yield Check("search", title, OK, f"{first} is reachable" + (
            f", {known['text']}" if known else "; whether free searches are left for today only a "
            f"search shows: {command('doctor --search')}"))


def page(config: AppConfig) -> Check:
    built = Path(config.project_root) / "frontend" / "dist" / "index.html"
    if built.is_file():
        return Check("page", "The page", OK, "built")
    return Check("page", "The page", WARNING, "not built: .\\start.ps1 cannot show it",
                 ("In the project folder: cd frontend; npm install; npm run build",))


# --- all ------------------------------------------------------------------------------------------


def run_checks(config: AppConfig, *, checksums: bool = True, network: bool = True,
               search: bool = False, ours_mb: float | None = None) -> list[Check]:
    """``ours_mb``: the graphics memory Sound Spy uses now (default: its language model, if it is
    loaded)."""
    if ours_mb is None:
        ours_mb = _language_model_mb(config)
    parts: list[tuple[str, str, Callable[[], Check | Iterable[Check]]]] = [
        ("microphone", "Microphone", lambda: microphone(config)),
        ("enhancements", "Windows audio enhancements", lambda: enhancements(config)),
        ("output", "Headphones or speakers", lambda: output(config)),
        ("card", "Graphics card", lambda: card(config, ours_mb=ours_mb)),
        ("ollama", "Ollama", lambda: language_model(config) if config.llm else ()),
        ("models", "Model files", lambda: model_files(config, checksums)),
        ("memory", "Memory (RAM)", lambda: memory(config, loaded=ours_mb > 0)),
        ("disks", "Free space", lambda: disks(config)),
        ("internet", "Internet", lambda: internet(config, network=network, search=search)),
        ("page", "The page", lambda: page(config)),
    ]
    out: list[Check] = []
    for id, title, part in parts:
        try:
            found = part()
            out += [found] if isinstance(found, Check) else list(found)
        except Exception as exc:  # noqa: BLE001 - one broken check must not hide the others
            log.exception("the check %r failed", id)
            out.append(Check(id, title, WARNING, f"could not be checked ({exc})"))
    return out


def own_card_memory(config: AppConfig, mode: str | None, used_mb: float) -> float:
    """How much of the graphics memory in use is Sound Spy's own while it holds ``mode``'s models.
    Windows does not tell it per program, so it is at most what the mode is known to need."""
    if mode is None:
        return _language_model_mb(config)
    limits = load_settings(config)["card"]
    return min(used_mb, limits["assistant_mb" if mode == "assistant" else "focus_mb"])


def _language_model_mb(config: AppConfig) -> float:
    if config.llm is None:
        return 0.0
    from soundspy.llm import models

    loaded = models.status(config).loaded or {}
    return float(loaded.get("size_vram", 0)) / 2**20


def worst(checks: Iterable[Check]) -> str:
    states = {c.state for c in checks}
    return next((s for s in (ERROR, WARNING) if s in states), OK)
