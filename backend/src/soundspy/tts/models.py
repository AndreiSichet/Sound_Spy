"""The files of the voice (step 12): pinned, checked, on D:.

They live in ``<paths.model_cache>/tts``. ``soundspy data download tts`` fetches the voice model and
the voices from Hugging Face, and two small helpers for the pronunciation out of published Python
packages, which are not installed: only the needed files are unpacked. Every download is checked
against its SHA-256; nothing is downloaded while the app runs.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path, PurePosixPath

from soundspy.config import AppConfig, TtsConfig
from soundspy.tts.base import TtsUnavailable
from soundspy.tts.phonemes import SPELLING, TAGGER

URL = "https://huggingface.co/{repo}/resolve/{revision}/{file}"


def tts_dir(config: AppConfig) -> Path:
    return Path(config.paths["model_cache"]) / "tts"


def _files(tts: TtsConfig) -> dict[str, str]:
    """Relative path -> SHA-256 of the files that are used as they are downloaded."""
    return {**tts.files, **{v.file: v.sha256 for v in tts.voices.values()}}


def missing_files(config: AppConfig) -> list[str]:
    if config.tts is None:
        return ["configs/tts/default.yaml"]
    folder = tts_dir(config)
    return [f for f in (*_files(config.tts), f"{TAGGER}/config.cfg", SPELLING)
            if not (folder / f).is_file()]


def model_folder(config: AppConfig) -> Path:
    """The folder; ``TtsUnavailable`` (with the command to run) when something is missing."""
    if missing := missing_files(config):
        raise TtsUnavailable(f"the voice is not installed (missing {missing[0]} in "
                             f"{tts_dir(config)}): run `soundspy data download tts`")
    return tts_dir(config)


def _unpack(package: Path, inside: str, target: Path) -> None:
    """Copy a file, or everything below a folder ("name/"), out of a package (a zip file)."""
    part = target.with_name(target.name + ".part")
    if part.is_dir():
        shutil.rmtree(part)
    with zipfile.ZipFile(package) as archive:
        for entry in archive.infolist():
            if entry.is_dir() or not (entry.filename == inside or (
                    inside.endswith("/") and entry.filename.startswith(inside))):
                continue
            relative = PurePosixPath(entry.filename[len(inside):]) if inside.endswith("/") else None
            if relative is not None and (relative.is_absolute() or ".." in relative.parts):
                raise TtsUnavailable(f"{package.name}: unexpected file name {entry.filename!r}")
            to = part if relative is None else part / relative
            to.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, to.open("wb") as out:
                shutil.copyfileobj(source, out)
    if not part.exists():
        raise TtsUnavailable(f"{package.name} does not contain {inside}")
    if target.is_dir():
        shutil.rmtree(target)
    part.replace(target)


def ensure_voice(config: AppConfig, *, progress: bool = True) -> Path:
    """Download what is missing (about 350 MB)."""
    from soundspy.data.download import RemoteFile, download_file, make_session

    tts, folder = config.tts, tts_dir(config)
    if tts is None:
        raise TtsUnavailable("configs/tts/default.yaml is missing")
    session = make_session()
    for file, sha in _files(tts).items():
        url = URL.format(repo=tts.repo, revision=tts.revision, file=file)
        target = folder / file
        target.parent.mkdir(parents=True, exist_ok=True)
        download_file(session, RemoteFile(target.name, url, sha256=sha), target.parent,
                      progress=progress)
    version = tts.tagger_url.rsplit("/", 1)[-1].split("-")[1]  # en_core_web_sm-3.8.0-py3-...
    for url, sha, inside, target in (
            (tts.tagger_url, tts.tagger_sha256, f"{TAGGER}/{TAGGER}-{version}/", folder / TAGGER),
            (tts.spelling_url, tts.spelling_sha256, f"g2p_en/{SPELLING}", folder / SPELLING)):
        if (target / "config.cfg" if target.name == TAGGER else target).is_file():
            continue
        name = url.rsplit("/", 1)[-1]
        download_file(session, RemoteFile(name, url, sha256=sha), folder, progress=progress)
        _unpack(folder / name, inside, target)
        (folder / name).unlink()
    return folder
