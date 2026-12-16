"""The speech recognition models' files (step 09): pinned, checked, on D:.

A model is a folder ``<paths.model_cache>/whisper/<name>/`` with the files listed in
``configs/asr/default.yaml`` (``models``), each pinned by its repository revision and SHA-256.
``soundspy data download whisper`` fetches it with the dataset downloader (resume, retries,
checksum); nothing is ever downloaded while the app runs.
"""

from __future__ import annotations

from pathlib import Path

from soundspy.asr.base import AsrUnavailable
from soundspy.config import AppConfig, whisper_model_dir

URL = "https://huggingface.co/{repo}/resolve/{revision}/{file}"


def missing_files(config: AppConfig, name: str | None = None) -> list[str]:
    name = name or config.asr.model
    folder = whisper_model_dir(config, name)
    return [f for f in config.asr.models[name].files if not (folder / f).is_file()]


def model_folder(config: AppConfig, name: str | None = None) -> Path:
    """The model's folder; ``AsrUnavailable`` (with the command to run) when incomplete."""
    name = name or config.asr.model
    missing = missing_files(config, name)
    if missing:
        raise AsrUnavailable(
            f"the speech recognition model '{name}' is not installed (missing {missing[0]} in "
            f"{whisper_model_dir(config, name)}): run `soundspy data download whisper`")
    return whisper_model_dir(config, name)


def ensure_model(config: AppConfig, name: str | None = None, *, progress: bool = True) -> Path:
    """Download what is missing; every file is checked against its pinned SHA-256."""
    from soundspy.data.download import RemoteFile, download_file, make_session

    name = name or config.asr.model
    if name not in config.asr.models:
        raise AsrUnavailable(f"unknown speech recognition model {name!r}; models: "
                             f"{sorted(config.asr.models)}")
    model = config.asr.models[name]
    folder = whisper_model_dir(config, name)
    session = make_session()
    for file, sha in model.files.items():
        url = URL.format(repo=model.repo, revision=model.revision, file=file)
        download_file(session, RemoteFile(file, url, sha256=sha), folder, progress=progress)
    return folder
