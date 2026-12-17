"""An assistant session on disk (step 09): the source of truth, like recordings and runs.

::

    data/assistant/<session_id>/
        session.json                 id, start time, settings, app version
        turns.jsonl                  one line per turn
        turn_001_enhanced.wav        what was said (as recognised when enhancement is on)
        turn_001_raw.wav             the same samples without the enhancement
        transcript.md                with transcript mode: the conversation to read (step 12)

``turns.jsonl`` is only ever **appended** to: a crash can cut the last line but never damage
earlier ones. A later line with the same ``id`` replaces the earlier one when reading, which is
how a turn gets more fields later (step 10: the answer).

The folder is created with the first turn: a session in which nothing was said leaves nothing
behind. The app's database only indexes these files (rule 19).
"""

from __future__ import annotations

import json
import re
import secrets
import shutil
import threading
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import soundfile as sf

from soundspy import __version__
from soundspy.core.audio import AudioBuffer

SESSION_FILE, TURNS_FILE = "session.json", "turns.jsonl"
SESSION_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}")
TURN_ID = re.compile(r"(\d{8}-\d{6}-[0-9a-f]{4})-t(\d{3,})")
AUDIO_KINDS = ("enhanced", "raw")
DELETED = ".deleted"  # end of the name of a folder that is being deleted


def new_session_id(now: datetime | None = None) -> str:
    return f"{(now or datetime.now()).strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"


def turn_id(session_id: str, index: int) -> str:
    return f"{session_id}-t{index:03d}"


class SessionStore:
    """Writes one session. Thread-safe; nothing exists on disk before the first turn."""

    def __init__(self, root: Path, *, session_id: str | None = None,
                 info: dict[str, Any] | None = None) -> None:
        self.created = datetime.now().astimezone()
        self.session_id = session_id or new_session_id(self.created)
        self.folder = Path(root) / self.session_id
        self.info = dict(info or {})
        self.turns = 0
        self._lock = threading.Lock()

    def _ensure(self) -> None:
        if (self.folder / SESSION_FILE).is_file():
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        data = {"id": self.session_id, "created": self.created.isoformat(timespec="milliseconds"),
                **self.info, "app_version": __version__}
        # written under another name first: the page may ask for the session at this very moment
        # and must not find an empty file
        part = self.folder / f"{SESSION_FILE}.part"
        part.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        part.rename(self.folder / SESSION_FILE)

    def next_turn(self) -> tuple[str, int]:
        """The id and number of the next turn (numbers start at 1)."""
        with self._lock:
            self.turns += 1
            return turn_id(self.session_id, self.turns), self.turns

    def save_audio(self, index: int, kind: str, audio: AudioBuffer) -> str:
        """Write an utterance (32-bit float, as recorded); returns the file name."""
        if kind not in AUDIO_KINDS:
            raise ValueError(f"kind must be one of {AUDIO_KINDS}, got {kind!r}")
        name = f"turn_{index:03d}_{kind}.wav"
        with self._lock:
            self._ensure()
        with (self.folder / name).open("xb") as fh:  # never overwrites
            sf.write(fh, audio.samples, audio.sample_rate, format="WAV", subtype="FLOAT")
        return name

    def append(self, turn: dict[str, Any]) -> None:
        line = json.dumps(turn, ensure_ascii=False)
        with self._lock:
            self._ensure()
            with (self.folder / TURNS_FILE).open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(line + "\n")


def read_session(folder: Path) -> dict[str, Any]:
    data = json.loads((Path(folder) / SESSION_FILE).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "id" not in data:
        raise ValueError(f"{folder}: not an assistant session")
    return data


def read_turns(folder: Path) -> list[dict[str, Any]]:
    """The turns in order; the last line of each id counts; an unreadable line is skipped."""
    path = Path(folder) / TURNS_FILE
    if not path.is_file():
        return []
    turns: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            turn = json.loads(line)
        except json.JSONDecodeError:
            continue  # cut off by a crash
        if isinstance(turn, dict) and "id" in turn:
            turns[str(turn["id"])] = turn
    return sorted(turns.values(), key=lambda t: int(t.get("index", 0)))


def iter_sessions(root: Path) -> Iterator[tuple[Path, dict[str, Any]]]:
    root = Path(root)
    if not root.is_dir():
        return
    for folder in sorted(p for p in root.iterdir() if p.is_dir()
                         and not p.name.endswith(DELETED)):
        try:
            yield folder, read_session(folder)
        except (OSError, ValueError):
            continue


def session_folder(root: Path, session_id: str) -> Path | None:
    """The folder of a stored session (``None``: unknown). An id that comes from a URL must have
    the expected form, so it cannot point outside ``root``."""
    folder = Path(root) / session_id
    if SESSION_ID.fullmatch(session_id) is None or not (folder / SESSION_FILE).is_file():
        return None
    return folder


def delete_session(root: Path, session_id: str) -> bool:
    """Delete the folder of one session, nothing else; False: no such session. ``OSError``, with
    everything still in place, when one of its files is in use."""
    folder = session_folder(root, session_id)
    if folder is None or folder.is_symlink():
        return False
    rest = folder.with_name(folder.name + DELETED)
    folder.rename(rest)  # Windows refuses this while a file in it is open: all or nothing
    shutil.rmtree(rest)
    return True


def read_turn(root: Path, turn: str) -> dict[str, Any] | None:
    """One turn by its id, of any session (``None``: unknown)."""
    match = TURN_ID.fullmatch(turn)
    if match is None:
        return None
    turns = read_turns(Path(root) / match.group(1))
    return next((t for t in turns if t["id"] == turn), None)


def audio_path(root: Path, turn: str, kind: str) -> Path | None:
    """The WAV of a turn (``None``: unknown id or kind, or not stored). Only names of the
    expected form are looked up, so an id from a URL cannot point outside ``root``."""
    match = TURN_ID.fullmatch(turn)
    if match is None or kind not in AUDIO_KINDS:
        return None
    path = Path(root) / match.group(1) / f"turn_{int(match.group(2)):03d}_{kind}.wav"
    return path if path.is_file() else None
