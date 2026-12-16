"""Index of the assistant's sessions (step 09).

``sync_assistant`` makes the ``assistant_sessions`` table equal to the folders in
``data/assistant`` (the source of truth, ``assistant/store.py``): new ones are inserted, changed
turn counts updated, rows without a folder deleted.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from soundspy.api.db.models import AssistantSessionRow
from soundspy.api.services.recordings import INDEX_LOCK
from soundspy.assistant.store import iter_sessions, read_turns


@dataclass(frozen=True)
class AssistantSyncResult:
    added: int
    removed: int


def _created(data: dict, folder: Path) -> datetime:
    try:
        when = datetime.fromisoformat(str(data["created"]))
    except (KeyError, ValueError):
        when = datetime.fromtimestamp(folder.stat().st_mtime, UTC)
    return when.astimezone(UTC).replace(tzinfo=None)


def sync_assistant(db: Session, root: Path) -> AssistantSyncResult:
    with INDEX_LOCK:
        db.expire_all()
        rows = {row.session_id: row for row in db.scalars(select(AssistantSessionRow))}
        seen: set[str] = set()
        added = removed = 0
        for folder, data in iter_sessions(root):
            session_id, turns = str(data["id"]), len(read_turns(folder))
            seen.add(session_id)
            row = rows.get(session_id)
            if row is None:
                db.add(AssistantSessionRow(session_id=session_id, turns=turns,
                                           created_at=_created(data, folder)))
                added += 1
            elif row.turns != turns:
                row.turns = turns
        for session_id, row in rows.items():
            if session_id not in seen:
                db.delete(row)
                removed += 1
        db.commit()
    return AssistantSyncResult(added, removed)
