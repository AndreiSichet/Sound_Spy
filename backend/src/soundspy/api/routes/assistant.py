r"""The voice assistant's routes (steps 09-11).

| Method | Path | Result |
|---|---|---|
| GET  | /api/assistant/sessions | stored sessions, newest first |
| GET  | /api/assistant/sessions/{id} | one session with its turns; 404 unknown |
| GET  | /api/assistant/turns/{id}/audio?kind=enhanced\|raw | the utterance's WAV; 404 not stored |
| POST | /api/assistant/ptt/start, /ptt/stop | status; 409 without a running assistant session |
| POST | /api/assistant/ask | status; ``{"text", "web"}``: a typed question; 409 |
| POST | /api/assistant/cancel | status; stops the answer being written; 409 |
| POST | /api/assistant/new-conversation | status with the new session's id; 409 |
| PUT  | /api/assistant/enhancement | status; ``{"enabled"}``: which version is recognised |

``web`` (``auto`` | ``on`` | ``off``, also in the optional body of the two ptt routes): whether the
question may, must or must not be answered with a web search (step 11).

A session is started with ``POST /api/session/start`` (``mode: "assistant"``). The page uses the
WebSocket for push-to-talk (lowest delay); the POST routes do the same for scripts and tests.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from sqlalchemy import select

from soundspy.api.db.models import AssistantSessionRow
from soundspy.api.deps import ConfigDep, DbDep
from soundspy.api.schemas import (
    AskRequest,
    AssistantSessionDetail,
    AssistantSessionModel,
    EngineStatusModel,
    EnhancementRequest,
    PttStartRequest,
    PttStopRequest,
)
from soundspy.api.services.assistant import sync_assistant
from soundspy.api.services.session_manager import ConflictError, SessionManager
from soundspy.assistant.store import SESSION_ID, audio_path, read_session, read_turns

router = APIRouter(prefix="/api/assistant", tags=["assistant"])

NOT_FOUND = {404: {"description": "No such session or audio"}}
CONFLICT = {409: {"description": "No running assistant session, or it is not ready yet"}}


def _sessions(request: Request) -> SessionManager:
    return request.app.state.session_manager


def _do(request: Request, action) -> EngineStatusModel:
    sessions = _sessions(request)
    try:
        action(sessions)
    except ConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return EngineStatusModel.model_validate(sessions.status())


@router.get("/sessions", response_model=list[AssistantSessionModel])
def list_sessions(config: ConfigDep, db: DbDep) -> list[AssistantSessionModel]:
    sync_assistant(db, config.paths["assistant"])
    rows = db.scalars(select(AssistantSessionRow).order_by(
        AssistantSessionRow.created_at.desc(), AssistantSessionRow.session_id.desc()))
    return [AssistantSessionModel(id=r.session_id, created=r.created_at, turns=r.turns)
            for r in rows]


@router.get("/sessions/{session_id}", response_model=AssistantSessionDetail, responses=NOT_FOUND)
def get_session(session_id: str, config: ConfigDep) -> AssistantSessionDetail:
    folder = config.paths["assistant"] / session_id
    if SESSION_ID.fullmatch(session_id) is None or not folder.is_dir():
        raise HTTPException(status_code=404, detail=f"no assistant session {session_id!r}")
    data, turns = read_session(folder), read_turns(folder)
    info = {k: v for k, v in data.items() if k not in ("id", "created")}
    return AssistantSessionDetail(id=data["id"], created=data["created"], turns=len(turns),
                                  info=info, items=turns)


@router.get("/turns/{turn_id}/audio", response_class=FileResponse,
            responses={**NOT_FOUND, 200: {"content": {"audio/wav": {}}}})
def get_turn_audio(turn_id: str, config: ConfigDep,
                   kind: Literal["enhanced", "raw"] = "enhanced") -> FileResponse:
    path = audio_path(config.paths["assistant"], turn_id, kind)
    if path is None:
        raise HTTPException(status_code=404, detail=f"no {kind} audio for turn {turn_id!r}")
    return FileResponse(path, media_type="audio/wav", filename=path.name)


@router.post("/ptt/start", response_model=EngineStatusModel, responses=CONFLICT)
def ptt_start(request: Request, body: PttStartRequest | None = None) -> EngineStatusModel:
    return _do(request, lambda s: s.ptt_start((body or PttStartRequest()).web))


@router.post("/ptt/stop", response_model=EngineStatusModel, responses=CONFLICT)
def ptt_stop(request: Request, body: PttStopRequest | None = None) -> EngineStatusModel:
    return _do(request, lambda s: s.ptt_stop((body or PttStopRequest()).web))


@router.post("/ask", response_model=EngineStatusModel, responses=CONFLICT)
def ask(body: AskRequest, request: Request) -> EngineStatusModel:
    return _do(request, lambda s: s.ask(body.text, body.web))


@router.post("/cancel", response_model=EngineStatusModel, responses=CONFLICT)
def cancel(request: Request) -> EngineStatusModel:
    return _do(request, lambda s: s.cancel_answer())


@router.post("/new-conversation", response_model=EngineStatusModel, responses=CONFLICT)
def new_conversation(request: Request) -> EngineStatusModel:
    return _do(request, lambda s: s.new_conversation())


@router.put("/enhancement", response_model=EngineStatusModel)
def set_enhancement(body: EnhancementRequest, request: Request) -> EngineStatusModel:
    return _do(request, lambda s: s.set_enhancement(body.enabled))
