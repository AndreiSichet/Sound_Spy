r"""The voice assistant's routes (steps 09-12).

| Method | Path | Result |
|---|---|---|
| GET  | /api/assistant/sessions | stored sessions, newest first |
| GET  | /api/assistant/sessions/{id} | one session with its turns; 404 unknown |
| DELETE | /api/assistant/sessions/{id}?confirm=true | 204; deletes its folder; 400, 404, 409 |
| GET  | /api/assistant/sessions/{id}/transcript.md, .../transcript.pdf | a download; 404 unknown |
| GET  | /api/assistant/turns/{id}/audio?kind=enhanced\|raw | the utterance's WAV; 404 not stored |
| POST | /api/assistant/ptt/start, /ptt/stop | status; 409 without a running assistant session |
| POST | /api/assistant/ask | status; ``{"text", "web"}``: a typed question; 409 |
| POST | /api/assistant/cancel | status; stops the answer being written; 409 |
| POST | /api/assistant/new-conversation | status with the new session's id; 409 |
| PUT  | /api/assistant/enhancement | status; ``{"enabled"}``: which version is recognised |
| GET, PUT | /api/assistant/speech | voices and choices; ``{"enabled", "voice", "speed"}``; 409 |
| POST | /api/assistant/speak, /speech/stop | status; ``{"turn_id"}``: say a stored answer; 409 |
| PUT  | /api/assistant/transcript | status; ``{"enabled", "include_earlier"}`` |

``web`` (``auto`` | ``on`` | ``off``, also in the optional body of the two ptt routes): whether the
question may, must or must not be answered with a web search (step 11).

A session is started with ``POST /api/session/start`` (``mode: "assistant"``). The page uses the
WebSocket for push-to-talk (lowest delay); the POST routes do the same for scripts and tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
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
    SpeakRequest,
    SpeechRequest,
    SpeechSettingsModel,
    TranscriptRequest,
)
from soundspy.api.services.assistant import sync_assistant
from soundspy.api.services.session_manager import ConflictError, SessionManager
from soundspy.assistant import transcript
from soundspy.assistant.store import (
    audio_path,
    delete_session,
    read_session,
    read_turns,
    session_folder,
)
from soundspy.config import AppConfig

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
    return [AssistantSessionModel(id=r.session_id, created=r.created_at, turns=r.turns,
                                  questions=r.questions, transcript=r.transcript) for r in rows]


def _folder(config: AppConfig, session_id: str) -> Path:
    folder = session_folder(config.paths["assistant"], session_id)
    if folder is None:
        raise HTTPException(status_code=404, detail=f"no assistant session {session_id!r}")
    return folder


@router.get("/sessions/{session_id}", response_model=AssistantSessionDetail, responses=NOT_FOUND)
def get_session(session_id: str, config: ConfigDep) -> AssistantSessionDetail:
    folder = _folder(config, session_id)
    data, turns = read_session(folder), read_turns(folder)
    info = {k: v for k, v in data.items() if k not in ("id", "created")}
    return AssistantSessionDetail(id=data["id"], created=data["created"], turns=len(turns),
                                  questions=sum(map(transcript.is_part, turns)),
                                  transcript=(folder / transcript.TRANSCRIPT_FILE).is_file(),
                                  info=info, items=turns)


@router.delete("/sessions/{session_id}", status_code=204, responses={
    **NOT_FOUND, 400: {"description": "Not confirmed"}, 409: {"description": "It is in use"}})
def remove_session(session_id: str, request: Request, config: ConfigDep, db: DbDep,
                   confirm: bool = False) -> Response:
    """Delete a stored conversation with its recordings and transcript, for good."""
    _folder(config, session_id)
    if not confirm:
        raise HTTPException(status_code=400, detail="deleting needs ?confirm=true")
    sessions = _sessions(request)
    if sessions.running and sessions.assistant is not None \
            and sessions.assistant.session_id == session_id:
        raise HTTPException(status_code=409, detail="this conversation is still open: start a new "
                                                    "one or stop the assistant first")
    try:
        delete_session(config.paths["assistant"], session_id)
    except OSError as exc:
        raise HTTPException(status_code=409, detail="a file of this conversation is in use; close "
                                                    f"it and try again ({exc.strerror})") from exc
    sync_assistant(db, config.paths["assistant"])
    return Response(status_code=204)


def _download(content: bytes, kind: str, session_id: str, ending: str) -> Response:
    name = f"sound-spy-conversation-{session_id[:15]}.{ending}"
    return Response(content, media_type=kind, headers={
        "Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})


@router.get("/sessions/{session_id}/transcript.md", response_class=Response, responses=NOT_FOUND)
def get_transcript(session_id: str, config: ConfigDep) -> Response:
    """The transcript; a conversation without transcript mode gets one made for the download."""
    text = transcript.load(_folder(config, session_id))
    return _download(text.encode("utf-8"), "text/markdown; charset=utf-8", session_id, "md")


@router.get("/sessions/{session_id}/transcript.pdf", response_class=Response, responses={
    **NOT_FOUND, 503: {"description": "The PDF packages are missing"}})
def get_transcript_pdf(session_id: str, config: ConfigDep) -> Response:
    from soundspy.assistant.pdf import PdfUnavailable, make_pdf

    try:
        content = make_pdf(transcript.load(_folder(config, session_id)))
    except PdfUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _download(content, "application/pdf", session_id, "pdf")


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


@router.get("/speech", response_model=SpeechSettingsModel)
def get_speech(request: Request) -> SpeechSettingsModel:
    return SpeechSettingsModel.model_validate(_sessions(request).speech_settings())


@router.put("/speech", response_model=SpeechSettingsModel, responses=CONFLICT)
def set_speech(body: SpeechRequest, request: Request) -> SpeechSettingsModel:
    _do(request, lambda s: s.set_speech(**body.model_dump()))
    return get_speech(request)


@router.post("/speak", response_model=EngineStatusModel, responses=CONFLICT)
def speak(body: SpeakRequest, request: Request) -> EngineStatusModel:
    return _do(request, lambda s: s.speak(body.turn_id))


@router.post("/speech/stop", response_model=EngineStatusModel, responses=CONFLICT)
def stop_speech(request: Request) -> EngineStatusModel:
    return _do(request, lambda s: s.stop_speech())


@router.put("/transcript", response_model=EngineStatusModel)
def set_transcript(body: TranscriptRequest, request: Request) -> EngineStatusModel:
    return _do(request, lambda s: s.set_transcript(body.enabled, body.include_earlier))
