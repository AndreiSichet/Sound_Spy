"""System routes: health, app configuration, preloaded models (step 08), the system check and what
Sound Spy is built on (step 13)."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Request

from soundspy import __version__, doctor
from soundspy.about import GROUPS, about
from soundspy.api.deps import ConfigDep
from soundspy.api.schemas import (
    AboutResponse,
    ClassInfo,
    ConfigResponse,
    HealthResponse,
    MeasuredLatencyResponse,
    MethodInfo,
    ModeInfo,
    ModelsResponse,
    SystemCheckResponse,
)
from soundspy.asr import whisper
from soundspy.engine import resources
from soundspy.engine.modes import Mode
from soundspy.extraction.offline import (
    default_gate,
    hybrid_available,
    neural_available,
    resolve_method,
)

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(version=__version__)


@router.get("/about", response_model=AboutResponse)
def about_soundspy(config: ConfigDep) -> AboutResponse:
    """Version, the models in use, packages and licences."""
    data = about(config)
    for group in GROUPS:
        data[group] = [{"purpose": c["for"], **c} for c in data[group]]
    return AboutResponse(**data)


@router.get("/system/check", response_model=SystemCheckResponse)
def system_check(request: Request, config: ConfigDep, verify: bool = False,
                 network: bool = False) -> SystemCheckResponse:
    """The same list as ``soundspy doctor``. ``verify``: also compare the model files with their
    SHA-256 (reads about a gigabyte; left out while a session runs, the sound goes first).
    ``network``: also ask the search services whether they are there."""
    sessions = request.app.state.session_manager
    verify = verify and not sessions.running
    card = resources.device_memory_mb()
    checks = doctor.run_checks(
        config, checksums=verify, network=network, ours_mb=doctor.own_card_memory(
            config, sessions.residency.mode, card["used"] if card else 0.0))
    return SystemCheckResponse(state=doctor.worst(checks), checks=[c.as_dict() for c in checks],
                               checked=datetime.now().astimezone().isoformat(timespec="seconds"),
                               files_verified=verify)


@router.get("/latency", response_model=MeasuredLatencyResponse)
def measured_latency(config: ConfigDep) -> MeasuredLatencyResponse:
    """The latest acoustic measurement (``experiments/realtime/latency_latest.json``), so the
    page can show a measured delay next to its own estimate."""
    import json
    from pathlib import Path

    path = Path(config.paths["experiments"]) / "realtime" / "latency_latest.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return MeasuredLatencyResponse()
    modes = {k: v for k, v in (data.get("modes") or {}).items() if isinstance(v, dict)}
    return MeasuredLatencyResponse(time=data.get("time"), input=data.get("input"),
                                   output=data.get("output"), modes=modes,
                                   settings=data.get("settings"))


@router.get("/models", response_model=ModelsResponse)
def models(request: Request) -> ModelsResponse:
    """Which mode's models are in memory or being loaded (``off``: none yet, e.g. with
    ``api.preload_models`` false), and the RAM / graphics-card memory now."""
    status = request.app.state.session_manager.residency.status()
    now = resources.snapshot()
    if status is None:
        return ModelsResponse(state="off", resources=now)
    return ModelsResponse(**status, resources=now)


@router.get("/config", response_model=ConfigResponse)
def app_config(config: ConfigDep) -> ConfigResponse:
    classes = [
        ClassInfo(name=c.name, display_name=c.display_name, description=c.description)
        for c in config.labels.classes
    ]
    profile = config.device_profile
    missing = {Mode.SEMANTIC: None, Mode.ASSISTANT: whisper.asr_available(config)}
    modes = [ModeInfo(mode=mode, available=missing[mode] is None, reason=missing[mode])
             for mode in Mode]
    reason = neural_available(config)
    hybrid_reason = hybrid_available(config)
    methods = [
        MethodInfo(name="hybrid", display_name="Hybrid", available=hybrid_reason is None,
                   reason=hybrid_reason),
        MethodInfo(name="neural_tse", display_name="Neural", available=reason is None,
                   reason=reason),
        MethodInfo(name="mask_baseline", display_name="Baseline", available=True),
    ]
    default = resolve_method(config)[0]
    return ConfigResponse(
        classes=classes, modes=modes, device_profile=profile.name,
        extraction_methods=methods, default_method=default,
        default_gate=default_gate(config, default),
        default_gates={m.name: default_gate(config, m.name) for m in methods},
        default_attenuation_db=config.extraction.default_attenuation_db,
        assistant_enhancement=config.assistant.enhancement,
        assistant_max_s=config.assistant.max_utterance_s)
