"""What the About panel shows (step 13): version, the models in use, what Sound Spy is built on and
its licences (``configs/third_party.yaml``; chapter 33 of ``project_insights.md`` says more)."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Any

from soundspy import __version__
from soundspy.config import AppConfig, load_yaml

DOCS = ("README.md", "project_insights.md", "docs/evaluation.md", "docs/demo.md",
        "docs/architecture.md", "docs/decisions.md")
GROUPS = ("models", "adapted", "programs", "python", "page")
REPOSITORY = "https://github.com/AndreiSichet/Sound_Spy"


def third_party(config: AppConfig) -> dict[str, list[dict[str, str]]]:
    return load_yaml(Path(config.configs_dir) / "third_party.yaml")


def version_of(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def about(config: AppConfig) -> dict[str, Any]:
    data = third_party(config)
    llm = config.llm.models[config.llm.model] if config.llm else None
    names = {"asr": config.asr.model if config.asr else "", "llm": llm.title if llm else "",
             "llm_license": llm.license if llm else ""}
    used = {"detection": config.detection, "extraction": config.extraction,
            "speech": config.extraction, "asr": config.asr, "llm": config.llm, "tts": config.tts}
    models = [{**m, "name": m["name"].format(**names), "license": m["license"].format(**names)}
              for m in data["models"] if used.get(m["key"]) is not None]
    return {"version": __version__, "repository": REPOSITORY,
            "docs": [d for d in DOCS if (Path(config.project_root) / d).is_file()],
            "models": models, "adapted": data["adapted"], "programs": data["programs"],
            "python": [{**p, "version": version_of(p["name"])} for p in data["python"]],
            "page": data["page"]}
