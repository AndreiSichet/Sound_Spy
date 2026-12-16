"""Core contracts shared by every layer: audio container, target spec, events, label set."""

from soundspy.core.audio import AudioBuffer
from soundspy.core.events import (
    Detection,
    DetectionFrame,
    EngineState,
    EngineStatus,
    Event,
    LevelFrame,
    SpectrogramFrame,
    WarningEvent,
    WaveformFrame,
)
from soundspy.core.labels import ClassDef, LabelSet
from soundspy.core.target import TargetSpec

__all__ = [
    "AudioBuffer",
    "ClassDef",
    "Detection",
    "DetectionFrame",
    "EngineState",
    "EngineStatus",
    "Event",
    "LabelSet",
    "LevelFrame",
    "SpectrogramFrame",
    "TargetSpec",
    "WarningEvent",
    "WaveformFrame",
]
