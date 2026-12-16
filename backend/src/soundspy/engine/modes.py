"""App modes (one per UI tab) and the stage kinds each mode uses.

Only the mapping lives here; :func:`soundspy.engine.factory.build_chain` builds the chains.
"""

from __future__ import annotations

from enum import StrEnum


class Mode(StrEnum):
    SEMANTIC = "semantic"  # tab "Sound Focus": select sound types
    ASSISTANT = "assistant"  # tab "Assistant": push-to-talk questions (step 09)


class StageKind(StrEnum):
    # main path (Processor)
    EXTRACTOR = "extractor"
    # side branch (SideProcessor)
    DETECTOR = "detector"
    ANALYZER = "analyzer"
    UTTERANCES = "utterances"  # collects what is said while push-to-talk is held


MAIN_STAGES: tuple[StageKind, ...] = (StageKind.EXTRACTOR,)
SIDE_STAGES: tuple[StageKind, ...] = (
    StageKind.DETECTOR,
    StageKind.ANALYZER,
    StageKind.UTTERANCES,
)

MODE_STAGES: dict[Mode, frozenset[StageKind]] = {
    Mode.SEMANTIC: frozenset({StageKind.EXTRACTOR, StageKind.DETECTOR, StageKind.ANALYZER}),
    # the extractor is the hybrid method's speech route only; no detector, no Waveformer
    Mode.ASSISTANT: frozenset({StageKind.EXTRACTOR, StageKind.ANALYZER, StageKind.UTTERANCES}),
}


def stages_for(mode: Mode) -> frozenset[StageKind]:
    return MODE_STAGES[Mode(mode)]


def main_stages_for(mode: Mode) -> list[StageKind]:
    """Main-path stage kinds of ``mode`` in processing order."""
    stages = stages_for(mode)
    return [kind for kind in MAIN_STAGES if kind in stages]


def side_stages_for(mode: Mode) -> list[StageKind]:
    stages = stages_for(mode)
    return [kind for kind in SIDE_STAGES if kind in stages]
