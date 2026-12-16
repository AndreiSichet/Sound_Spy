"""What the user wants to hear: ``TargetSpec``.

``TargetSpec`` is the only way to tell processors what the user wants: the Sound Focus tab sets
``labels`` and the attenuation; an Assistant session keeps ``speech`` selected. Each processor
reads only the fields it needs.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from soundspy.core.labels import LabelSet


@dataclass(frozen=True)
class TargetSpec:
    """Target of the processing chain.

    ``labels`` empty means "pass everything". ``attenuation_db`` (>= 0) is how much
    non-target sound is suppressed.
    """

    labels: frozenset[str] = field(default_factory=frozenset)
    attenuation_db: float = 30.0

    def __post_init__(self) -> None:
        if isinstance(self.labels, str):
            raise TypeError("labels must be a collection of label names, not a single string")
        labels: Iterable[str] = self.labels
        object.__setattr__(self, "labels", frozenset(labels))
        if not (math.isfinite(self.attenuation_db) and self.attenuation_db >= 0.0):
            raise ValueError(f"attenuation_db must be >= 0, got {self.attenuation_db}")
        object.__setattr__(self, "attenuation_db", float(self.attenuation_db))

    @property
    def passes_everything(self) -> bool:
        return not self.labels

    def validate(self, label_set: LabelSet) -> None:
        """Raise ``ValueError`` if any label is not part of ``label_set``."""
        label_set.validate(self.labels)
