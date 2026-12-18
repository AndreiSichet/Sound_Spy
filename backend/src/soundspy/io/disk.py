"""Free disk space: asked before something is written, not after it failed (step 13).

``disk.warn_free_gb`` and ``disk.min_free_gb`` (``configs/default.yaml``): below the first the user
is warned when a recording or an assistant session begins, below the second nothing is recorded.
Downloads and training caches know their own size and check it themselves (``data/``).
"""

from __future__ import annotations

import shutil
from pathlib import Path

from soundspy.config import DiskConfig

GB = 1e9  # as the checks in data/ count


def free_bytes(path: str | Path) -> int:
    """Free bytes on the drive of ``path``, which need not exist yet."""
    probe = Path(path).absolute()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def drive(path: str | Path) -> str:
    """What to call the place in a message: ``drive D:``, elsewhere the folder."""
    letter = Path(path).absolute().drive
    return f"drive {letter}" if letter else str(path)


def is_full(path: str | Path, limits: DiskConfig) -> str | None:
    """The message if nothing more should be written there; None = go on."""
    free = _free_gb(path)
    if free is None or free >= limits.min_free_gb:
        return None
    return f"only {free:.1f} GB are free on {drive(path)} ({limits.min_free_gb:g} GB are kept free)"


def is_low(path: str | Path, limits: DiskConfig) -> str | None:
    """The message if space is running out there; None = enough."""
    free = _free_gb(path)
    if free is None or free >= limits.warn_free_gb:
        return None
    return f"only {free:.1f} GB are free on {drive(path)}"


def _free_gb(path: str | Path) -> float | None:
    """None: the drive does not answer (then writing to it will say why)."""
    try:
        return free_bytes(path) / GB
    except OSError:
        return None
