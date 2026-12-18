"""What both parts of ``soundspy report`` use: reading results, tables, the line under every table
that says where its figures come from, and the look of the figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# reference palette (light): categorical slots 1-5, ink, chrome
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
UNREPORTED = "#b9bec5"  # neutral grey: the remainder, not a series
SURFACE, INK, INK2, MUTED, GRID, AXIS = ("#fcfcfb", "#0b0b0b", "#52514e", "#898781",
                                         "#e1e0d9", "#c3c2b7")


def load(path: Path) -> Any | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def fmt(value, form: str = "{:+.2f}") -> str:
    if value is None:
        return "–"
    try:
        return form.format(value).replace("-", "−")
    except (TypeError, ValueError):
        return str(value)


def pct(value: float | None, digits: int = 0) -> str:
    return "–" if value is None else fmt(100 * value, f"{{:.{digits}f}} %")


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(r) + " |" for r in rows)]


def source(command: str | None, *, day: str | None = None, data: str = "",
           references: str = "") -> str:
    """The line under a table: when it was measured, on what, who checked what is right, and the
    command that makes it again."""
    parts = [f"*Measured:* {day}" if day else "", f"*data:* {data}" if data else "",
             f"*references:* {references}" if references else ""]
    made = f"*Reproduce:* `{command}`" if command else "*Reproduce:* by hand, as described"
    return " · ".join([*(p for p in parts if p), made])


class Dates:
    """The day a result file was written: ``experiments/dates.json``
    (``training/experiment.remember_date``)."""

    def __init__(self, experiments: Path) -> None:
        self.days: dict[str, str] = load(experiments / "dates.json") or {}

    def __call__(self, *files: str) -> str | None:
        days = sorted({self.days[f] for f in files if f in self.days})
        return None if not days else days[0] if len(days) == 1 else f"{days[0]} … {days[-1]}"


# --- figures ----------------------------------------------------------------------------------


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
                         "text.color": INK, "axes.labelcolor": INK2})
    return plt


def style(ax, grid: str = "x") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def hbars(ax, labels, series: list[tuple[str, list[float | None], str]], form: str) -> None:
    """Grouped horizontal bars with a value label on every bar (2 px-like gaps)."""
    import numpy as np

    n = len(series)
    y = np.arange(len(labels))
    height = 0.8 / n
    for k, (name, values, colour) in enumerate(series):
        vals = [np.nan if v is None else v for v in values]
        pos = y - 0.4 + height * (k + 0.5)
        ax.barh(pos, vals, height=height * 0.92, color=colour, label=name, edgecolor=SURFACE,
                linewidth=1.0)
        for p, v in zip(pos, vals, strict=True):
            if v == v:  # not NaN
                ax.annotate(form.format(v).replace("-", "−"), (v, p),
                            xytext=(3 if v >= 0 else -3, 0), textcoords="offset points",
                            ha="left" if v >= 0 else "right", va="center", fontsize=8,
                            color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.axvline(0, color=AXIS, linewidth=0.8)


def lines(ax, x, series: list[tuple[str, list[float | None], str]], form: str,
          above: tuple[bool, ...]) -> None:
    """Lines with a marker and a value at every point; ``above``: where each series' values
    stand, so that two lines close together keep theirs apart."""
    for (name, values, colour), up in zip(series, above, strict=True):
        shown = [(a, v) for a, v in zip(x, values, strict=True) if v is not None]
        ax.plot([a for a, _ in shown], [v for _, v in shown], color=colour, linewidth=2.0,
                marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                label=name, zorder=3)
        for a, v in shown:
            ax.annotate(form.format(v), (a, v), xytext=(0, 8 if up else -8),
                        textcoords="offset points", ha="center",
                        va="bottom" if up else "top", fontsize=8, color=INK2)


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
