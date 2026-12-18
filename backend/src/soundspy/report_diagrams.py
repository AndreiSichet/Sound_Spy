"""The three block diagrams of ``docs/report_material.md``, drawn by ``soundspy report`` (step 13):
the whole system, the chain of Sound Focus, the pipeline of the assistant.

Colours: blue = sound, green = a neural network, yellow = a decision or a check, grey = the rest.
Every box also says in words what it is."""

from __future__ import annotations

from pathlib import Path

from soundspy.report_common import AXIS, INK, INK2, MUTED, SURFACE, pyplot

KINDS = {"sound": ("#e3eefa", "#2a78d6"), "net": ("#ddf3e9", "#14895f"),
         "check": ("#fdf2d3", "#b87d00"), "other": ("#f1f0ec", "#8f8d86")}
LEGEND = (("sound", "sound in and out, signal processing"), ("net", "neural network"),
          ("check", "decision or check by the program"), ("other", "interface, storage, other"))


class Canvas:
    """Boxes and arrows on a grid in which one unit is one tenth of an inch."""

    def __init__(self, width: float, height: float) -> None:
        self.plt = pyplot()
        self.fig, self.ax = self.plt.subplots(figsize=(width / 10, height / 10))
        self.fig.patch.set_facecolor(SURFACE)
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(0, height)
        self.ax.axis("off")
        self.fig.subplots_adjust(0, 0, 1, 1)

    def frame(self, x: float, y: float, w: float, h: float, title: str) -> None:
        from matplotlib.patches import FancyBboxPatch

        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                         fill=False, edgecolor=AXIS, linewidth=1.2,
                                         linestyle=(0, (4, 3)), zorder=0))
        self.ax.text(x + 1.4, y + h - 1.4, title, fontsize=9, color=MUTED, va="top",
                     fontweight="bold")

    def box(self, x: float, y: float, w: float, h: float, title: str, text: str = "",
            kind: str = "other") -> None:
        from matplotlib.patches import FancyBboxPatch

        fill, edge = KINDS[kind]
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                         facecolor=fill, edgecolor=edge, linewidth=1.3, zorder=2))
        # the title and the text as one block, centred: their heights in grid units
        title_h = 1.65 * (title.count("\n") + 1)
        text_h = 0.4 + 1.45 * (text.count("\n") + 1) if text else 0.0
        top = y + h / 2 + (title_h + text_h) / 2
        self.ax.text(x + w / 2, top, title, fontsize=9.5, color=INK, ha="center", va="top",
                     fontweight="bold", linespacing=1.1, zorder=3)
        if text:
            self.ax.text(x + w / 2, top - title_h - 0.4, text, fontsize=8.2, color=INK2,
                         ha="center", va="top", linespacing=1.25, zorder=3)

    def arrow(self, *points: tuple[float, float], label: str = "", at: tuple[float, float] | None
              = None, dashed: bool = False, both: bool = False) -> None:
        """A line through ``points`` with a head at the end; ``at``: where the label stands."""
        line = (0, (3, 2)) if dashed else "solid"
        for a, b in zip(points[:-2], points[1:-1], strict=True):
            self.ax.plot([a[0], b[0]], [a[1], b[1]], color=INK2, linewidth=1.3, linestyle=line,
                         zorder=1, solid_capstyle="round")
        self.ax.annotate("", xy=points[-1], xytext=points[-2], zorder=1, arrowprops={
            "arrowstyle": "<|-|>" if both else "-|>", "color": INK2, "linewidth": 1.3,
            "linestyle": line, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 11})
        if label:
            x, y = at or ((points[0][0] + points[-1][0]) / 2, points[0][1] + 0.5)
            self.ax.text(x, y, label, fontsize=8, color=INK2, ha="center", va="bottom", zorder=4,
                         bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.8})

    def legend(self, x: float, y: float, step: float = 26.0) -> None:
        from matplotlib.patches import Rectangle

        for i, (kind, name) in enumerate(LEGEND):
            fill, edge = KINDS[kind]
            left = x + i * step
            self.ax.add_patch(Rectangle((left, y), 1.6, 1.2, facecolor=fill, edgecolor=edge,
                                        linewidth=1.0))
            self.ax.text(left + 2.3, y + 0.6, name, fontsize=8, color=INK2, va="center")

    def save(self, path: Path) -> Path:
        self.fig.savefig(path, dpi=160, facecolor=SURFACE)
        self.plt.close(self.fig)
        return path


def architecture(folder: Path) -> Path:
    c = Canvas(108, 60)
    c.frame(1, 5, 84, 54, "The laptop")
    c.frame(22, 8, 38, 47, "Backend (Python, FastAPI)")
    c.box(4, 41, 13, 7, "Microphone", "built in, 48 kHz", "sound")
    c.box(4, 27, 13, 7, "Headphones,\nloudspeakers", kind="sound")
    c.box(25, 40, 14, 9, "Signal chain", "chunks of 20 ms,\nown thread", "sound")
    c.box(43, 40, 14, 9, "Detection", "EfficientAT,\n4 times a second", "net")
    c.box(25, 26, 14, 9, "Extraction", "DeepFilterNet3,\nWaveformer", "net")
    c.box(43, 26, 14, 9, "Assistant", "Whisper, router,\ntools, Kokoro", "net")
    c.box(25, 12, 32, 8, "Files", "recordings, conversations, results;\n"
          "the database is only an index of them")
    c.box(66, 39, 16, 11, "Page in the browser", "React: controls, levels,\nspectrogram, answers")
    c.box(66, 25, 16, 11, "Ollama", "own program:\nlanguage model\nQwen3.5 4B", "net")
    c.box(90, 25, 16, 11, "Internet", "search services,\npublic web pages")
    c.arrow((17, 44.5), (25, 44.5))
    c.arrow((25, 42), (20, 42), (20, 30.5), (17, 30.5))
    c.arrow((39, 44.5), (43, 44.5))
    c.arrow((32, 40), (32, 35), both=True)
    c.arrow((39, 41), (41, 41), (41, 32), (43, 32), label="question", at=(41, 36.8))
    c.arrow((57, 46.5), (66, 46.5), label="levels,\nsounds", at=(62.7, 47))
    c.arrow((57, 33.5), (62.7, 33.5), (62.7, 41.5), (66, 41.5), both=True, label="HTTP,\nWebSocket",
            at=(62.7, 36))
    c.arrow((57, 29), (66, 29), both=True, label="HTTP", at=(62.7, 29.4))
    c.arrow((50, 26), (50, 23), (98, 23), (98, 25), both=False,
            label="search words only,\nwithout personal data", at=(72.5, 18.6))
    c.arrow((32, 26), (32, 20))
    c.legend(3, 1.6)
    return c.save(folder / "architecture.png")


def sound_focus(folder: Path) -> Path:
    c = Canvas(112, 52)
    c.frame(17, 12, 76, 38, "The chain: every 20 ms")
    c.box(1, 29, 12, 8, "Microphone", "2 channels,\n48 kHz", "sound")
    c.box(20, 29, 11, 8, "One channel", "mean", "sound")
    c.box(35, 29, 11, 8, "Route", "by the\nselection", "check")
    c.box(51, 39, 17, 7, "DeepFilterNet3", "level +10 dB; 40 ms", "net")
    c.box(51, 29, 17, 7, "Waveformer", "44.1 kHz; 10.6 ms", "net")
    c.box(51, 19, 17, 7, "Unchanged", "only a delay", "sound")
    c.box(72, 39, 11, 7, "Speech gate", "in / out level", "check")
    c.box(72, 29, 11, 7, "Gate", "detector", "check")
    c.box(86, 28, 5.5, 9, "Mix", "rest at\n−x dB", "sound")
    c.box(96, 28, 14, 9, "Limiter,\nheadphones", "volume, mute", "sound")
    c.box(20, 2.5, 26, 7, "Detector (own thread)", "EfficientAT, 7 types, every 0.25 s", "net")
    c.box(72, 2.5, 21, 7, "Page", "levels, spectrogram, sounds")
    c.arrow((13, 33), (20, 33))
    c.arrow((31, 33), (35, 33))
    c.arrow((46, 35), (48, 35), (48, 42.5), (51, 42.5), label="only Speech", at=(44.8, 42.9))
    c.arrow((46, 33), (51, 33), label="other", at=(48.6, 33.2))
    c.arrow((46, 31), (48, 31), (48, 22.5), (51, 22.5), label="nothing", at=(45, 22.9))
    c.arrow((68, 42.5), (72, 42.5))
    c.arrow((68, 32.5), (72, 32.5))
    c.arrow((83, 42.5), (88.7, 42.5), (88.7, 37))
    c.arrow((83, 32.5), (86, 32.5))
    c.arrow((68, 22.5), (88.7, 22.5), (88.7, 28))
    c.arrow((91.5, 32.5), (96, 32.5))
    c.arrow((25.5, 29), (25.5, 9.5))
    c.arrow((40, 9.5), (40, 14.5), (77.5, 14.5), (77.5, 29), dashed=True,
            label="which sounds are present", at=(59, 14.9))
    c.arrow((46, 4.5), (72, 4.5))
    c.legend(2, 0.2, 27)
    return c.save(folder / "chain_sound_focus.png")


def assistant(folder: Path) -> Path:
    c = Canvas(112, 60)
    c.frame(1, 42, 110, 17, "Sound thread: while the button is held")
    c.frame(1, 5, 25, 35, "Recognition thread")
    c.frame(28, 5, 56, 35, "Language model thread")
    c.frame(86, 5, 25, 35, "Voice thread")
    c.box(4, 45, 15, 8, "Microphone", "", "sound")
    c.box(27, 45, 19, 8, "DeepFilterNet3", "at most 10 dB, no gate", "net")
    c.box(54, 45, 23, 8, "One question", "0.3 s before and after the press;\n"
          "deaf while the voice speaks", "sound")
    c.box(89, 45, 19, 8, "Loudspeakers", "silent when the button\nis pressed", "sound")
    c.box(4, 23, 19, 9, "Whisper small.en", "second look for names;\nnoise is rejected", "net")
    c.box(4, 8, 19, 8, "Question as text", "stored, shown")
    c.box(31, 23, 13, 9, "Router", "rules first,\nthen the model", "check")
    c.box(49, 30, 17, 6, "This computer", "read-only")
    c.box(49, 20.5, 17, 7.5, "Web search", "privacy filter,\n3 pages, passages", "check")
    c.box(70.5, 23, 12, 9, "Qwen3.5 4B", "in Ollama,\nword by word", "net")
    c.box(58, 8, 24.5, 8, "Checks", "figures on no page are replaced;\n"
          "sources are numbered", "check")
    c.box(31, 8, 21, 8, "Page, transcript", "text with sources;\nMarkdown, PDF")
    c.box(89, 8, 19, 8, "Sentences", "as they would be said", "other")
    c.box(89, 23, 19, 9, "Kokoro-82M", "on the processor", "net")
    c.arrow((19, 49), (27, 49))
    c.arrow((46, 49), (54, 49))
    c.arrow((65.5, 45), (65.5, 41), (19.5, 41), (19.5, 32))
    c.arrow((13.5, 23), (13.5, 16))
    c.arrow((23, 12), (27, 12), (27, 27.5), (31, 27.5))
    c.arrow((44, 29), (46.5, 29), (46.5, 33), (49, 33))
    c.arrow((44, 26), (46.5, 26), (46.5, 24.2), (49, 24.2))
    c.arrow((66, 33), (68.2, 33), (68.2, 29.5), (70.5, 29.5))
    c.arrow((66, 24.2), (68.2, 24.2), (68.2, 26), (70.5, 26))
    c.arrow((37.5, 23), (37.5, 18.6), (76.5, 18.6), (76.5, 23), label="neither", at=(44, 17.2))
    c.arrow((79.5, 23), (79.5, 16))
    c.arrow((58, 12), (52, 12))
    c.arrow((82.5, 12), (89, 12))
    c.arrow((98.5, 16), (98.5, 23))
    c.arrow((98.5, 32), (98.5, 45))
    c.legend(3, 1.6, 27)
    return c.save(folder / "pipeline_assistant.png")


def draw(folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    return [architecture(folder), sound_focus(folder), assistant(folder)]
