"""The transcript as a PDF (step 12): Markdown -> HTML (markdown-it-py) -> PDF (fpdf2).

Both libraries are plain Python: nothing has to be installed on Windows, no browser and no GTK.

* Pages have numbers, links can be clicked, code keeps its spaces and its monospaced font.
* **Any language.** The fonts are embedded: DejaVu Sans and DejaVu Sans Mono (they come with
  matplotlib) or Windows' Segoe UI and Consolas; characters they lack are looked up in other fonts
  of the computer. An emoji, which none of them has, is left out.
* **Nothing is loaded from the internet.** An answer may contain anything a web page made the model
  write: HTML in it is printed as text, and pictures are not followed.
* If the layout fails on an unusual answer, its text is printed plainly instead: a transcript can
  always be downloaded.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import threading
import warnings
from pathlib import Path

log = logging.getLogger(__name__)

TEXT, MONO = "text", "mono"
KEEP_MM = 28  # who speaks and the first lines stay on one page
INK, SOFT, LINK = (28, 32, 38), (105, 112, 122), (20, 84, 180)
_LOCK = threading.Lock()  # fpdf2 and fontTools are not made for threads; one PDF at a time


class PdfUnavailable(RuntimeError):
    """The packages are missing. Message for the user."""


def _font_files() -> tuple[dict[str, Path], dict[str, Path]]:
    """Text and monospace fonts, as style ("", "B", "I", "BI") -> file."""
    styles = ("", "B", "I", "BI")
    spec = importlib.util.find_spec("matplotlib")
    folders = [Path(f) / "mpl-data/fonts/ttf" for f in (
        spec.submodule_search_locations if spec and spec.submodule_search_locations else ())]
    folders += [Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/dejavu")]
    for folder in folders:
        text, mono = ({s: folder / f"{name}{end}.ttf" for s, end in zip(
            styles, ("", "-Bold", "-Oblique", "-BoldOblique"), strict=True)}
            for name in ("DejaVuSans", "DejaVuSansMono"))
        if text[""].is_file() and mono[""].is_file():
            return _existing(text), _existing(mono)
    windows = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    text, mono = ({s: windows / f"{name}{end}.ttf" for s, end in zip(styles, ends, strict=True)}
                  for name, ends in (("segoeui", ("", "b", "i", "z")), ("consola", ("", "b", "i",
                                                                                    "z"))))
    if text[""].is_file() and mono[""].is_file():
        return _existing(text), _existing(mono)
    return {}, {}


def _existing(files: dict[str, Path]) -> dict[str, Path]:
    return {style: path if path.is_file() else files[""] for style, path in files.items()}


def _others() -> list[Path]:
    """Fonts with characters the main ones lack (Chinese, Arabic, symbols), if they are there."""
    windows = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    return [p for name in ("segoeui.ttf", "seguisym.ttf", "msyh.ttc", "malgun.ttf", "Nirmala.ttf")
            if (p := windows / name).is_file()]


def _has(files: list[Path], characters: set[str]) -> dict[Path, set[str]]:
    """Which of the characters each font has."""
    from fontTools.ttLib import TTFont

    out: dict[Path, set[str]] = {}
    for path in files:
        try:
            with TTFont(path, lazy=True, fontNumber=0) as font:
                known = font.getBestCmap() or {}
        except Exception:  # noqa: BLE001 - a font we cannot read is one we do not have
            continue
        out[path] = {c for c in characters if ord(c) in known and ord(c) < 0x10000}
    return out


def to_html(markdown: str) -> str:
    from markdown_it import MarkdownIt

    # "commonmark" without HTML: tags in an answer are shown as text. Pictures would be fetched.
    parser = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"]).disable(
        ["image", "html_block", "html_inline"])
    html = parser.render(markdown)
    return re.sub(r"<(p|ul|ol)>", r'<\1 line-height="1.25">', html)  # fpdf2: lines touch


def make_pdf(markdown: str, title: str = "Sound Spy conversation") -> bytes:
    try:
        from fpdf import FPDF, FontFace, TextStyle
    except ImportError as exc:
        raise PdfUnavailable('PDFs cannot be made (pip install -e ".[api]")') from exc

    logging.getLogger("fontTools").setLevel(logging.ERROR)
    text_font, mono_font = _font_files()

    class Document(FPDF):
        def footer(self) -> None:
            self.set_y(-14)
            self.set_font(TEXT if text_font else "helvetica", size=8)
            self.set_text_color(*SOFT)
            self.cell(0, 8, f"{title}, page {self.page_no()} of {{nb}}", align="C")

    def new_document(body: str) -> FPDF:
        pdf = Document(format="A4")
        pdf.set_title(title)
        pdf.set_creator("Sound Spy")
        pdf.set_margins(20, 18, 20)
        pdf.set_auto_page_break(True, margin=20)
        for family, files in ((TEXT, text_font), (MONO, mono_font)):
            for style, path in files.items():
                pdf.add_font(family, style, path)
        wanted = {c for c in body if ord(c) > 126 and not c.isspace()}
        missing = wanted - _has([text_font[""]], wanted).get(text_font[""], set()) \
            if text_font else set()
        fallback = []
        for i, (path, found) in enumerate(_has(_others(), missing).items() if missing else ()):
            if found & missing:
                pdf.add_font(f"other{i}", "", path)
                fallback.append(f"other{i}")
                missing -= found
        if fallback:
            pdf.set_fallback_fonts(fallback, exact_match=False)
        pdf.lacking = missing
        pdf.add_page()
        pdf.set_font(TEXT if text_font else "helvetica", size=10.5)
        pdf.set_text_color(*INK)
        return pdf

    family, code = (TEXT, MONO) if text_font else ("helvetica", "courier")

    def clean(body: str, lacking: set[str]) -> str:
        if not text_font:  # the PDF's built-in fonts: western characters only
            return body.encode("latin-1", "replace").decode("latin-1")
        return "".join(c for c in body if c not in lacking)

    heading = {f"h{n}": TextStyle(font_family=family, font_style="B", font_size_pt=size,
                                  color=INK, t_margin=top, b_margin=1.5)
               for n, size, top in ((1, 18, 0), (2, 14, 4), (3, 12, 3.5), (4, 11, 3), (5, 10.5, 3),
                                    (6, 10.5, 3))}
    styles = {**heading, "code": FontFace(family=code, color=INK),
              "pre": TextStyle(font_family=code, font_size_pt=9, color=INK, t_margin=2, b_margin=2),
              "a": FontFace(color=LINK, emphasis="UNDERLINE"),
              "blockquote": TextStyle(color=SOFT, t_margin=2, b_margin=2, l_margin=5),
              "li": TextStyle(l_margin=6, t_margin=1)}
    with _LOCK, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pdf = new_document(markdown)
        try:
            for i, part in enumerate(to_html(clean(markdown, pdf.lacking)).split("<hr />")):
                if i:  # fpdf2 draws its own rule through the line above
                    y = pdf.get_y() + 8
                    pdf.set_draw_color(205, 210, 216)
                    pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)
                    pdf.set_y(y + 1)
                for piece in re.split(r"(?=<p[^>]*><strong>Assistant</strong>)", part):
                    if pdf.get_y() > pdf.h - 20 - KEEP_MM:  # not the name alone at the bottom
                        pdf.add_page()
                    pdf.set_font(family, size=10.5)  # a part must not inherit the last one's
                    pdf.write_html(piece, font_family=family, tag_styles=styles,
                                   li_prefix_color=INK, table_line_separators=True)
            return bytes(pdf.output())
        except Exception:  # noqa: BLE001 - a layout fpdf2 cannot do: the text matters more
            log.exception("the transcript could not be laid out; printing its text")
        pdf = new_document(markdown)
        for line in clean(markdown, pdf.lacking).splitlines():
            pdf.multi_cell(0, 5.2, re.sub(r"\\(\W)", r"\1", line) or " ",
                           new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR" if len(
                               max(line.split(), key=len, default="")) > 80 else "WORD")
        return bytes(pdf.output())
