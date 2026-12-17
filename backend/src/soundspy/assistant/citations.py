"""The numbers of the sources in an answer: ``[1]``, ``[2]`` (step 11).

The model is asked to write the number of the source after every fact. Afterwards the program:

* brings variants into one form (``[1, 2]``, ``[source 1]``, ``【1】`` -> ``[1] [2]``) and removes
  numbers no source has;
* when the model forgot them, looks for the source itself: the one that contains the numbers and
  the important words of the answer. Only a clear match counts (``MIN_OVERLAP`` of the words and
  every number); otherwise the answer stays without a number, and the page says which pages were
  read. ``how`` tells whether the model or the program wrote them.

* lists the figures of the answer that stand in no source (``unfounded``): a version, price or year
  from the model's memory or from an earlier answer. The page shows them as a warning, and the
  source numbers of that sentence are removed: next to such a figure they would look like proof.

In later questions the numbers would point to sources that are no longer there, so the remembered
answer is stored without them (:func:`remembered`).
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass

from soundspy.assistant.tools.base import Source
from soundspy.assistant.tools.reading import terms

MARK = re.compile(r"\[(\d{1,2})\]")
_VARIANT = re.compile(r"[\[【(]\s*(?:sources?|src|ref)?\.?\s*(?:id\s*=\s*)?[\"'#]?"
                      r"(\d{1,2}(?:\s*(?:,|;|and|&)\s*(?:sources?\s*)?\d{1,2})*)[\"']?"
                      r"(?:†[^\]】]*)?\s*[\]】)]", re.IGNORECASE)
_CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`", re.DOTALL)
NOT_FOUND = re.compile(
    r"\b(could(n't| not)|can(not|'t)|did(n't| not)|was(n't| not) able to|unable to) find\b|"
    r"\b(sources?|pages?|results?|articles?)\b[^.]{0,40}"
    r"\b(do(es)?(n't| not)|did(n't| not)|none|no)\b"
    r"|\bnone of the (sources|pages|results)\b|\bno (information|mention)\b|\bnot (mentioned|"
    r"stated|specified|given|found|available) in\b", re.IGNORECASE)
MIN_OVERLAP = 0.6
# where a sentence ends; a source number after the full stop still belongs to it
_SENTENCES = re.compile(r"((?<=[.!?])\s+(?!\[)|(?<=[.!?] \[\d\])\s+|\n+)")


@dataclass(frozen=True)
class Cited:
    text: str
    numbers: tuple[int, ...]  # sources the answer names, in order of appearance
    how: str  # model | program | none
    unfounded: tuple[str, ...] = ()  # figures of the answer that no source contains


def _outside_code(text: str, change) -> str:
    out, at = [], 0
    for match in _CODE.finditer(text):
        out += [change(text[at:match.start()]), match.group(0)]
        at = match.end()
    return "".join([*out, change(text[at:])])


def says_not_found(text: str) -> bool:
    return NOT_FOUND.search(text.replace("’", "'")) is not None


def _figures(text: str) -> dict[str, str]:
    """Numbers, versions, dates: without thousands separators -> as written."""
    return {f.replace(",", "").removesuffix(".00"): f
            for f in re.findall(r"\d+(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)*", text)}


def unfounded(text: str, sources: Sequence[Source], question: str = "") -> tuple[str, ...]:
    """Figures from 10 on that are in no source, in their title or in the question. A shorter
    version ("3.15" of 3.15.3) and a rounded number are fine; so is the current year."""
    known = _figures(" ".join([question, str(time.localtime().tm_year),
                               *(f"{s.title} {s.text}" for s in sources)]))
    decimals = [float(k) for k in known if k.count(".") <= 1]

    def found(figure: str) -> bool:
        if figure in known or any(k.startswith(f"{figure}.") for k in known):
            return True
        digits = len(figure.partition(".")[2])
        return figure.count(".") <= 1 and any(
            abs(float(figure) - d) <= 0.5 * 10.0 ** -digits + 1e-9 for d in decimals)

    said = _figures(MARK.sub(" ", _CODE.sub(" ", text)))
    return tuple(shown for figure, shown in said.items()
                 if not re.fullmatch(r"\d", figure) and not found(figure))


def check(text: str, sources: Sequence[Source], question: str = "") -> Cited:
    """The answer with correct source numbers."""
    cited = _numbers(text, sources)
    figures = unfounded(cited.text, sources, question)
    if not figures:
        return cited
    text = _outside_code(cited.text, lambda part: "".join(
        without(s) if any(f in _figures(MARK.sub(" ", s)).values() for f in figures) else s
        for s in _SENTENCES.split(part)))
    left = tuple(dict.fromkeys(int(n) for n in MARK.findall(_CODE.sub(" ", text))))
    return Cited(text, left, cited.how if left else "none", figures)


def _numbers(text: str, sources: Sequence[Source]) -> Cited:
    valid = {s.number for s in sources}
    used: list[int] = []

    def rewrite(part: str) -> str:
        def mark(match: re.Match[str]) -> str:
            whole = match.group(0)
            numbers = [int(n) for n in re.findall(r"\d{1,2}", match.group(1))]
            bracket = whole[0] in "[【"
            if not bracket and "source" not in whole.lower():
                return whole  # "(12)" is part of the sentence
            kept = [n for n in numbers if n in valid]
            used.extend(kept)
            return " ".join(f"[{n}]" for n in dict.fromkeys(kept))

        part = _VARIANT.sub(mark, part)
        return re.sub(r"[ \t]+([.,;:!?])", r"\1", re.sub(r"[ \t]{2,}", " ", part))

    text = _outside_code(text, rewrite).strip()
    if used:
        return Cited(text, tuple(dict.fromkeys(used)), "model")
    if not sources or says_not_found(text):
        return Cited(text, (), "none")
    best = supporting(text, sources)
    if best is None:
        return Cited(text, (), "none")
    return Cited(f"{text} [{best}]", (best,), "program")


def supporting(text: str, sources: Sequence[Source]) -> int | None:
    """The source that clearly contains what the answer says."""
    words = set(terms(text))
    numbers = {w for w in words if any(c.isdigit() for c in w)}
    best, best_share = None, 0.0
    for source in sources:
        known = set(terms(f"{source.title} {source.text}"))
        share = len(words & known) / max(1, len(words))
        if numbers <= known and share > best_share:
            best, best_share = source.number, share
    return best if best_share >= MIN_OVERLAP else None


def remembered(cited: Cited) -> str:
    """The answer as the model sees it in later questions: without source numbers, and without
    letting a figure it made up become a fact."""
    text = without(cited.text)
    if cited.unfounded:
        text += f" (Not confirmed by any page: {', '.join(cited.unfounded)}.)"
    return text


def without(text: str) -> str:
    """Without source numbers."""
    return _outside_code(text, lambda part: re.sub(r"\s*\[\d{1,2}\](?=[\s.,;:!?)\[]|$)", "", part))
