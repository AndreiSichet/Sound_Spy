"""What the program checks in an answer from web pages: figures and source numbers (steps 11, 12).

**Figures** (:class:`Checker`). A language model fills gaps from memory, and a wrong version or
price looks as convincing as a right one. Every number, version, date and price of the answer must
stand in one of the passages the model was given (or in the question). One that does not is replaced
by ``(the sources don't state this)``, together with its currency sign and unit, before it is shown,
spoken or stored; ``unfounded`` lists what was taken out. Allowed are a shorter version (3.15 for
3.15.3), a rounded number, the current year and today's date. Figures up to 9 are only checked with
a unit or a currency ("2 reasons" is the model's own counting).

Figures this computer reported for the same question ("is my driver the newest?") are allowed, but
the source numbers of a sentence that only has such figures are removed: no page says them.

**Source numbers** (``[1]``, ``[2]``). The model is asked to write the number of the source after
every fact. Afterwards the program

* brings variants into one form (``[1, 2]``, ``[source 1]``, ``【1】`` -> ``[1] [2]``) and removes
  numbers no source has;
* when the model forgot them, adds them (``citation_added``): behind the answer, if one source
  clearly contains its words and numbers (``MIN_OVERLAP``), otherwise as a last line ``Sources: [1],
  [3]`` with the pages that share most words with it. So every answer from the web names its pages.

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

NOT_STATED = "(the sources don't state this)"
MARK = re.compile(r"\[(\d{1,2})\]")
_VARIANT = re.compile(r"[\[【(]\s*(?:sources?|src|ref)?\.?\s*(?:id\s*=\s*)?[\"'#]?"
                      r"(\d{1,2}(?:\s*(?:,|;|and|&|-|–)\s*(?:sources?\s*)?\d{1,2})*)[\"']?"
                      r"(?:†[^\]】]*)?\s*[\]】)]", re.IGNORECASE)
_CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`", re.DOTALL)
NOT_FOUND = re.compile(
    r"\b(could(n't| not)|can(not|'t)|did(n't| not)|was(n't| not) able to|unable to) find\b|"
    r"\b(sources?|pages?|results?|articles?)\b[^.]{0,40}"
    r"\b(do(es)?(n't| not)|did(n't| not)|none|no)\b"
    r"|\bnone of the (sources|pages|results)\b|\bno (information|mention)\b|\bnot (mentioned|"
    r"stated|specified|given|found|available) in\b", re.IGNORECASE)
MIN_OVERLAP = 0.6
MIN_SHARED, MAX_ADDED = 0.25, 3  # of the added last line: words in common, number of sources
# where a sentence ends; a source number after the full stop still belongs to it
_SENTENCES = re.compile(r"((?<=[.!?])\s+(?!\[)|(?<=[.!?] \[\d\])\s+|\n+)")
ADDED_LINE = re.compile(r"\n+(?:Sources|Pages read): \[\d+\](?:, \[\d+\])*\s*$")

_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)*"
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december")
_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
          r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?")
_DATE = re.compile(
    rf"\b(?P<m1>{_MONTH}) (?P<d1>\d{{1,2}})(?:st|nd|rd|th)?\b(?!\.\d)(?:,? (?P<y1>\d{{4}})\b)?"
    rf"|\b(?P<d2>\d{{1,2}})(?:st|nd|rd|th)? (?:of )?(?P<m2>{_MONTH})(?:,? (?P<y2>\d{{4}})\b)?"
    r"|\b(?P<y3>\d{4})-(?P<m3>\d{2})-(?P<d3>\d{2})(?!\d)", re.IGNORECASE)
_CURRENCY = r"(?:(?:US)?[$€£¥₹]|\b(?:USD|EUR|GBP|RON|INR|CHF) )\s?"
_UNIT = (r"(?:\s?(?:%|‰|°\s?[CF]?|[$€£¥₹])|[\s-]?(?:[kKMGTP]i?[Bb](?:/s|ps)?|[kMGT]?Hz|[kMG]?Wh?|"
         r"mAh|[nµmck]?m|k?g|ms|fps|bits?|bytes?|inch(?:es)?|cores?)\b"
         r"|\s(?:percent|per cent|dollars?|euros?|pounds?|lei|million|billion|trillion|thousand|"
         r"(?:kilo|mega|giga|tera)(?:bytes?|bits?|hertz|watts?)|watts?|volts?|"
         r"degrees?(?: Celsius)?|(?:nano|milli|centi|kilo)?met(?:er|re)s?|(?:kilo)?grams?|miles?|"
         r"feet|hours?|minutes?|seconds?|days?|weeks?|months?|years?|"
         r"(?:US )?(?:USD|EUR|GBP|RON))\b)")
_FIGURE = re.compile(rf"(?P<money>{_CURRENCY})?(?<![\w.])(?P<v>v)?(?P<number>{_NUMBER})"
                     rf"(?P<unit>(?:{_UNIT}){{1,2}})?", re.IGNORECASE)
_COUNTED = re.compile(r"hour|minute|second|day|week|month|year", re.IGNORECASE)
_AGAIN = re.compile(rf"{re.escape(NOT_STATED)}(?:\s*(?:,|;|-|–|—|/|to|and|or|x|×)*\s*"
                    rf"{re.escape(NOT_STATED)})+")
_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}


@dataclass(frozen=True)
class Cited:
    text: str
    numbers: tuple[int, ...]  # sources the answer names, in order of appearance
    how: str  # model | program | none
    unfounded: tuple[str, ...] = ()  # figures no source contains: replaced in the text

    @property
    def added(self) -> bool:
        """The model named no source; the program did."""
        return self.how == "program"


def _outside_code(text: str, change) -> str:
    out, at = [], 0
    for match in _CODE.finditer(text):
        out += [change(text[at:match.start()]), match.group(0)]
        at = match.end()
    return "".join([*out, change(text[at:])])


def says_not_found(text: str) -> bool:
    return NOT_FOUND.search(text.replace("’", "'")) is not None


# --- figures ------------------------------------------------------------------------------------


def _plain(figure: str) -> str:
    return figure.replace(",", "").removesuffix(".00")


def _figures(text: str) -> set[str]:
    """Numbers, versions, dates, without thousands separators."""
    words = {_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _WORDS}
    return words | {_plain(f) for f in re.findall(_NUMBER, text)}


def _dates(text: str) -> set[tuple[int, int, int | None]]:
    """``(month, day, year or None)``, each date also without its year; "10/09/2026" both ways."""
    out = set()
    for a, b, year in re.findall(r"(?<![\d./])(\d{1,2})[./-](\d{1,2})[./-](\d{4})(?!\d)", text):
        out |= {(int(m), int(d), y) for m, d in ((a, b), (b, a)) for y in (int(year), None)}
    for match in _DATE.finditer(text):
        month, day, year = _date(match)
        out |= {(month, day, year), (month, day, None)}
    return out


def _date(match: re.Match[str]) -> tuple[int, int, int | None]:
    name = match["m1"] or match["m2"]
    month = next(i for i, m in enumerate(_MONTHS, 1) if m.startswith(name.lower()[:3])) \
        if name else int(match["m3"])
    year = match["y1"] or match["y2"] or match["y3"]
    return month, int(match["d1"] or match["d2"] or match["d3"]), int(year) if year else None


class Checker:
    """Compares the figures of one answer with its sources; ``removed``: those it replaced."""

    def __init__(self, sources: Sequence[Source], question: str = "", local: str = "") -> None:
        """``local``: what this computer said about itself for the same question."""
        now = time.localtime()
        self.sources, self.question = tuple(sources), question
        pages = " \n".join(f"{s.title} {s.text}" for s in sources)
        self._known = _figures(f"{question} {now.tm_year} {pages}")
        self._local = _figures(local)
        self._decimals = {name: [float(k) for k in known if k.count(".") <= 1]
                          for name, known in (("known", self._known), ("local", self._local))}
        self._dates = _dates(f"{question} {pages} {local}") | {
            (now.tm_mon, now.tm_mday, now.tm_year), (now.tm_mon, now.tm_mday, None)}
        self.removed: list[str] = []

    def _found(self, figure: str, where: str = "known") -> bool:
        known = self._known if where == "known" else self._local
        if figure in known or any(k.startswith(f"{figure}.") for k in known):
            return True
        digits = len(figure.partition(".")[2])
        return figure.count(".") <= 1 and len(figure) > 1 and any(
            abs(float(figure) - d) <= 0.5 * 10.0 ** -digits + 1e-9
            for d in self._decimals[where])

    def _date_found(self, match: re.Match[str]) -> bool:
        month, day, year = _date(match)
        if (month, day, year) in self._dates:
            return True
        if year is None or str(year) not in self._known:
            return False
        # the page has the day without the year, or a range ("10-12 October 2026")
        return (month, day, None) in self._dates or (day > 9 and str(day) in self._known)

    def replace(self, text: str) -> str:
        """The text with every unsupported figure replaced (code is left alone)."""
        return _outside_code(text, self._replace)

    def _replace(self, text: str) -> str:
        out, at = [], 0
        for start, end, shown in self._unsupported(text):
            self.removed.append(shown)
            out += [text[at:start], NOT_STATED]
            at = end
        return _AGAIN.sub(NOT_STATED, "".join([*out, text[at:]])) if out else text

    def _unsupported(self, text: str) -> list[tuple[int, int, str]]:
        taken = [m.span() for m in MARK.finditer(text)]  # source numbers are not figures
        found = []
        for match in _DATE.finditer(text):
            taken.append(match.span())
            if not self._date_found(match):
                found.append((*match.span(), match.group(0)))
        for match in _FIGURE.finditer(text):
            number, (start, end) = _plain(match["number"]), match.span()
            if any(a < end and start < b for a, b in taken):
                continue
            if re.fullmatch(r"\s*", text[text.rfind("\n", 0, start) + 1:start]) and \
                    re.match(r"[.)]\s", text[end:]):
                continue  # the number of a list entry
            small = re.fullmatch(r"\d", number) and not match["money"] and (
                not match["unit"] or _COUNTED.search(match["unit"]))
            if not small and not self._found(number) and not self._found(number, "local"):
                found.append((start, end, match.group(0).strip()))
        return sorted(found)

    def unmark_local(self, text: str) -> str:
        """Without the source numbers of sentences whose figures only this computer reported."""
        if not self._local:
            return text

        def sentence(part: str) -> str:
            figures = [f for f in map(_plain, re.findall(_NUMBER, MARK.sub(" ", part)))
                       if not re.fullmatch(r"\d", f)]
            only_local = [f for f in figures if not self._found(f)]
            return without(part) if only_local and len(only_local) == len(figures) else part

        return _outside_code(text, lambda part: "".join(
            sentence(s) for s in _SENTENCES.split(part)))

    def finish(self, text: str) -> Cited:
        """The whole answer, its figures already replaced, with correct source numbers."""
        cited = _numbers(self.unmark_local(text), self.sources)
        return Cited(cited.text, cited.numbers, cited.how, tuple(dict.fromkeys(self.removed)))


def check(text: str, sources: Sequence[Source], question: str = "", local: str = "") -> Cited:
    """The answer with supported figures only and with correct source numbers."""
    checker = Checker(sources, question, local)
    return checker.finish(checker.replace(text))


class CheckedText:
    """Checks an answer while it is being written, so that nothing unsupported is shown even for a
    moment. Words go through at once; from the first figure on a sentence waits until it is complete
    (a unit, a year or a second half may still follow)."""

    _RISKY = re.compile(rf"[\d`$€£¥₹]|\b(?:USD|EUR|GBP|RON)\b|\b{_MONTH}", re.IGNORECASE)
    _END = re.compile(r"[.!?:]\s+|\n+")

    def __init__(self, checker: Checker, say) -> None:
        self.checker, self._say = checker, say
        self._waiting, self._code = "", False

    def add(self, piece: str) -> None:
        self._waiting += piece
        ends = [m.end() for m in self._END.finditer(self._waiting)]
        # a source number after the full stop still belongs to the sentence
        cut = next((e for e in reversed(ends) if self._waiting[e:e + 1] not in ("[", "")), 0)
        rest = self._waiting[cut:]
        risky = self._RISKY.search(rest)
        space = rest.rfind(" ", 0, risky.start() if risky else len(rest))
        self._pass(cut + space + 1)

    def flush(self) -> None:
        self._pass(len(self._waiting))

    def _pass(self, n: int) -> None:
        text, self._waiting = self._waiting[:n], self._waiting[n:]
        if self._code and text:  # in a code block, which is not checked: up to its end
            end = text.find("```") + 3
            code, text = (text, "") if end < 3 else (text[:end], text[end:])
            self._code = end < 3
            self._say(code)
        if text:
            self._code = text.count("```") % 2 == 1
            self._say(self.checker.replace(text))


# --- source numbers -----------------------------------------------------------------------------


def _numbers(text: str, sources: Sequence[Source]) -> Cited:
    valid = {s.number for s in sources}
    used: list[int] = []

    def rewrite(part: str) -> str:
        def mark(match: re.Match[str]) -> str:
            whole = match.group(0)
            numbers = []
            for dash, n in re.findall(r"([-–]?)\s*(\d{1,2})", match.group(1)):
                first = numbers[-1] + 1 if dash and numbers else int(n)  # "1-4": all of them
                numbers += range(first, int(n) + 1)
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
    if not sources or not text:
        return Cited(text, (), "none")
    if not says_not_found(text) and (best := supporting(text, sources)) is not None:
        return Cited(f"{text} [{best}]", (best,), "program")
    pages = closest(text, sources)
    title = "Pages read" if says_not_found(text) else "Sources"
    return Cited(f"{text}\n\n{title}: {', '.join(f'[{n}]' for n in pages)}", pages, "program")


def _shares(text: str, sources: Sequence[Source]) -> list[tuple[float, bool, int]]:
    """Per source: share of the answer's words it contains, whether all its numbers, its number."""
    words = set(terms(text))
    numbers = {w for w in words if any(c.isdigit() for c in w)}
    out = []
    for source in sources:
        known = set(terms(f"{source.title} {source.text}"))
        out.append((len(words & known) / max(1, len(words)), numbers <= known, source.number))
    return out


def supporting(text: str, sources: Sequence[Source]) -> int | None:
    """The source that clearly contains what the answer says."""
    share, _, number = max((s for s in _shares(text, sources) if s[1]),
                           key=lambda s: s[0], default=(0.0, False, None))
    return number if share >= MIN_OVERLAP else None


def closest(text: str, sources: Sequence[Source]) -> tuple[int, ...]:
    """The sources that share most words with the answer, at least one, at most three."""
    ranked = sorted(_shares(text, sources), key=lambda s: (-s[0], s[2]))
    kept = [n for share, _, n in ranked[:MAX_ADDED] if share >= MIN_SHARED] or [ranked[0][2]]
    return tuple(sorted(kept))


def remembered(cited: Cited) -> str:
    """The answer as the model sees it in later questions: without source numbers."""
    return without(ADDED_LINE.sub("", cited.text))


def without(text: str) -> str:
    """Without source numbers."""
    return _outside_code(text, lambda part: re.sub(r"\s*\[\d{1,2}\](?=[\s.,;:!?)\[]|$)", "", part))
