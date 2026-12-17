"""Cutting an answer that is still being written into pieces that can be spoken (step 12)::

    "RAM is fast. Sto" | "rage is slow" ...  ─►  "RAM is fast."   (at once)
                                                 "Storage is slow ..."

The voice computes a piece as a whole, so the first sentence can only be heard once it has been
computed completely. :class:`SentenceStream` therefore gives out

* every sentence as soon as the next one begins (a full stop inside "3.15", "e.g." or "Dr. Smith" is
  not an end; source numbers behind a full stop still belong to the sentence);
* a long sentence in parts, cut where a speaker would breathe (a comma, a colon, "and", "which"), or
  else before a small word ("of", "with", "is"): the first piece is short (``first_chars``), so that
  speaking starts early, and every later one may be 1.8 times as long as the one before (up to
  ``max_chars``): it is computed while that one is heard. Lengths are those of the **spoken** words:
  "117 GB" takes as long as "one hundred seventeen gigabytes";
* every entry of a list and every headline as a sentence of its own;
* for a block of code or a table, once per answer, ``DETAILS`` instead of reading it out;
* nothing of the last line that only lists the sources.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from soundspy.tts.normalize import spoken

DETAILS = "I've put the details on screen."

_ABBREVIATIONS = re.compile(
    r"(?:\b(?:e\.g|i\.e|etc|vs|approx|no|dr|mr|mrs|ms|prof|st|fig|inc|ltd|co|corp|jan|feb|mar|apr|"
    r"jun|jul|aug|sept?|oct|nov|dec|u\.s|u\.k)|\b[A-Z])\.$", re.IGNORECASE)
_END = re.compile(r"[.!?…][\"'”’)*_]*(?:\s*\[\d{1,2}\])*(?=\s+(?!\[(?:\d|$))\S)")
_MARKS = re.compile(r"(?:\s*\[\d{1,2}\])+")
_SOURCES = re.compile(r"^\s*(?:sources|pages read)\s*:\s*\[\d", re.IGNORECASE)
_LIST = re.compile(r"^\s*(?:[-*+•]|\d{1,2}[.)])\s+")
# where a long sentence may be cut, best first; each cut leaves the mark or word where it belongs
_CUTS = ((re.compile(r"[;:]\s|\s[–—-]\s|,\s(?=(?:and|but|while|which|so|or)\b)"), "clause"),
         (re.compile(r",\s(?!\d)|\s(?=\()"), "clause"),
         (re.compile(r"\s(?=(?:and|but|while|which|because|so|that|or|with|when|after)\s)"),
          "phrase"),
         (re.compile(r"\s(?=(?:is|are|was|were|has|have|can|will|of|in|on|at|for|from|to|by|into|"
                     r"than|about|using|through|between)\s)"), "phrase"))
MIN_PIECE = 18  # characters as spoken: shorter pieces sound chopped
GROWTH = 1.8
TOLERANCE = 1.15  # so much longer may a piece be, for a better place to cut

After = Literal["sentence", "clause", "phrase"]


@dataclass(frozen=True)
class Piece:
    text: str  # as written (Markdown); normalize.spoken() turns it into words
    after: After = "sentence"  # what ends behind it, which decides about the pause

    @property
    def ends(self) -> bool:
        return self.after == "sentence"


class SentenceStream:
    """Feed it the answer as it arrives; ``add`` and ``finish`` return what can be spoken now."""

    def __init__(self, first_chars: int = 40, max_chars: int = 200) -> None:
        self.first_chars, self.max_chars = first_chars, max_chars
        self._waiting = ""
        self._code = self._told = False
        self._given = 0
        self._limit = first_chars  # of the next piece

    def add(self, text: str) -> list[Piece]:
        self._waiting += text
        out: list[Piece] = []
        while "\n" in self._waiting:
            line, self._waiting = self._waiting.split("\n", 1)
            out += self._line(line, complete=True)
        if not self._skipped(self._waiting) and not _undecided(self._waiting):
            out += self._sentences(complete=False)
        return out

    def finish(self) -> list[Piece]:
        line, self._waiting = self._waiting, ""
        return self._line(line, complete=True)

    # --------------------------------------------------------------------------------------------

    def _skipped(self, line: str) -> bool:
        start = line.lstrip()
        return self._code or start.startswith(("```", "|")) or _SOURCES.match(line) is not None

    def _details(self) -> list[Piece]:
        if self._told:
            return []
        self._told = True
        return [self._give(DETAILS)]

    def _line(self, line: str, *, complete: bool) -> list[Piece]:
        start = line.strip()
        if start.startswith("```"):
            self._code = not self._code and not (len(start) > 3 and start.endswith("```"))
            return self._details()
        if self._code or _SOURCES.match(line):
            return []
        if start.startswith("|"):
            return self._details()
        if not re.search(r"\w", start) or re.fullmatch(r"[-*_=\s]{3,}", start):
            return []
        rest, self._waiting = self._waiting, line
        out = self._sentences(complete=complete)
        self._waiting = rest
        return out

    def _give(self, text: str, after: After = "sentence") -> Piece:
        self._given += 1
        self._limit = max(self.first_chars, min(self.max_chars, round(GROWTH * _said(text))))
        return Piece(text.strip(), after)

    def _sentences(self, *, complete: bool) -> list[Piece]:
        """Takes whole sentences out of ``_waiting`` (one line); ``complete``: its rest as well."""
        out: list[Piece] = []
        while (end := self._sentence_end()) is not None:
            out += self._parts(self._waiting[:end])
            self._waiting = self._waiting[end:].lstrip()
        if complete:
            if re.search(r"\w", self._waiting):
                out += self._parts(self._waiting)
            self._waiting = ""
        else:  # a sentence that is getting long: its beginning can be spoken already
            while (cut := self._cut(self._waiting, whole=False)) is not None:
                out.append(self._give(self._waiting[:cut[0]], cut[1]))
                self._waiting = self._waiting[cut[0]:].lstrip()
        return out

    def _sentence_end(self) -> int | None:
        start = match.end() if (match := _LIST.match(self._waiting)) else 0
        for match in _END.finditer(self._waiting, start):
            before = self._waiting[:match.start() + 1]
            following = self._waiting[match.end():].lstrip()[:1]
            if match.group(0)[0] == "." and (_ABBREVIATIONS.search(before) or following.islower()):
                continue
            return match.end()
        return None

    def _parts(self, sentence: str) -> list[Piece]:
        out: list[Piece] = []
        while (cut := self._cut(sentence, whole=True)) is not None:
            out.append(self._give(sentence[:cut[0]], cut[1]))
            sentence = sentence[cut[0]:].lstrip()
        return [*out, self._give(sentence)]

    def _cut(self, text: str, *, whole: bool) -> tuple[int, After] | None:
        """Where to cut a text that is too long for one piece; None: not (yet) necessary or
        possible. ``whole``: the sentence is complete."""
        limit, length = self._limit, _said(text)
        if length <= limit + (MIN_PIECE // 2 if whole else 0):
            return None
        later: list[tuple[int, int, After]] = []  # (length, place, what ends there)
        for cuts, after in _CUTS:
            places = []
            for match in cuts.finditer(text):
                place, rest = match.end(), _said(text[match.end():])
                if _inside(text[:place]) or whole and rest < MIN_PIECE:
                    continue
                if (said := _said(text[:place])) >= MIN_PIECE:
                    places.append((said, place, after))
            if fitting := [p for p in places if p[0] <= TOLERANCE * limit]:
                return fitting[-1][1:]
            later += places
        if not whole and self._given == 0 and length <= 1.5 * limit:
            return None  # perhaps a better place is still to come
        if later and min(later)[0] <= 1.5 * limit:
            return min(later)[1:]
        if length <= (1.5 if whole else 2) * limit and not later:
            return None
        # a long name, or no such place at all: between two words, but not inside "4 GB"
        words = [m.end() for m in re.finditer(r"(?<![\d.,])\s+(?=[^\W\d])", text)
                 if not _inside(text[:m.end()])]
        short = [p for p in words if MIN_PIECE <= _said(text[:p]) <= limit]
        if short or later:
            return (max(short) if short else min(later)[1]), "phrase"
        return (self.max_chars, "phrase") if length > 2 * self.max_chars else None


def _said(text: str) -> int:
    """The length of a text when it is spoken."""
    return len(spoken(text))


def _inside(text: str) -> bool:
    """The end of ``text`` lies between brackets or in a command: no place for a pause."""
    return text.count("(") > text.count(")") or text.count("[") > text.count("]") \
        or text.count("`") % 2 == 1


def _undecided(line: str) -> bool:
    """The beginning of a line that may still become a code block, a table or a list of sources."""
    start = line.strip().lower()
    return start in ("`", "``") or "sources:".startswith(start) and start != "" or \
        "pages read:".startswith(start) and start != "" or \
        re.fullmatch(r"(sources|pages read):\s*\[?", start) is not None
