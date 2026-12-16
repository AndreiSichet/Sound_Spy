"""Word error rate (step 09): how many words a transcript got wrong.

Both texts are normalised first (Whisper's own English normaliser, ``asr/normalizer``: case,
punctuation, numbers, contractions, British / American spelling), so "What's 20 GB?" and "what is
twenty gb" differ in nothing. Then the fewest word **substitutions, deletions and insertions**
that turn the reference into the hypothesis are counted (Levenshtein distance on words)::

    WER = (S + D + I) / words in the reference

Two spellings of the same words are not errors (step 10; the owner's real-room test had no other
"mistakes" than these):

* **units:** "five gigabytes" = "5GB" (``UNITS``, applied after Whisper's rules);
* **compounds:** "back-end" = "back end" = "backend", "some one" = "someone": two or three
  neighbouring words may match one word of the other text if they spell it together. Parts of a
  single letter or with digits never join ("a part" is not "apart", "20 26" is not "2026").

``strict=True`` counts as step 09 did (for comparisons).

A set's WER divides the summed errors by the summed reference words, so long utterances count
for more than short ones. It can exceed 100 % (a recogniser that invents words).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from soundspy.asr.normalizer import EnglishTextNormalizer

_NORMALIZER = EnglishTextNormalizer()

# written out -> the symbol. Only this direction: the symbol alone may be a word ("Ms", "am")
UNITS = {
    "kilobyte": "kb", "megabyte": "mb", "gigabyte": "gb", "terabyte": "tb",
    "kilobit": "kbit", "megabit": "mbit", "gigabit": "gbit",
    "hertz": "hz", "kilohertz": "khz", "megahertz": "mhz", "gigahertz": "ghz",
    "microsecond": "us", "millisecond": "ms", "decibel": "db",
    "milliwatt": "mw", "kilowatt": "kw", "millimeter": "mm", "centimeter": "cm",
    "kilometer": "km", "kilogram": "kg",
}
_UNIT = re.compile(r"\b(" + "|".join(sorted(UNITS, key=len, reverse=True)) + r")s?\b")
MAX_PARTS = 3  # a compound is written in at most this many words


def normalize(text: str, *, strict: bool = False) -> str:
    out = _NORMALIZER(text).strip()
    return out if strict else _UNIT.sub(lambda m: UNITS[m.group(1)], out)


def _compound(parts: list[str], word: str) -> bool:
    return ("".join(parts) == word and word.isalpha()
            and all(len(part) > 1 for part in parts))


@dataclass(frozen=True)
class WordErrors:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    words: int = 0  # in the reference

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def wer(self) -> float | None:
        return self.errors / self.words if self.words else None

    def __add__(self, other: WordErrors) -> WordErrors:
        return WordErrors(self.substitutions + other.substitutions,
                          self.deletions + other.deletions, self.insertions + other.insertions,
                          self.words + other.words)


def word_errors(reference: str, hypothesis: str, *, normalized: bool = False,
                strict: bool = False) -> WordErrors:
    """Errors of one pair (minimum edit distance; ties prefer substitutions)."""
    if not normalized:
        reference = normalize(reference, strict=strict)
        hypothesis = normalize(hypothesis, strict=strict)
    ref, hyp = reference.split(), hypothesis.split()
    # rows[i][j] = (errors, S, D, I) for ref[:i] -> hyp[:j]
    rows = [[(j, 0, 0, j) for j in range(len(hyp) + 1)]]
    for i, word in enumerate(ref, 1):
        previous, row = rows[-1], [(i, 0, i, 0)]
        rows.append(row)
        for j, guess in enumerate(hyp, 1):
            e, s, d, n = previous[j - 1]
            options = [(e, s, d, n) if word == guess else (e + 1, s + 1, d, n)]
            e, s, d, n = previous[j]
            options.append((e + 1, s, d + 1, n))
            e, s, d, n = row[j - 1]
            options.append((e + 1, s, d, n + 1))
            if not strict:
                for k in range(2, MAX_PARTS + 1):
                    if i >= k and _compound(ref[i - k:i], guess):
                        options.append(rows[i - k][j - 1])
                    if j >= k and _compound(hyp[j - k:j], word):
                        options.append(previous[j - k])
            row.append(min(options, key=lambda c: c[0]))
    _, s, d, n = rows[-1][-1]
    return WordErrors(s, d, n, len(ref))


def total(errors: Iterable[WordErrors]) -> WordErrors:
    out = WordErrors()
    for e in errors:
        out = out + e
    return out
