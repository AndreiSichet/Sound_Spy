"""Word error rate (step 09): how many words a transcript got wrong.

Both texts are normalised first (Whisper's own English normaliser, ``asr/normalizer``: case,
punctuation, numbers, contractions, British / American spelling), so "What's 20 GB?" and "what is
twenty gb" differ in nothing. Then the fewest word **substitutions, deletions and insertions**
that turn the reference into the hypothesis are counted (Levenshtein distance on words)::

    WER = (S + D + I) / words in the reference

A set's WER divides the summed errors by the summed reference words, so long utterances count
for more than short ones. It can exceed 100 % (a recogniser that invents words).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from soundspy.asr.normalizer import EnglishTextNormalizer

_NORMALIZER = EnglishTextNormalizer()


def normalize(text: str) -> str:
    return _NORMALIZER(text).strip()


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


def word_errors(reference: str, hypothesis: str, *, normalized: bool = False) -> WordErrors:
    """Errors of one pair (minimum edit distance; ties prefer substitutions)."""
    if not normalized:
        reference, hypothesis = normalize(reference), normalize(hypothesis)
    ref, hyp = reference.split(), hypothesis.split()
    # row[j] = (errors, S, D, I) for ref[:i] -> hyp[:j]
    row = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, word in enumerate(ref, 1):
        previous, row = row, [(i, 0, i, 0)]
        for j, guess in enumerate(hyp, 1):
            e, s, d, n = previous[j - 1]
            best = (e, s, d, n) if word == guess else (e + 1, s + 1, d, n)
            e, s, d, n = previous[j]
            best = min(best, (e + 1, s, d + 1, n), key=lambda c: c[0])
            e, s, d, n = row[j - 1]
            best = min(best, (e + 1, s, d, n + 1), key=lambda c: c[0])
            row.append(best)
    _, s, d, n = row[-1]
    return WordErrors(s, d, n, len(ref))


def total(errors: Iterable[WordErrors]) -> WordErrors:
    out = WordErrors()
    for e in errors:
        out = out + e
    return out
