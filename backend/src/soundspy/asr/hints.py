"""Names that speech recognition does not know (step 12): "Cluj" is heard as "clues".

Whisper can be given such words beforehand. Given to every recognition they do harm: on dev-clean
the model then recited the list for 156 of 160 recordings of plain noise (3 without it), and made
8.6 % instead of 6.1 % errors on noisy speech. So the words are used in a **second look** only::

    recognise without the words ─► "What is the weather in clues today?"
         │  does a part of it look like one of the words ("clues" ~ "Cluj")?  no ─► done
         ▼
    recognise again with them ──► "What is the weather in Cluj today?"
         ▼
    take over the words that replaced the look-alikes, and nothing else

A name must therefore be heard by the second look **and** resemble what the first one wrote, by its
letters or its consonants. Results that count as noise (``reject.py``) get no second look.
Measured: of 70 sentences with a name, spoken by seven synthetic voices, 27 had it right before and
70 now (with noise 11 -> 59 at 5 dB, 6 -> 36 at 0 dB); none of 563 ordinary ones changed, 27 % were
looked at twice (+0.2 s each).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from difflib import SequenceMatcher

_EDGES = re.compile(r"^(\W*)(.*?)((?:['’]s)?\W*)$", re.DOTALL)


def _letters(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


def _bare(word: str) -> str:
    return _EDGES.match(word).group(2)


# ordinary words that are only one letter away from a name ("Qwen")
_KEPT = frozenset({"when", "whens", "then"})
_SOUNDS = ((r"qu|qw", "kw"), (r"ck|q|c(?![eiyh])", "k"), (r"c(?=[eiy])", "s"), (r"ph", "f"),
           (r"g(?=[eiy])", "j"), (r"x", "ks"), (r"(?<=.)[aeiouyh]", ""), (r"(.)\1+", r"\1"))


def _sound(text: str) -> str:
    """Roughly the consonants one hears: "Quinn" and "Qwen" are both "kwn"."""
    out = _letters(text)
    for pattern, sound in _SOUNDS:
        out = re.sub(pattern, sound, out)
    return out


def similarity(heard: str, name: str) -> float:
    """0...1 from the letters in common, in order, or from the consonants if those fit better (less
    0.1: they are few, so more words share them); spaces, hyphens and capitals do not count."""
    if _letters(heard) in _KEPT:
        return 0.0

    def alike(a: str, b: str) -> float:
        return SequenceMatcher(None, a, b, autojunk=False).ratio()

    return max(alike(_letters(heard), _letters(name)), alike(_sound(heard), _sound(name)) - 0.1)


def _windows(words: Sequence[str], hint: str):
    """Every run of words that could be ``hint``: one word may be heard as two."""
    for start in range(len(words)):
        for length in range(1, len(re.split(r"[\s-]+", hint)) + 2):
            if start + length <= len(words):
                yield start, start + length


def suspicious(text: str, hints: Sequence[str], threshold: float) -> bool:
    """Whether a part of ``text`` resembles a hint; the hints it already contains do not count."""
    words = [_bare(w) for w in text.split()]
    names = {_letters(h) for h in hints}
    known = {i for hint in hints for start, end in _windows(words, hint)
             if _letters("".join(words[start:end])) in names for i in range(start, end)}
    return any(similarity(" ".join(words[start:end]), hint) >= threshold
               for hint in hints for start, end in _windows(words, hint)
               if known.isdisjoint(range(start, end)))


def _placed(old: Sequence[str], new: str) -> str:
    """``new`` with the punctuation that stood around the words it replaces."""
    return _EDGES.match(old[0]).group(1) + new + _EDGES.match(old[-1]).group(3)


def spelled(words: list[str], hints: Sequence[str]) -> list[str]:
    """"sound spy", "fire crawl", "Cluj Napoca" in their own spelling. Same number of entries: the
    first one of a replaced run holds the name, the others are empty."""
    out = list(words)
    for hint in sorted(hints, key=len, reverse=True):
        for start, end in _windows(words, hint):
            run = [_bare(w) for w in words[start:end]]
            if all(out[start:end]) and _letters("".join(run)) == _letters(hint):
                out[start:end] = [_placed(words[start:end], hint), *[""] * (end - start - 1)]
    return out


def merged(words: list[str], second: str, hints: Sequence[str], threshold: float) -> list[str]:
    """``words`` (the first look) with the names of the ``second`` look in the places where the
    first one wrote something similar. Same number of entries, see :func:`spelled`."""
    out, other = list(words), second.split()
    names = {_letters(h): h for h in hints}
    matcher = SequenceMatcher(None, [_letters(w) for w in words], [_letters(w) for w in other],
                              autojunk=False)
    for kind, a, b, c, d in matcher.get_opcodes():
        if kind != "replace":
            continue
        for start in range(c, d):
            for end in range(d, start, -1):
                name = names.get(_letters("".join(_bare(w) for w in other[start:end])))
                if name is None:
                    continue
                places = [(similarity(" ".join(map(_bare, words[i:j])), name), i, j)
                          for i in range(a, b) for j in range(i + 1, b + 1) if all(out[i:j])]
                best = max(places, default=(0.0, 0, 0))
                if (start, end) == (c, d) and all(out[a:b]):  # "you TCN" -> "UTCN", not "you UTCN"
                    whole = similarity(" ".join(map(_bare, words[a:b])), name)
                    best = (whole, a, b) if whole >= threshold else best
                if best[0] >= threshold:
                    _, i, j = best
                    out[i:j] = [_placed(words[i:j], name), *[""] * (j - i - 1)]
                break
    return out
