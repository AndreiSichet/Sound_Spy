"""From a web page to the few paragraphs that matter for the question (step 11)::

    HTML ─► main text (trafilatura: no menus, scripts, styles, comments) ─► neutralised
         ─► chunks of about ``chunk_tokens`` ─► BM25 against the question and the query
         ─► the best ones, at most ``max_context_tokens`` in total

**Neutralised:** the text will stand inside the model's prompt. Everything that could pass for
the prompt's own structure is removed: the marks between messages (``<|im_end|>``), tags for tool
calls, thinking and sources, and reference numbers like ``[12]``, which would look like our own
source numbers.

**BM25** (Robertson and Zaragoza) is the classic ranking formula of search engines: a chunk counts
more the more of the question's words it contains, rare words more than frequent ones, long chunks a
little less. No model, a millisecond.

**Coverage** (step 12). Ranking always finds a best chunk, also when no page is about the question:
asked for "Blender 9.0" the pages are about Blender 5.3. :func:`coverage` says how much of what
the question names (names, and numbers together with the name before them) one page contains.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import warnings
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from soundspy.engine import cpu

CHARS_PER_TOKEN = 2.9  # measured on five searches (2.5-3.4): names, numbers and tables
K1, B = 1.2, 0.6
MAX_TEXT = 200_000  # characters of one page that are considered

_CONTROL = re.compile(r"<\|[^<>|]{0,40}\|>|\[/?(?:INST|SYS)\]|<<?/?SYS>>?", re.IGNORECASE)
_TAGS = re.compile(r"</?\s*(?:sources?|tool[\w-]*|function[\w-]*|parameter[\w-]*|think(?:ing)?|"
                   r"system|user|assistant|im_start|im_end|s)\b[^<>]{0,200}>", re.IGNORECASE)
_REFERENCE = re.compile(r"\[\s*(?:\d{1,3}|[a-z]|note \d+|citation needed|edit)\s*\]",
                        re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9]+(?:[.'’][a-z0-9]+)*", re.IGNORECASE)
STOP = frozenset("""a about an and any are as at be been by can could did do does for from had has
have how i in into is it its me my of on or our should so tell than that the their them then there
these they this to us was we were what when where which who whom whose why will with would you your
please search look find web internet online""".split())


# words of a question that say what is wanted, not what it is about: pages use other ones
GENERIC = frozenset("""latest newest new current currently recent recently stable version release
released releases date year month day today yesterday now tonight much many long old big price cost
costs number one two kind type name named called tell know get got make made use used work works
mean means best good more most here last next first still already happened happen news going say
said
""".split())
_UNIT = r"(?:[kmgt]i?b|[mg]hz|gigabytes?|megabytes?|terabytes?|bit|watts?|w|inch(?:es)?|cores?|%)\b"


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + 1


def neutral(text: str) -> str:
    """Without anything that could be read as part of the prompt's structure."""
    for pattern in (_CONTROL, _TAGS):
        while (new := pattern.sub("", text)) != text:  # again: "<<|x|>|im_end|>"
            text = new
    text = _REFERENCE.sub("", text)
    return "".join(c for c in text if c in "\n\t" or (c.isprintable() and c not in "​⁠﻿"))


@lru_cache(maxsize=1)
def _trafilatura() -> Any:
    """The library, without its messages about every page that has no text."""
    with warnings.catch_warnings():  # it also looks for a proxy package nobody needs
        warnings.simplefilter("ignore")
        import trafilatura
    for name in ("trafilatura", "htmldate"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    return trafilatura


_extracting = threading.Lock()


@contextmanager
def _giving_way() -> Iterator[None]:
    """Extracting a page is up to a second of pure computing. One page after the other (several at
    once are not faster), and the thread that processes the sound goes first."""
    with _extracting, cpu.giving_way():
        yield


def main_text(html: bytes, url: str) -> tuple[str, str | None]:
    """``(text, date)`` of a page; an empty text when nothing readable was found."""
    with _giving_way():
        page = _trafilatura().bare_extraction(
            html, url=url, include_comments=False, include_tables=True, favor_recall=True,
            with_metadata=True,  # the date: of the last change, only if the page states it
            date_extraction_params={"original_date": False, "extensive_search": False})
    if page is None:
        return "", None
    text = re.sub(r"[ \t]+", " ", re.sub(r"\|[ \t|:-]*\n", "\n", str(page.text or "") + "\n"))
    return neutral(re.sub(r"\n\s*\n+", "\n", text)).strip()[:MAX_TEXT], page.date


def chunks(text: str, size: int) -> list[str]:
    """Pieces of about ``size`` tokens that end at lines or, in long lines, at sentences."""
    limit = int(size * CHARS_PER_TOKEN)
    parts: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if len(line) <= limit:
            parts.append(line)
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            parts += [sentence[i:i + limit] for i in range(0, len(sentence), limit)]
    out, now = [], ""
    for part in filter(None, parts):
        if now and len(now) + len(part) + 1 > limit:
            out.append(now)
            now = part
        else:
            now = f"{now}\n{part}" if now else part
    return [*out, now] if now else out


def terms(text: str) -> list[str]:
    """Lower-case words without the most frequent ones and without plural or possessive endings."""
    out = []
    for word in _WORD.findall(text.lower().replace("’", "'")):
        word = word.removesuffix("'s")
        if word in STOP:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        out.append(word)
    return out


def bm25(query: Sequence[str], documents: Sequence[Sequence[str]]) -> list[float]:
    counts = [Counter(d) for d in documents]
    n, average = len(documents), sum(map(len, documents)) / max(1, len(documents)) or 1.0
    weights = {}
    for term in set(query):
        containing = sum(term in c for c in counts)
        weights[term] = math.log(1 + (n - containing + 0.5) / (containing + 0.5))
    return [sum(w * c[t] * (K1 + 1) / (c[t] + K1 * (1 - B + B * len(d) / average))
                for t, w in weights.items() if c[t])
            for c, d in zip(counts, documents, strict=True)]


@dataclass(frozen=True)
class KeyTerms:
    words: dict[str, float]  # with their weight: names count most
    numbers: tuple[tuple[str, str], ...]  # ("pi", "8"), or ("", "2026") without a name before it


def key_terms(question: str) -> KeyTerms:
    """What a page has to contain to be about the question."""
    words: dict[str, float] = {}
    numbers: list[tuple[str, str]] = []
    before = ""
    for i, match in enumerate(_WORD.finditer(question.replace("’", "'"))):
        word = match.group(0)
        plain = next(iter(terms(word)), "")
        if any(c.isdigit() for c in word):
            year = re.fullmatch(r"(19|20)\d\d", word) is not None
            numbers.append(("" if year else before, word.lower()))
        elif plain and plain not in GENERIC:
            name = any(c.isupper() for c in word[1:]) or (i > 0 and word[0].isupper())
            words[plain] = 1.5 if name else 0.25
        # the name of "Raspberry Pi 8" is "pi"; "version 3" has none
        before = plain if plain and plain not in GENERIC and not word.isdigit() else ""
    return KeyTerms(words, tuple(dict.fromkeys(numbers)))


def coverage(question: str, page: str) -> float:
    """0-1: how much of what the question names the page contains. Without its numbers ("9.0" of
    Blender 9.0) at most 0.4: a page about another version does not answer the question."""
    key = key_terms(question)
    text = page.lower().replace("’", "'")
    have = set(terms(text))

    def has_number(name: str, number: str) -> bool:
        # 3.15 also as 3.15.3; "8 GB" is not the 8 of "Pi 8"
        pattern = rf"(?<![\d.]){re.escape(number)}(?!\d|\s?{_UNIT})"
        if name and (number.replace(".", "").isdigit() and len(number.replace(".", "")) < 3):
            pattern = rf"{re.escape(name)}[^\d\n]{{0,15}}?{re.escape(number)}(?!\d|\s?{_UNIT})"
        elif not name:
            pattern = rf"(?<![\d.]){re.escape(number)}(?!\d)"
        return re.search(pattern, text) is not None

    share = 1.0
    if key.words:
        share = sum(w for t, w in key.words.items() if t in have) / sum(key.words.values())
    if key.numbers:
        found = sum(has_number(*n) for n in key.numbers) / len(key.numbers)
        share *= 0.4 + 0.6 * found
    return share


@dataclass(frozen=True)
class Passage:
    page: int  # index of the page it is from
    position: int  # place within the page
    text: str


def select(pages: Sequence[Sequence[str]], titles: Sequence[str], question: str, *,
           max_tokens: int) -> list[list[Passage]]:
    """The best chunks of all ``pages`` (lists of chunks) within ``max_tokens``, per page in their
    original order. Every page that matches at all keeps at least its best chunk if there is
    room: several sources that agree are worth more than a long piece of one."""
    flat = [Passage(p, i, text) for p, page in enumerate(pages) for i, text in enumerate(page)]
    scores = bm25(terms(question), [terms(f"{titles[f.page]} {f.text}") for f in flat])
    order = sorted((i for i in range(len(flat)) if scores[i] > 0), key=lambda i: -scores[i])
    if not order:  # not one word in common (a question in other words): how each page begins
        order = [i for i, f in enumerate(flat) if f.position == 0]
    first_of_page = list({flat[i].page: i for i in reversed(order)}.values())
    chosen: set[int] = set()
    room = max_tokens
    for i in [*sorted(first_of_page, key=lambda i: -scores[i]), *order]:
        cost = estimate_tokens(flat[i].text)
        if i not in chosen and cost <= room:
            chosen.add(i)
            room -= cost
    return [[flat[i] for i in sorted(chosen) if flat[i].page == p] for p in range(len(pages))]
