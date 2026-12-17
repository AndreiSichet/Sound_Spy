"""What must not leave this computer (step 11).

A web search sends its words to a search service, so every query passes through
:func:`clean_query`, whoever wrote it (the model, a rule, the user's own words):

1. **Always removed:** e-mail, IP and MAC addresses, file paths, device identifiers and long numbers
   (serials, phone and card numbers), and the names of the Windows account and of the computer.
2. **What the user said about themselves** in this conversation ("my name is ...", "I live at ...",
   "my password is ..."): removed too, also when it was said several questions ago.
3. **What the assistant read on this computer** during the conversation (the model remembers its
   earlier answers, so this does too): every number from 10 on (free space, battery, load) and every
   device name is removed unless the user said it or the tool marked it as shareable. Shareable are
   facts thousands of computers have in common: the model of the graphics card or processor, memory
   size, the version of Windows or of a driver. "Is my graphics card good for X?" may become
   "RTX 3050 Ti X", but the free space on D: stays here.

The rule works on the words of the query. It cannot recognise everything that is personal (a name
nobody introduced as one): the question itself is the user's decision, and the page shows the query
while it is being sent.
"""

from __future__ import annotations

import getpass
import os
import platform
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

_OCTET = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
IPV4 = re.compile(rf"(?<![\w.]){_OCTET}(?:\.{_OCTET}){{3}}(?![\w.])")
IPV6 = re.compile(r"(?<![\w:])(?:[0-9a-f]{1,4}:){7}[0-9a-f]{1,4}(?:%\w+)?(?![\w:])"
                  r"|(?<![\w:])(?=[a-f:]*\d)[0-9a-f]{1,4}(?::[0-9a-f]{1,4})*::(?:[0-9a-f]{1,4}(?::[0-9a-f]{1,4})*)?"
                  r"(?:%\w+)?(?![\w:])", re.IGNORECASE)
MAC = re.compile(r"(?<![\w:-])[0-9a-f]{2}(?:[:-][0-9a-f]{2}){5}(?![\w:-])", re.IGNORECASE)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PATH = re.compile(r"""(?:\b[a-z]:[\\/]|\\\\|(?<!\S)~[\\/]|(?<!\S)/(?:home|users|mnt|etc|var)/)"""
                  r"""[^\s"'<>|]*""", re.IGNORECASE)
GUID = re.compile(r"\b(?:gpu-)?[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
                  re.IGNORECASE)
# a long run of digits (with separators), or of letters mixed with digits: serials, phone numbers
LONG_NUMBER = re.compile(r"(?<![\w.])\+?\d(?:[ ()/-]?\d){8,}(?!\w)")
SERIAL = re.compile(r"\b(?=(?:[a-z]*\d){4})(?=\d*[a-z])[a-z0-9]{12,}\b", re.IGNORECASE)
PATTERNS = (("e-mail address", EMAIL), ("file path", PATH), ("identifier", GUID),
            ("network address", MAC), ("network address", IPV6), ("network address", IPV4),
            ("long number", LONG_NUMBER), ("serial number", SERIAL))

# what people say about themselves; the group is the personal part. An unknown word order is not
# caught: see the module's last paragraph.
_NAME = r"([A-Z][\w'’-]+(?: [A-Z][\w'’-]+){0,3})"
_WORD = r"([\w'’-]+)(?= and\b|[,.;!?]|$)"  # recognised speech may lack the capital letters
_REST = r"([^.;!?\n]{2,80})"
INTRODUCTIONS = (
    ("name", re.compile(rf"\b(?i:my (?:full |first |last |family )?name is|my name's|i am called|"
                        rf"i'm called|call me) {_NAME}")),
    ("name", re.compile(rf"\b(?i:my (?:full |first |last |family )?name is|my name's) {_WORD}")),
    ("address", re.compile(rf"\b(?i:my (?:home |street )?address is|i live (?:at|on)) {_REST}")),
    ("secret", re.compile(rf"\b(?i:my (?:\w+ )?(?:password|passcode|pin|pin code|login|user ?name|"
                          rf"account number|phone number|card number|serial number|e-?mail"
                          rf"(?: address)?)) (?:is|are) {_REST}")),
    ("birthday", re.compile(rf"\b(?i:my (?:birthday|date of birth) is|i was born on) {_REST}")),
)

# account and computer names that are ordinary words: removing them would spoil harmless queries
COMMON = {"user", "admin", "administrator", "guest", "owner", "home", "laptop", "desktop", "pc",
          "localhost", "public", "default", "root", "users", "workgroup"}


def computer_names() -> set[str]:
    """The names of the account, its folder and the computer (never shown, only compared)."""
    names = {os.environ.get(v, "") for v in ("USERNAME", "USER", "COMPUTERNAME", "USERDOMAIN")}
    names |= {platform.node(), Path.home().name}
    try:
        names.add(getpass.getuser())
    except (OSError, KeyError, ImportError):
        pass
    return {n for n in names if len(n) >= 3 and n.lower() not in COMMON}


def personal_terms(texts: Iterable[str]) -> set[str]:
    """What the user introduced as their own in the given questions."""
    found: set[str] = set()
    for text in texts:
        for _, pattern in INTRODUCTIONS:
            found |= {m.group(1).strip(" ,'\"") for m in pattern.finditer(text)}
    return {f for f in found if f}


@dataclass
class PrivateData:
    """For one conversation: what a query must not contain."""

    names: set[str] = field(default_factory=computer_names)
    personal: set[str] = field(default_factory=set)
    devices: set[str] = field(default_factory=set)  # "Anna's AirPods"
    local: set[str] = field(default_factory=set)  # words and numbers read on this computer ...
    shareable: set[str] = field(default_factory=set)  # ... unless they are here
    said: set[str] = field(default_factory=set)  # ... or the user said them

    def add_question(self, question: str) -> None:
        self.personal |= personal_terms([question])
        self.said |= set(_words(question))

    def add_local(self, content: str, shareable: Iterable[str] = (),
                  devices: Iterable[str] = ()) -> None:
        """What a tool read on this computer, and which parts of it may be mentioned."""
        self.local |= set(_words(content))
        self.devices |= set(devices)
        for text in shareable:
            self.shareable |= set(_words(text))


@dataclass(frozen=True)
class CleanQuery:
    text: str
    removed: tuple[str, ...]  # kinds only ("file path"): the words themselves are private


def _words(text: str) -> list[str]:
    return [w.strip(".:,;").lower() for w in re.findall(r"[\w][\w.:%°+-]*", text)]


def _telling(word: str) -> bool:
    """A number that could say something about this computer; "4" could not."""
    return any(c.isdigit() for c in word) and re.fullmatch(r"\d", word) is None


def _drop(text: str, term: str) -> tuple[str, bool]:
    pattern = rf"(?<!\w){re.escape(term)}(?:['’]s)?(?!\w)"
    new = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    return new, new != text


def hide_names(text: str, names: Iterable[str] | None = None) -> str:
    """Without the account's and the computer's name (device names: "Anna's AirPods")."""
    for name in computer_names() if names is None else names:
        text = _drop(text, name)[0]
    return " ".join(text.split())


def hide_addresses(text: str) -> str:
    for pattern in (MAC, IPV6, IPV4, EMAIL):
        text = pattern.sub("(hidden)", text)
    return text


def clean_query(query: str, private: PrivateData | None = None, *, question: str = "",
                longest: int = 200) -> CleanQuery:
    """The query without private parts. ``question``: the user's own words; a number that they
    said themselves is not treated as something read on this computer."""
    private = private or PrivateData()
    removed: list[str] = []
    text = " ".join(query.split())
    for kind, pattern in PATTERNS:
        new = pattern.sub(" ", text)
        if new != text:
            removed.append(kind)
        text = new
    for kind, terms in (("computer or account name", private.names),
                        ("device name", private.devices),
                        ("personal detail", private.personal)):
        for term in sorted(terms, key=len, reverse=True):
            text, hit = _drop(text, term)
            # a name is also removed in parts ("my name is Ana Pop" -> "Pop")
            parts = [p for p in term.split() if len(p) >= 3 and p[0].isupper()]
            for part in parts if kind == "personal detail" else ():
                text, part_hit = _drop(text, part)
                hit = hit or part_hit
            if hit:
                removed.append(kind)
    said = private.said | set(_words(question))
    kept = []
    for word in text.split():
        plain = _words(word)
        secret = [w for w in plain if w in private.local and w not in private.shareable
                  and w not in said and _telling(w)]
        if secret:
            removed.append("value read on this computer")
        else:
            kept.append(word)
    text = re.sub(r"\s+([,.;:?!])", r"\1", " ".join(kept)).strip(" ,;:-")
    return CleanQuery(text[:longest].strip(), tuple(dict.fromkeys(removed)))
