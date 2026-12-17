"""A conversation as a readable document (step 12): ``data/assistant/<id>/transcript.md``.

``turns.jsonl`` stays the source of truth; the transcript is made from it, as a whole, after every
finished turn, and replaces the old file in one step (a reader never sees half of it)::

    # Sound Spy conversation
    17 December 2026, 19:05 · answers: Qwen3.5 4B · speech recognition: Whisper small.en

    **You** (19:05:12):                     the question; "(19:05:40, typed)"
    **Assistant** (tool: web search):       the answer exactly as it was shown, with its [1] marks
    **Sources:**                            number, title, domain, full address; or: this computer

It contains what both sides said and nothing else: no audio, no file names, no internal ids, no
system details the answer did not mention. Recordings without a question ("didn't catch that") are
left out. ``first``: the number of the first turn, when the user chose "From now on".
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

TRANSCRIPT_FILE = "transcript.md"
TITLE = "Sound Spy conversation"

_SPECIAL = re.compile(r"([\\`*_{}\[\]<>#|~])")
_LINE_START = re.compile(r"^(\d*)([-+=.)])(?=\s|$)")


def plain(text: str) -> str:
    """Text that is no Markdown (a question, the title of a page), so that it stays as it is."""
    return _LINE_START.sub(r"\1\\\2", _SPECIAL.sub(r"\\\1", " ".join(text.split())))


def address(url: str) -> str | None:
    """A web address for a link; anything else (a script, a file) is no link."""
    if urlsplit(url).scheme not in ("http", "https"):
        return None
    return quote(url, safe="%/:=&?~#+!$,;'@()*[]")


def _time(turn: dict[str, Any]) -> datetime | None:
    try:
        return datetime.fromisoformat(str(turn.get("created")))
    except ValueError:
        return None


def _tool(answer: dict[str, Any]) -> str:
    used = (answer.get("route") or {}).get("used") or []
    names = [name for key, name in (("system", "system information"), ("search", "web search"))
             if key in used]
    return " and ".join(names) or "none"


def is_part(turn: dict[str, Any]) -> bool:
    """Whether a turn belongs in the transcript: a question that was understood."""
    return bool(turn.get("text")) and not turn.get("rejected") and not turn.get("error")


def _turn(turn: dict[str, Any]) -> list[str]:
    when, answer = _time(turn), turn.get("answer") or {}
    notes = ", ".join(([when.strftime("%H:%M:%S")] if when else [])
                      + (["typed"] if turn.get("input") == "text" else []))
    out = [f"**You** ({notes}):" if notes else "**You**:", plain(turn["text"])]
    text = (answer.get("text") or "").strip()
    stopped = answer.get("state") == "interrupted" or answer.get("interrupted")
    out.append(f"**Assistant** (tool: {_tool(answer)}):" if answer else "**Assistant**:")
    if text:
        out.append(text)
    if stopped:
        out.append("(interrupted)")
    elif not text:
        out.append("(no answer)")
    elif answer.get("cut_off"):
        out.append("(cut off: the answer became too long)")
    sources = []
    for source in answer.get("sources") or []:
        title = plain(source.get("title") or source.get("domain") or "page")
        url = address(source.get("url") or "")
        if url is None:
            continue  # this computer: below
        sources.append(f"{source['number']}. {title}, {plain(source.get('domain') or '')}: <{url}>")
    if sources:
        out += ["**Sources:**", "\n".join(sources)]
    if text and "system" in ((answer.get("route") or {}).get("used") or []):
        out.append("**Source:** this computer")
    return out


def render(session: dict[str, Any], turns: Iterable[dict[str, Any]], *, first: int = 1) -> str:
    """The whole transcript as Markdown. ``session``: ``session.json``."""
    chosen = [t for t in turns if is_part(t) and int(t.get("index", 0)) >= first]
    created = _time(chosen[0] if chosen else session) or _time(session)
    facts = [f"{created.day} {created:%B %Y, %H:%M}"] if created else []
    if session.get("llm_model"):
        facts.append(f"answers: {session['llm_model']}")
    if session.get("asr_model"):
        facts.append(f"speech recognition: Whisper {session['asr_model']}")
    out = [f"# {TITLE}", " · ".join(facts)]
    for turn in chosen:
        out += ["---", *_turn(turn)]
    if not chosen:
        out.append("(nothing has been asked yet)")
    return "\n\n".join(p for p in out if p) + "\n"


def write(folder: Path, text: str) -> Path:
    """Replace the transcript in one step."""
    path = Path(folder) / TRANSCRIPT_FILE
    part = path.with_name(TRANSCRIPT_FILE + ".part")
    part.write_text(text, encoding="utf-8", newline="\n")
    os.replace(part, path)
    return path


def load(folder: Path) -> str:
    """The stored transcript; made from the turns when there is none (it is then not stored)."""
    from soundspy.assistant.store import read_session, read_turns

    path = Path(folder) / TRANSCRIPT_FILE
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return render(read_session(folder), read_turns(folder))
