"""Transcript mode (step 12): the readable record made from stored turns, where it begins, how it
is replaced, and the PDF (read back with a small reader of its own)."""

from __future__ import annotations

import re
import time
import zlib

import pytest

from soundspy.assistant import transcript
from soundspy.assistant.session import AssistantSession
from soundspy.assistant.store import SessionStore, delete_session, read_turn, read_turns

SESSION = {"id": "20261217-190500-ab12", "created": "2026-12-17T19:05:00+02:00",
           "asr_model": "small.en", "llm_model": "Testmodel 4B"}


def _turn(index: int, text: str, answer: dict | None = None, **changes) -> dict:
    return {"id": f"{SESSION['id']}-t{index:03d}", "session_id": SESSION["id"], "index": index,
            "created": f"2026-12-17T19:05:{index:02d}+02:00", "input": "speech", "text": text,
            "rejected": None, "error": None, "audio": {"enhanced": "turn_001_enhanced.wav"},
            "answer": answer, **changes}


def _answer(text: str, used: tuple = (), **changes) -> dict:
    return {"text": text, "state": "done", "interrupted": False, "sources": [],
            "route": {"used": list(used)}, **changes}


THIS_COMPUTER = {"number": 1, "title": "This computer", "url": "", "domain": "", "cited": False}
PAGES = [{"number": 1, "title": "Python [Docs] *new*", "url": "https://docs.python.org/3/?a=1&b=2",
          "domain": "docs.python.org", "cited": True},
         {"number": 2, "title": "Știri", "url": "https://ro.example.org/știri (1)",
          "domain": "ro.example.org", "cited": False}]
TURNS = [
    _turn(1, "What GPU does this machine have?", _answer(
        "An **RTX 3050 Ti**.", ("system",), sources=[THIS_COMPUTER],
        tool_calls=[{"result": "secret: 37 processes"}])),
    _turn(2, "", rejected="empty"),
    _turn(3, "What is the latest Python?", _answer(
        "It is 3.15.3 [1], released on (the sources don't state this).", ("search",),
        sources=PAGES, unfounded=["5 May"]), input="text"),
    _turn(4, "Tell me a story", _answer("Once upon", state="interrupted", interrupted=True)),
    _turn(5, "And then?", None),
]


# --- the text -----------------------------------------------------------------------------------


def test_the_whole_transcript() -> None:
    text = transcript.render(SESSION, TURNS)
    assert text == """# Sound Spy conversation

17 December 2026, 19:05 · answers: Testmodel 4B · speech recognition: Whisper small.en

---

**You** (19:05:01):

What GPU does this machine have?

**Assistant** (tool: system information):

An **RTX 3050 Ti**.

**Source:** this computer

---

**You** (19:05:03, typed):

What is the latest Python?

**Assistant** (tool: web search):

It is 3.15.3 [1], released on (the sources don't state this).

**Sources:**

1. Python \\[Docs\\] \\*new\\*, docs.python.org: <https://docs.python.org/3/?a=1&b=2>
2. Știri, ro.example.org: <https://ro.example.org/%C8%99tiri%20(1)>

---

**You** (19:05:04):

Tell me a story

**Assistant** (tool: none):

Once upon

(interrupted)

---

**You** (19:05:05):

And then?

**Assistant**:

(no answer)
"""


def test_nothing_internal_is_in_it() -> None:
    text = transcript.render(SESSION, TURNS)
    for hidden in (".wav", SESSION["id"], "secret", "processes", "5 May", "t001"):
        assert hidden not in text


def test_from_now_on() -> None:
    text = transcript.render(SESSION, TURNS, first=3)
    assert "What GPU" not in text and "latest Python" in text and "a story" in text
    assert "17 December 2026, 19:05" in text
    assert "(nothing has been asked yet)" in transcript.render(SESSION, TURNS, first=9)


@pytest.mark.parametrize("text", ["# no headline", "- no list", "1. no list", "a * b * c",
                                  "<b>x</b>", "[a](javascript:b)", "| no | table |", "> no quote",
                                  "2) what", "12. May 3.5 - x", "+ plus", "= what"])
def test_a_question_stays_as_it_was_asked(text) -> None:
    from soundspy.assistant.pdf import to_html

    html = to_html(transcript.plain(text))
    shown = re.sub(r"<[^>]+>", "", html)
    for code, sign in (("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'), ("&amp;", "&")):
        shown = shown.replace(code, sign)
    assert shown.strip() == text
    assert not re.search(r"<(h1|li|em|b|a|table|blockquote)\b", html)


@pytest.mark.parametrize("url", ["", "javascript:alert(1)", "file:///C:/secret",
                                 "data:text/html,x"])
def test_only_web_addresses_become_links(url) -> None:
    assert transcript.address(url) is None


def test_the_file_is_replaced_in_one_step(tmp_path, monkeypatch) -> None:
    path = transcript.write(tmp_path, "first\n")
    assert path.read_text("utf-8") == "first\n"
    replaced = []
    real = transcript.os.replace
    monkeypatch.setattr(transcript.os, "replace", lambda a, b: (
        replaced.append((path.read_text("utf-8"), a.read_text("utf-8"))), real(a, b)))
    transcript.write(tmp_path, "second ș\n")
    assert replaced == [("first\n", "second ș\n")]  # until then the old one is whole
    assert path.read_text("utf-8") == "second ș\n"
    assert [p.name for p in tmp_path.iterdir()] == ["transcript.md"]


# --- in a session -------------------------------------------------------------------------------


def _wait(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return bool(condition())


@pytest.fixture
def talk(config, stub_asr, fake_ollama, tmp_path, no_leaked_threads):
    """``(session, ask, file)``: ``ask`` returns when the answer is stored."""
    from soundspy.core.events import AnswerDoneEvent
    from soundspy.llm.ollama import OllamaClient

    events: list = []
    cfg = fake_ollama.use(config)
    session = AssistantSession(cfg, events.append, root=tmp_path)
    session.open(stub_asr, OllamaClient(cfg.llm))
    fake_ollama.default = "An answer."

    def ask(text: str) -> None:
        before = sum(isinstance(e, AnswerDoneEvent) for e in events)
        session.ask(text)
        assert _wait(lambda: sum(isinstance(e, AnswerDoneEvent) for e in events) > before)

    yield session, ask, lambda: tmp_path / session.session_id / "transcript.md"
    session.close()


def test_off_means_no_file(talk) -> None:
    session, ask, file = talk
    ask("First question")
    assert not file().exists() and session.status()["transcript"] == {"enabled": False, "first": 1}


@pytest.mark.parametrize("earlier", [True, False])
def test_switched_on_in_the_middle(talk, earlier) -> None:
    session, ask, file = talk
    ask("First question")
    ask("Second question")
    session.set_transcript(True, include_earlier=earlier)
    assert file().exists() is earlier  # with them there is something to write at once
    ask("Third question")
    assert _wait(lambda: file().exists() and "Third question" in file().read_text("utf-8"))
    text = file().read_text("utf-8")
    assert ("First question" in text) is earlier and text.count("An answer.") == (3 if earlier
                                                                                  else 1)
    assert session.status()["transcript"] == {"enabled": True, "first": 1 if earlier else 3}
    session.set_transcript(False)
    ask("Fourth question")
    assert "Fourth" not in file().read_text("utf-8")  # it stays as it was


def test_the_next_conversation_is_written_down_too(talk) -> None:
    session, ask, file = talk
    session.set_transcript(True)
    ask("First question")
    old = file()
    session.new_conversation()
    ask("Second question")
    assert file() != old and "First" not in file().read_text("utf-8")
    assert _wait(lambda: "An answer." in file().read_text("utf-8"))


def test_the_turns_stay_the_truth(talk, tmp_path) -> None:
    """A transcript can always be made again, also when the mode was never on."""
    session, ask, file = talk
    ask("First question")
    made = transcript.load(file().parent)
    assert "First question" in made and "An answer." in made
    assert not file().exists()  # only made for the download
    session.set_transcript(True)
    assert transcript.load(file().parent) == file().read_text("utf-8")


# --- the PDF ------------------------------------------------------------------------------------


def _read_pdf(content: bytes) -> tuple[str, list[str], int]:
    """Text, link addresses and number of pages of a PDF that fpdf2 wrote: every text is shown
    with two-byte glyph numbers, and each font has a table (``ToUnicode``) from those to letters."""
    streams = []
    for head in re.finditer(rb"/Length (\d+)[^>]*>>\s*stream\r?\n", content):
        data = content[head.end():head.end() + int(head.group(1))]
        streams.append(zlib.decompress(data) if b"FlateDecode" in head.group(0)
                       or data[:1] == b"x" else data)
    letters: dict[str, str] = {}
    for data in (s.decode("latin-1") for s in streams if b"beginbf" in s):
        for code, letter in re.findall(r"<([0-9A-Fa-f]{4})>\s*<([0-9A-Fa-f]{4,})>\s*\n", data):
            letters.setdefault(code.upper(), bytes.fromhex(letter).decode("utf-16-be"))
    links = [m.decode("latin-1") for m in re.findall(rb"/URI \((.*?)(?<!\\)\)", content)]
    return "".join(letters.values()), links, len(re.findall(rb"/Type /Page\b", content))


def test_the_pdf_has_the_text_and_working_links() -> None:
    from soundspy.assistant.pdf import make_pdf

    content = make_pdf(transcript.render(SESSION, TURNS))
    assert content.startswith(b"%PDF-") and content.rstrip().endswith(b"%%EOF")
    letters, links, pages = _read_pdf(content)
    assert pages == 1
    assert "https://docs.python.org/3/?a=1&b=2" in links
    assert set("WhatGPUȘș19:05·") - set(letters) <= {"ș"}  # the letters are in the file's fonts
    assert b"/Title" in content


def test_a_name_never_stands_alone_at_the_end_of_a_page(monkeypatch) -> None:
    import fpdf

    from soundspy.assistant import pdf

    written, write = [], fpdf.FPDF.write_html

    def record(document, html, **kwargs):
        written.append((document.page_no(), document.get_y(), html))
        write(document, html, **kwargs)

    monkeypatch.setattr(fpdf.FPDF, "write_html", record)
    turns = [_turn(i, "A question", _answer("word " * 17 * i)) for i in range(1, 25)]
    pdf.make_pdf(transcript.render(SESSION, turns))
    assert sum("<strong>Assistant" in html for _, _, html in written) == 24 and written[-1][0] > 2
    assert max(y for _, y, _ in written) <= 297 - 20 - pdf.KEEP_MM


def test_long_code_tables_and_other_scripts_do_not_break_it() -> None:
    from soundspy.assistant.pdf import make_pdf

    code = "```python\n" + "x = 'a very long line of code' * 1000  # " + "y" * 300 + "\n```"
    table = "| a | b |\n|---|---|\n" + "| one | two |\n" * 60
    answer = f"{code}\n\n{table}\n\n你好 Привет 🙂 <script>alert(1)</script> ![x](https://e.org/x.png)"
    content = make_pdf(transcript.render(SESSION, [_turn(1, "Show me", _answer(answer))]))
    _, links, pages = _read_pdf(content)
    assert pages >= 2 and links == ["https://e.org/x.png"]  # the picture is not fetched ...
    # ... and the script is only text
    assert b"/JavaScript" not in content and b"/Subtype /Image" not in content


# --- stored sessions ----------------------------------------------------------------------------


def test_deleting_takes_one_folder_and_nothing_else(tmp_path) -> None:
    stores = []
    for text in ("one", "two"):
        store = SessionStore(tmp_path)
        turn, index = store.next_turn()
        store.append({"id": turn, "session_id": store.session_id, "index": index, "text": text})
        stores.append((store, turn))
    (first, turn), (second, other) = stores
    assert read_turn(tmp_path, turn)["text"] == "one"
    for wrong in ("", ".", "..", "../x", "20200101-000000-dead", first.session_id + "/.."):
        assert not delete_session(tmp_path, wrong)
    assert delete_session(tmp_path, first.session_id)
    assert [p.name for p in tmp_path.iterdir()] == [second.session_id]
    assert read_turn(tmp_path, turn) is None and read_turn(tmp_path, other)["text"] == "two"
    assert not delete_session(tmp_path, first.session_id)


def test_a_file_in_use_keeps_the_whole_conversation(tmp_path) -> None:
    import os

    store = SessionStore(tmp_path)
    turn, index = store.next_turn()
    store.append({"id": turn, "session_id": store.session_id, "index": index, "text": "one"})
    if os.name != "nt":
        pytest.skip("only Windows refuses this")
    with (store.folder / "turns.jsonl").open("rb"), pytest.raises(OSError):
        delete_session(tmp_path, store.session_id)
    assert len(read_turns(store.folder)) == 1
