"""From the written answer to what is said (step 12): cutting an answer into pieces while it
arrives, and turning Markdown, numbers and units into words. No voice is needed."""

from __future__ import annotations

import pytest

from soundspy.tts.normalize import cardinal, ordinal, spoken, year
from soundspy.tts.sentences import DETAILS, SentenceStream


def _pieces(text: str, size: int = 4, **limits) -> list[str]:
    """The pieces of a text that arrives in portions of ``size`` characters."""
    stream = SentenceStream(**limits)
    out = []
    for i in range(0, len(text), size):
        out += stream.add(text[i:i + size])
    return [p.text for p in (*out, *stream.finish())]


# --- pieces -------------------------------------------------------------------------------------


def test_a_sentence_is_given_out_as_soon_as_the_next_one_begins() -> None:
    stream = SentenceStream()
    assert stream.add("RAM is fast.") == []  # perhaps "3.15" or "e.g." follows
    (first,) = stream.add(" S")
    assert first.text == "RAM is fast." and first.ends
    assert stream.add("torage is slow") == []
    (last,) = stream.finish()
    assert last.text == "Storage is slow" and last.ends
    assert stream.finish() == []


@pytest.mark.parametrize("size", [1, 3, 7, 1000])
def test_the_portions_in_which_the_text_arrives_do_not_matter(size) -> None:
    text = ("Version 3.15 is out [1]. [2] See e.g. the docs of Dr. Smith. It costs $3.50!\n\n"
            "- First point\n- Second point\n\nDone.")
    assert _pieces(text, size, first_chars=200) == [
        "Version 3.15 is out [1]. [2]", "See e.g. the docs of Dr. Smith.", "It costs $3.50!",
        "- First point", "- Second point", "Done."]


def test_a_long_sentence_is_cut_where_a_speaker_would_breathe() -> None:
    text = ("RAM is temporary memory that holds what the computer is working on right now, while "
            "storage keeps your files permanently, even when the power is off.")
    stream = SentenceStream(first_chars=40, max_chars=200)
    early = [p for i in range(0, len(text), 5) for p in stream.add(text[i:i + 5])]
    pieces = [*early, *stream.finish()]
    assert early and len(early[0].text) <= 45  # speaking starts before the sentence is complete
    assert not early[0].ends and pieces[-1].ends
    assert " ".join(p.text for p in pieces) == text  # nothing lost, nothing twice
    assert all(len(p.text) >= 12 for p in pieces)


def test_the_first_piece_is_short_when_spoken() -> None:
    """"117 GB" is written in six characters and takes two seconds to say."""
    assert _pieces("There are 117 GB of free space left on drive D.") == [
        "There are 117 GB", "of free space left on drive D."]
    assert _pieces("The capital of Australia is Canberra.") == [
        "The capital of Australia is Canberra."]  # short enough as it is
    name = "This laptop is running a 12th Gen Intel Core i5-12450H processor with 8 cores."
    first, *rest = _pieces(name)
    assert first == "This laptop is running a 12th Gen"  # a long name: between two words
    assert " ".join([first, *rest]) == name


def test_no_cut_between_brackets_or_in_a_command() -> None:
    text = ("You can read all about it in [the long and detailed guide of the project]"
            "(https://example.org/a) or run `git commit --amend -m 'a new text for it'` there.")
    pieces = _pieces(text, 5)
    assert " ".join(pieces) == text and len(pieces) > 1
    for p in pieces:
        assert p.count("[") == p.count("]") and p.count("(") == p.count(")")
        assert p.count("`") % 2 == 0


def test_a_text_without_any_comma_is_cut_between_words() -> None:
    text = "word " * 200
    pieces = _pieces(text, max_chars=100)
    assert " ".join(pieces).split() == text.split()
    assert max(map(len, pieces)) <= 200


def test_code_and_tables_are_announced_once_and_never_read_out() -> None:
    text = ("Do this:\n\n```python\nprint('secret words')\n```\n\nor look here.\n\n"
            "| a | b |\n|---|---|\n| 1 | 2 |\n\nBye.")
    assert _pieces(text, 3) == ["Do this:", DETAILS, "or look here.", "Bye."]
    assert "screen" in DETAILS


def test_the_list_of_sources_is_not_read_out() -> None:
    assert _pieces("It rains [1].\n\nSources: [1], [3]") == ["It rains [1]."]
    assert _pieces("It rains.\n\nPages read: [1]") == ["It rains."]
    assert _pieces("Sources of energy are the sun and wind.") == [
        "Sources of energy are the sun and wind."]


# --- words --------------------------------------------------------------------------------------


@pytest.mark.parametrize("written, said", [
    # Markdown, source numbers, addresses
    ("**Bold** and *italic* [1][2].", "Bold and italic."),
    ("### A headline", "A headline"),
    ("- [ ] **RAM**: fast", "RAM: fast"),
    ("See [the docs](https://docs.python.org/3/).", "See the docs."),
    ("See https://python.org/x?y=1 now.", "See the link on screen now."),
    ("Run `git status`.", "Run git status."),
    ("Run `Get-ChildItem | Sort-Object { $_.Length }`.", "Run the command on screen."),
    # units
    ("16 GB", "sixteen gigabytes"),
    ("16GB", "sixteen gigabytes"),
    ("1 GB", "one gigabyte"),
    ("4.4 GHz", "four point four gigahertz"),
    ("99.5%", "ninety-nine point five percent"),
    ("20 °C", "twenty degrees Celsius"),
    ("-7 °C", "minus seven degrees Celsius"),
    ("25 GB/s", "twenty-five gigabytes per second"),
    ("a 64-bit CPU", "a sixty-four-bit CPU"),
    ("4 GB of VRAM", "four gigabytes of V RAM"),
    # numbers
    ("2560 cores", "two thousand five hundred sixty cores"),
    ("2,560", "two thousand five hundred sixty"),
    ("Python 3.15.3", "Python three point fifteen point three"),
    ("Python 3.15", "Python three point fifteen"),
    ("pi is 3.15", "pi is three point one five"),
    ("RTX 3050 Ti", "RTX thirty fifty Ti"),
    ("a Core i5-12450H", "a Core i five twelve four fifty H"),
    ("a Ryzen 9 7950X3D", "a Ryzen nine seventy-nine fifty X three D"),
    ("3 × 10^8 m", "three times ten to the power of eight m"),
    ("in 2026", "in twenty twenty-six"),
    ("on October 9, 2026", "on October ninth, twenty twenty-six"),
    ("on 2026-10-09", "on October ninth, twenty twenty-six"),
    ("at 10:30", "at ten thirty"),
    ("3-5 GB", "three to five gigabytes"),
    ("$385", "three hundred eighty-five dollars"),
    ("$1,299.99", "one thousand two hundred ninety-nine dollars and ninety-nine cents"),
    ("$1.5 million", "one point five million dollars"),
    ("1st place", "first place"),
    # abbreviations
    ("e.g. this", "for example this"),
    ("C++ and C#", "C plus plus and C"),
    ("It costs (the sources don't state this).", "It costs, the sources don't state this."),
])
def test_what_is_said(written, said) -> None:
    assert spoken(written).lower() == said.lower()


@pytest.mark.parametrize("nothing", ["", "---", "🙂", "[1]", "***"])
def test_what_cannot_be_said_is_left_out(nothing) -> None:
    assert spoken(nothing) == ""


def test_numbers_as_words() -> None:
    assert cardinal(0) == "zero" and cardinal(1_000_000) == "one million"
    assert [ordinal(n) for n in (1, 2, 3, 12, 20, 21, 100)] == [
        "first", "second", "third", "twelfth", "twentieth", "twenty-first", "one hundredth"]
    assert [year(y) for y in (1999, 2000, 2007, 2026, 1900, 1905)] == [
        "nineteen ninety-nine", "two thousand", "two thousand seven", "twenty twenty-six",
        "nineteen hundred", "nineteen oh five"]


def test_no_sign_reaches_the_voice() -> None:
    """Whatever an answer contains, only letters and the marks of a pause are left."""
    text = ("**a** `b|c` ~3 × 10^8 m/s = ±5 € • “x” <b>y</b> [z](javascript:1) {1} \\n # 7 "
            "→ ≈ 5 ≤ 6 … 100% & @home C:\\Users\\x_y 1/2 😀")
    assert not set("*`|~×^=•“”<>[]{}\\#→≈≤%&@_/😀€") & set(spoken(text))
    assert not any(c.isdigit() for c in spoken(text))
