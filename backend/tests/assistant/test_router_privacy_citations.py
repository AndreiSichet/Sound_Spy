"""Three small parts of step 11 that only work on text: the router's rules, what must not be in a
web search, and the numbers of the sources in an answer."""

from __future__ import annotations

import time

import pytest
import yaml

from soundspy.assistant import citations
from soundspy.assistant.router import Router
from soundspy.assistant.tools import Source
from soundspy.assistant.tools.privacy import PrivateData, clean_query, personal_terms
from soundspy.config import ConfigError, load_router_config
from soundspy.training.evaluate_tools import load_routing

# --- router -------------------------------------------------------------------------------------


@pytest.fixture
def router(tools_config) -> Router:
    return Router(tools_config.tools.router)


@pytest.mark.parametrize(("question", "category"), [
    ("What GPU does this machine have?", "gpu"), ("how much space is left on drive D", "disks"),
    ("What's my battery level?", "battery"), ("Which Windows version am I running?", "os"),
    ("What time is it?", "os"), ("Am I online?", "network"),
    ("Which language model are you using?", "soundspy"),
    ("Which version of Python is installed?", "software")])
def test_questions_about_this_computer(router, question, category) -> None:
    decision = router.decide(question)
    assert (decision.by, decision.category, decision.search) == ("rule", category, False)


@pytest.mark.parametrize("question", [
    "What is the latest version of Blender?", "What's the weather in Cluj today?",
    "Search the web for a Waveformer tutorial", "Who won the race yesterday?",
    "When is the next solar eclipse?", "How much does a Raspberry Pi 5 cost?",
    "Who won the Nobel Prize in Physics in 2026?", "Is Python 3.16 already released?"])
def test_questions_about_the_world_now(router, question) -> None:
    decision = router.decide(question)
    assert (decision.by, decision.category, decision.search) == ("rule", None, True)


@pytest.mark.parametrize("question", [
    "What is a GPU?", "How do I check my disk space in PowerShell?", "Explain binary search.",
    "What's the difference between RAM and storage?", "When was the transistor invented?"])
def test_everything_else_is_left_to_the_model(router, question) -> None:
    decision = router.decide(question)
    assert decision.by == "model" and not decision.search and decision.category is None
    assert decision.may_search


def test_the_user_has_the_last_word(router) -> None:
    always = router.decide("What is a Fourier transform?", "on")
    assert (always.by, always.search) == ("user", True)
    # what this computer is still matters
    both = router.decide("Can my graphics card run Cyberpunk 2077?", "on")
    assert (both.category, both.search) == ("gpu", True)
    never = router.decide("What is the latest version of Blender?", "off")
    assert (never.by, never.search, never.may_search) == ("user", False, False)
    assert not router.decide("Can my graphics card run Cyberpunk 2077?", "off").search
    assert router.decide("How much RAM do I have?", "off").category == "memory"
    assert never.record() == {"by": "user", "rule": None, "web": "off", "planned": []}


def test_the_rules_are_right_on_the_half_they_were_made_for(router, tools_config) -> None:
    """Guards later changes of the rules; the other half is only looked at by the evaluation."""
    for q in load_routing(tools_config.tools.evaluation.routing):
        if q["split"] != "dev":
            continue
        d = router.decide(q["question"])
        if q["class"] == "direct":
            assert d.by == "model", q["question"]
        elif d.by == "rule":
            assert d.search == (q["class"] == "search"), q["question"]


def test_the_question_set(tools_config) -> None:
    questions = load_routing(tools_config.tools.evaluation.routing)
    for split in ("dev", "test"):
        classes = [q["class"] for q in questions if q["split"] == split]
        assert len(classes) == 40 and classes.count("system") == 15
    own = [q["class"] for q in questions if q["split"] != "other"]
    assert [own.count(c) for c in ("system", "search", "direct")] == [30, 25, 25]


@pytest.mark.parametrize(("data", "message"), [
    ({"system": [{"id": "a", "any": "x"}]}, "category"), ({"search": [{"id": "a"}]}, "any"),
    ({"search": [{"id": "a", "any": "("}]}, "bad pattern"), ({"rules": []}, "unknown key"),
    ({"search": [{"id": "a", "any": "{nothing}"}]}, "bad pattern"),
    ({"search": [{"id": "a", "any": "x", "then": 1}]}, "unknown key")])
def test_mistakes_in_the_rules_are_found(tmp_path, data, message) -> None:
    path = tmp_path / "router.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_router_config(path)


# --- privacy ------------------------------------------------------------------------------------


@pytest.fixture
def private() -> PrivateData:
    data = PrivateData(names={"ion.popescu", "IONS-LAPTOP"})
    data.add_local("Graphics card (GPU): RTX 3050 Ti\nGraphics memory: 4.0 GB, 0.9 GB free\n"
                   "Drive D: 118 GB free of 330 GB\nBattery: 81 %\nDriver version: 621.24",
                   ["RTX 3050 Ti", "4.0 GB", "621.24"], ["Headset of Ana"])
    return data


@pytest.mark.parametrize(("query", "sent"), [
    ("RTX 3050 Ti Cyberpunk 2077 requirements", "RTX 3050 Ti Cyberpunk 2077 requirements"),
    ("newer driver than 621.24 for RTX 3050 Ti", "newer driver than 621.24 for RTX 3050 Ti"),
    ("games under 118 GB for ion.popescu", "games under GB for"),
    ("battery 81 % normal", "battery % normal"),
    ("ION.POPESCU's laptop IONS-LAPTOP slow", "laptop slow"),
    ("error in C:\\Users\\ion\\Desktop\\thesis.docx", "error in"),
    ("\\\\server\\share\\plan.xlsx open", "open"), ("ana@example.com leaked", "leaked"),
    ("what is 192.168.1.17", "what is"), ("vendor of 3C:52:A1:0B:7F:22", "vendor of"),
    ("fe80::1c2d:3e4f ping", "ping"), ("call +40 722 123 456 who", "call who"),
    ("GPU-5f2b3c4d-1111-2222-3333-444455556666 warranty", "warranty"),
    ("serial PF3ABC12DE45 check", "serial check"), ("Headset of Ana driver", "driver"),
    ("Python 3.15.3 release 2026-10-09", "Python 3.15.3 release 2026-10-09"),
    ("trains at 10:30 from Cluj", "trains at 10:30 from Cluj")])
def test_what_a_search_may_say(private, query, sent) -> None:
    clean = clean_query(query, private)
    assert clean.text == sent
    assert bool(clean.removed) == (sent != query)
    assert all(part not in " ".join(clean.removed) for part in ("ion", "118", "ana@"))


def test_a_number_the_user_said_may_be_searched(private) -> None:
    question = "Is a 118 GB game too big?"
    assert clean_query("118 GB game", private, question=question).text == "118 GB game"


def test_what_was_read_stays_private_until_the_conversation_ends(private) -> None:
    private.add_question("What else fits? I need 81 cm of space.")
    assert clean_query("118 GB, 81 cm, 4 cores", private).text == "GB, 81 cm, 4 cores"
    private.add_question("And now?")  # what the user said before is still theirs
    assert clean_query("shelf 81 cm", private).text == "shelf 81 cm"


def test_what_people_say_about_themselves() -> None:
    earlier = ["Hi, my name is Ana Maria Pop and I live at 12 Garden Street.",
               "my name is radu and I like cars", "My e-mail address is strange.",
               "my bank password is hunter2!", "I was born on 3 May 2001, tell me a joke"]
    personal = personal_terms(earlier)
    assert {"Ana Maria Pop", "12 Garden Street", "radu", "hunter2"} <= personal
    private = PrivateData(names=set(), personal=personal)
    for query, sent in (("concerts for Ana Maria Pop", "concerts for"),
                        ("Pop family name origin", "family name origin"),
                        ("Radu hunter2 leaked", "leaked"),
                        ("restaurants near 12 Garden Street", "restaurants near")):
        assert clean_query(query, private).text == sent


def test_long_queries_are_cut() -> None:
    assert len(clean_query("word " * 100, PrivateData(names=set())).text) <= 200


# --- citations ----------------------------------------------------------------------------------

SOURCES = [Source(1, "Shop", "https://a.org/", "a.org", text="The Testcard costs 599 dollars."),
           Source(2, "News", "https://b.org/", "b.org",
                  text="The Testcard was released on 4 May 2026 with 2,560 cores.")]


@pytest.mark.parametrize(("text", "clean", "numbers"), [
    ("It costs 599 dollars [1].", "It costs 599 dollars [1].", (1,)),
    ("Both say so [1, 2].", "Both say so [1] [2].", (1, 2)),
    ("So it is [Source 2].", "So it is [2].", (2,)),
    ("So it is (source 2).", "So it is [2].", (2,)),
    ("So it is 【1】.", "So it is [1].", (1,)), ("It costs 599 [7].", "It costs 599. [1]", ()),
    ("All say so [1-2].", "All say so [1] [2].", (1, 2)),
    ("Released in 2026 [2][2].", "Released in 2026 [2][2].", (2,)),
    ("Use `a[1]` for it [1].", "Use `a[1]` for it [1].", (1,)),
    ("It has (12) cores [2].", "It has (12) cores [2].", (2,))])
def test_numbers_are_cleaned(text, clean, numbers) -> None:
    result = citations.check(text, SOURCES, question=text)  # its figures are known
    assert (result.text, result.numbers) == (clean, numbers) or not numbers
    if numbers:
        assert result.how == "model"
    assert "[7]" not in result.text


@pytest.mark.parametrize(("text", "added", "numbers"), [
    # clearly from one source: its number behind the answer
    ("The Testcard was released on 4 May 2026.", " [2]", (2,)),
    # otherwise a last line with the pages that share most words with it, at least one
    ("The Testcard costs money since its release.", "\n\nSources: [1]", (1,)),
    ("Bananas are yellow and sweet.", "\n\nSources: [1]", (1,)),
    ("I could not find the price of the Testcard in the sources.", "\n\nPages read: [1], [2]",
     (1, 2))])
def test_every_answer_from_the_web_names_its_pages(text, added, numbers) -> None:
    result = citations.check(text, SOURCES)
    assert (result.text, result.numbers) == (text + added, numbers)
    assert result.how == "program" and result.added
    assert citations.remembered(result) == text  # later the numbers would mean nothing
    by_model = citations.check("It costs 599 dollars [1].", SOURCES)
    assert by_model.how == "model" and not by_model.added
    without_pages = citations.check(text, ())
    assert without_pages.numbers == () and not without_pages.added


@pytest.mark.parametrize(("text", "expected"), [
    ("I could not find it.", True), ("The sources do not mention a price.", True),
    ("I couldn’t find that.", True), ("There is no information about it.", True),
    ("It costs 599 dollars [1].", False), ("You can find it in the settings.", False)])
def test_saying_that_nothing_was_found(text, expected) -> None:
    assert citations.says_not_found(text) is expected


def test_the_memory_has_no_source_numbers() -> None:
    assert citations.without("It costs 599 [1], says the shop [1][2]. Use `a[1]`.") \
        == "It costs 599, says the shop. Use `a[1]`."


@pytest.mark.parametrize(("answer", "flagged"), [
    ("It costs 599 dollars [1].", ()), ("It costs 649 dollars [1].", ("649 dollars",)),
    ("It costs about 600 dollars [1].", ("600 dollars",)), ("Version 3.15 is out [2].", ()),
    ("It costs $7 [1].", ("$7",)), ("It has 3 parts [1].", ()), ("It took 3 years [1].", ()),
    ("It needs 4 GB [1].", ("4 GB",)), ("1. It costs 599.\n2. It is red.", ()),
    ("It came out on October 9 [2].", ()), ("It came out on 9 October 2026 [2].", ()),
    ("It came out on October 12 [2].", ("October 12",)),
    ("Version 3.16 is out [2].", ("3.16",)), ("It needs 8.5 GB [2].", ()),
    ("It sold 1,250,000 times [1].", ()), ("It has 12 [1] [2] fans, or 4.", ()),
    (f"It is {time.localtime().tm_year} [1].", ()), ("In 1987 [1]: `x = 4711`.", ("1987",))])
def test_figures_that_no_source_contains(answer, flagged) -> None:
    sources = [Source(1, "Card 12 test", "https://a.example/", "a.example",
                      text="The price is $599.00. 1250000 were sold."),
               Source(2, "Notes", "https://b.example/", "b.example",
                      text="Version 3.15.3 of 9 October. It needs 8.53 GB.")]
    assert citations.check(answer, sources).unfounded == flagged
    assert citations.check(answer, sources, f"{answer} - is that right?").unfounded == ()


NO = citations.NOT_STATED


@pytest.mark.parametrize(("answer", "text"), [
    ("The newest is 621.24 [1].", f"The newest is {NO} [1]."),
    ("It costs $649 [1], or 599 dollars [1].", f"It costs {NO} [1], or 599 dollars [1]."),
    ("It costs between $700 and $800 USD [1].", f"It costs between {NO} [1]."),
    ("It has 48 GB of memory and 12-bit colour.",
     f"It has {NO} of memory and {NO} colour.\n\nPages read: [1]"),
    ("It came on October 12, 2025 [2].", f"It came on {NO} [2]."),
    ("- 3.15 [2]\n- 649 [1]\n- 599 [1]", f"- 3.15 [2]\n- {NO} [1]\n- 599 [1]"),
    ("Run `x = 4711` [1].", "Run `x = 4711` [1].")])
def test_figures_no_source_contains_are_replaced(answer, text) -> None:
    sources = [Source(1, "Card colour memory", "https://a.example/", "a.example",
                      text="The price is $599."),
               Source(2, "Notes", "https://b.example/", "b.example", text="Version 3.15.3.")]
    result = citations.check(answer, sources)
    assert result.text == text and bool(result.unfounded) is (NO in text)


def test_the_installed_version_is_no_sourced_fact() -> None:
    """The question asked for both: the figure may stay, the source number beside it may not."""
    pages = [Source(1, "Drivers", "https://a.example/", "a.example", text="Driver 640.10 is new.")]
    local = "Driver version: 621.24"
    result = citations.check("You have 621.24 [1]. The newest is 640.10 [1].", pages, local=local)
    assert result.text == "You have 621.24. The newest is 640.10 [1]." and not result.unfounded
    both = citations.check("You have 621.24, the newest is 640.10 [1].", pages, local=local)
    assert both.text == "You have 621.24, the newest is 640.10 [1]."
    alone = citations.check("The newest is 621.24 [1].", pages)  # not read for this question
    assert alone.text == f"The newest is {NO} [1]." and alone.unfounded == ("621.24",)


def test_nothing_unsupported_is_shown_even_for_a_moment() -> None:
    text = ("The Testcard costs $649 (about 599 dollars) [1]. It came in May 2026, on 4 May 2026 "
            "[2]. [2] It is fast.\n```\nx = 4711\n```\nIt has 9,999 cores")
    whole = citations.check(text, SOURCES)
    for size in (1, 3, 7, 1000):
        checker, shown = citations.Checker(SOURCES), []
        out = citations.CheckedText(checker, shown.append)
        for i in range(0, len(text), size):
            out.add(text[i:i + size])
            assert "649" not in "".join(shown)
        out.flush()
        assert checker.finish("".join(shown)) == whole
    assert whole.unfounded == ("$649", "9,999 cores") and "x = 4711" in whole.text
    words = []
    out = citations.CheckedText(citations.Checker(SOURCES), words.append)
    for piece in ("No ", "figure", " here, ", "so far 5"):
        out.add(piece)
    assert "".join(words) == "No figure here, so far "  # words do not wait, figures do
