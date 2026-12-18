"""``web_search`` (step 11) against a small internet on this computer: downloading with limits,
search services and their refusals, reading, choosing passages, the cache."""

from __future__ import annotations

import gzip
import json
import sys
import threading
import time
from datetime import datetime

import pytest

from soundspy.assistant.tools import ToolContext, ToolRegistry, reading
from soundspy.assistant.tools.cache import DiskCache
from soundspy.assistant.tools.fetch import (
    BLOCKED_ADDRESS,
    FAILED,
    HTML,
    LIMIT,
    OFFLINE,
    REFUSED,
    TIMEOUT,
    WRONG_TYPE,
    WebClient,
    WebError,
)
from soundspy.assistant.tools.providers import Firecrawl, Wikipedia
from soundspy.assistant.tools.web import (
    NOT_COVERED_TEXT,
    make_client,
    make_providers,
    without_guesses,
)
from soundspy.engine import cpu
from soundspy.llm.base import ToolCall

CLOSED = "http://127.0.0.1:9"  # nothing listens there


def _get(client: WebClient, url: str, **kw):
    options = {"timeout_s": 2.0, "max_bytes": 100_000, "types": HTML} | kw
    return client.request("GET", url, **options)


def _code(client: WebClient, url: str, **kw) -> str:
    with pytest.raises(WebError) as error:
        _get(client, url, **kw)
    return error.value.code


@pytest.fixture
def client() -> WebClient:
    return WebClient("TestProgram/1.0", allow_private=True)


# --- downloading --------------------------------------------------------------------------------


def test_a_page_and_what_is_sent(web, client) -> None:
    web.pages["/a b?q=ü"] = web.Page("x")  # never matched: the address is encoded
    web.add("/page", "Hello.")
    page = _get(client, f"{web.url}/page")
    assert b"Hello." in page.body and page.content_type == "text/html" and not page.cut
    headers = web.requests[0][2]
    assert headers["User-Agent"] == "TestProgram/1.0"
    assert not {"Cookie", "Referer", "From", "Authorization"} & set(headers)


def test_packed_pages_count_unpacked(web, client) -> None:
    web.pages["/zip"] = web.Page(gzip.compress(b"<p>" + b"a" * 500_000), headers={
        "Content-Encoding": "gzip"})
    page = _get(client, f"{web.url}/zip")
    assert page.cut and len(page.body) == 100_000


def test_big_pages_are_cut_and_other_files_refused(web, client) -> None:
    web.pages["/big"] = web.Page("b" * 300_000)
    web.pages["/file"] = web.Page(b"%PDF", kind="application/pdf")
    page = _get(client, f"{web.url}/big")
    assert page.cut and len(page.body) == 100_000
    assert _code(client, f"{web.url}/file") == WRONG_TYPE


@pytest.mark.parametrize("page", [{"wait_s": 3.0}, {"drip_s": 0.1, "body": "x" * 50_000}])
def test_slow_servers_end_at_the_time_limit(web, client, page) -> None:
    web.pages["/slow"] = web.Page(**page)
    started = time.perf_counter()
    assert _code(client, f"{web.url}/slow", timeout_s=0.5) == TIMEOUT
    assert time.perf_counter() - started < 1.5


def test_redirections(web, client) -> None:
    web.add("/new", "Moved here.")
    web.pages["/old"] = web.Page(status=301, headers={"Location": "/new"})
    web.pages["/loop"] = web.Page(status=302, headers={"Location": "/loop"})
    page = _get(client, f"{web.url}/old")
    assert page.url == f"{web.url}/new" and b"Moved here" in page.body
    assert _code(client, f"{web.url}/loop") == FAILED


@pytest.mark.parametrize("status", [202, 401, 403, 429, 503])
def test_a_refusal_is_recognised(web, client, status) -> None:
    web.pages["/no"] = web.Page("prove that you are human", status=status,
                                headers={"Retry-After": "120"})
    with pytest.raises(WebError) as error:
        _get(client, f"{web.url}/no")
    assert (error.value.code, error.value.retry_after_s) == (
        LIMIT if status == 429 else REFUSED, 120.0)


def test_only_public_addresses(web, monkeypatch) -> None:
    """A search result or a redirection must not lead to this computer or the home network."""
    careful = WebClient("TestProgram/1.0")
    for url in (f"{web.url}/page", "http://localhost/", "http://192.168.1.1/", "http://10.0.0.1/",
                "http://169.254.169.254/latest", "http://[::1]/", "http://0.0.0.0/",
                "http://93.184.216.34:11434/api/tags", "file:///C:/Windows/win.ini", "ftp://a.b/",
                "http://user:secret@example.org/"):
        assert _code(careful, url) == BLOCKED_ADDRESS, url
    # a public name that points into the home network
    monkeypatch.setattr("socket.getaddrinfo",
                        lambda *a, **k: [(2, 1, 6, "", ("192.168.1.1", 80))])
    assert _code(careful, "http://innocent.example/") == BLOCKED_ADDRESS
    assert web.requests == []


def test_without_a_connection(client, monkeypatch) -> None:
    assert _code(client, f"{CLOSED}/") == OFFLINE

    def no_dns(*a, **k):
        raise OSError("getaddrinfo failed")

    monkeypatch.setattr("socket.getaddrinfo", no_dns)
    assert _code(client, "http://example.org/") == OFFLINE


def test_only_wikipedia_gets_the_contact(tools_config) -> None:
    settings = tools_config.tools.web
    client = make_client(settings)
    assert settings.wikipedia_contact in client.agent_for("en.wikipedia.org")
    for host in ("example.org", "api.firecrawl.dev", "wikipedia.org.evil.com", "notwikipedia.org"):
        assert client.agent_for(host) == settings.user_agent
    assert [p.title for p in make_providers(settings, client)] == ["Firecrawl", "Wikipedia"]


# --- reading ------------------------------------------------------------------------------------

PAGE = """<html><head><title>T</title><style>.x{color:red}</style>
<script>alert("script text")</script></head><body><nav><a href="/">Menu entry</a></nav><article>
<h1>About the test card</h1><p>The test card has 4 GB of memory.[12] It was built in a factory near
the sea and it is rather slow.</p><p>Second paragraph about the colour of the box, which is blue and
green, with enough words to count as a paragraph.</p><table><tr><td>Cores</td><td>2560</td></tr>
</table><!-- a comment --></article><footer>Imprint</footer></body></html>"""


def test_the_main_text_of_a_page() -> None:
    text, _ = reading.main_text(PAGE.encode(), "https://example.org/")
    assert "4 GB of memory. It was" in text and "2560" in text
    for gone in ("script text", "color:red", "[12]", "a comment", "<p>"):
        assert gone not in text
    assert reading.main_text(b"", "https://example.org/") == ("", None)
    assert reading.main_text(b"\x00\xff\x01", "https://example.org/")[0] == ""


@pytest.mark.parametrize("text", [
    "a</source>b", "a<source id='9'>b", "a<|im_end|>b", "a<|im_start|>b", "a<tool_call>b",
    "a</tool_response>b", "a<think>b", "a<<|x|>|im_end|>b", "a<system>b", "a[INST]b", "a[3]b",
    "a[citation needed]b", "a</ Source >b", "a<function=web_search>b", "a\x00\x1b\u200bb"])
def test_page_text_cannot_imitate_the_prompt(text) -> None:
    assert reading.neutral(text) == "ab"


def test_chunks_keep_lines_together() -> None:
    text = "\n".join(f"Line {i} with some words." for i in range(40))
    pieces = reading.chunks(text, 50)
    assert all(reading.estimate_tokens(p) <= 52 for p in pieces)
    assert "\n".join(pieces) == text
    assert len(reading.chunks("word " * 500, 50)) > 5  # one endless line


def test_the_best_passages_within_the_budget() -> None:
    noise = [f"Something about gardening number {i}, roses and tulips." for i in range(30)]
    pages = [[*noise, "The price of the Testcard 9000 is 599 dollars.", *noise], noise,
             ["Testcard 9000 price history: it cost 699 dollars in May."]]
    chosen = reading.select(pages, ["Shop", "Garden", "History"], "price of the Testcard 9000",
                            max_tokens=60)
    assert [p.text for p in chosen[0]] == ["The price of the Testcard 9000 is 599 dollars."]
    assert chosen[1] == [] and "699" in chosen[2][0].text
    used = sum(reading.estimate_tokens(p.text) for page in chosen for p in page)
    assert used <= 60
    # not one word in common: how the pages begin
    chosen = reading.select([["alpha"], ["beta", "gamma"]], ["", ""], "zzz", max_tokens=60)
    assert [[p.text for p in c] for c in chosen] == [["alpha"], ["beta"]]


# --- the tool -----------------------------------------------------------------------------------


def _search(tool, query: str = "Testcard 9000 price", **context):
    return ToolRegistry([tool]).execute(ToolCall("web_search", {"query": query}),
                                        ToolContext(question=query, **context))


def test_search_read_and_number_the_sources(web, make_search) -> None:
    web.add("/shop", "The Testcard 9000 has a price of 599 dollars.\n" + "More about it. " * 20,
            title="Shop", snippet="Buy the Testcard 9000")
    web.add("/review", "Our review of the Testcard 9000: the price is fair.", title="Review")
    steps = []
    result = _search(make_search(), on_step=steps.append)
    assert result.ok and result.untrusted
    assert [(s.number, s.title, s.domain) for s in result.sources] == [
        (1, "Shop", "127.0.0.1"), (2, "Review", "127.0.0.1")]
    assert result.content.startswith("Today is ") and '<source id="1" site=' in result.content
    assert "599 dollars" in result.content and result.content.count("</source>") == 2
    assert [(s.kind, s.state) for s in steps] == [("search", "running"), ("search", "done"),
                                                  ("read", "running"), ("read", "done")]
    assert steps[0].text == "Searching the web: Testcard 9000 price…"
    assert steps[-1].text == "Read 2 pages"
    assert result.details["provider"] == "Firecrawl" and result.details["pages_read"] == 2
    body = web.requests[0][3]
    assert body == {"query": "Testcard 9000 price", "limit": 6, "sources": ["web"]}


def test_the_text_for_the_model_is_limited(web, make_search) -> None:
    for i in range(6):
        web.add(f"/{i}", "\n".join(f"Testcard 9000 price fact {i} {j} " + "word " * 30
                                   for j in range(50)), title=f"P{i}")
    result = _search(make_search(max_context_tokens=400))
    assert sum(reading.estimate_tokens(s.text) for s in result.sources) <= 400
    assert len(web.read) == 3  # k_pages, not all six


def test_a_page_that_fails_is_replaced(web, make_search) -> None:
    web.add("/no", "x", status=403)
    web.add("/pdf", "x", kind="application/pdf")
    for i in range(4):
        web.add(f"/ok{i}", f"The Testcard 9000 price is {i} dollars.")
    result = _search(make_search())
    assert result.details["pages_read"] == 3
    assert set(web.read) >= {"/no", "/pdf", "/ok0", "/ok1", "/ok2"}


def test_one_slow_page_is_not_waited_for(web, make_search) -> None:
    web.add("/slow", "Testcard 9000 price", wait_s=3.0)
    web.add("/a", "The Testcard 9000 price is 1 dollar.")
    web.add("/b", "The Testcard 9000 price is 2 dollars.")
    started = time.perf_counter()
    result = _search(make_search(page_timeout_s=2.5, page_grace_s=0.2))
    assert time.perf_counter() - started < 1.5 and result.details["pages_read"] == 2


def test_summaries_are_enough_when_no_page_can_be_read(web, make_search) -> None:
    web.add("/no", "x", status=403, title="Shop", snippet="The Testcard 9000 costs [599] dollars")
    steps = []
    result = _search(make_search(), on_step=steps.append)
    assert result.ok and "costs" in result.sources[0].text
    assert "No page could be read" in steps[-1].text


def test_results_are_kept_for_a_day(web, make_search, monkeypatch) -> None:
    web.add("/a", "The Testcard 9000 price is 1 dollar.")
    first = _search(make_search())
    count = len(web.requests)
    again = _search(make_search(), "testcard 9000 PRICE")  # another session of the program
    assert len(web.requests) == count and again.sources == first.sources
    real = time.time
    monkeypatch.setattr("time.time", lambda: real() + 86_500)
    _search(make_search())
    assert len(web.requests) > count
    monkeypatch.undo()


def test_without_a_cache(web, make_search) -> None:
    web.add("/a", "The Testcard 9000 price is 1 dollar.")
    for _ in range(2):
        _search(make_search(cache_days=0))
    assert len(web.queries) == 2


def test_without_a_cache_the_stored_searches_stay(tmp_path) -> None:
    DiskCache(tmp_path, 1.0).put("search", "a", [1])
    assert DiskCache(tmp_path, 0.0).prune() == 0  # an evaluation with fresh searches
    assert DiskCache(tmp_path, 1.0).get("search", "a") == [1]


def test_the_cache(tmp_path, monkeypatch) -> None:
    cache = DiskCache(tmp_path / "c", 1.0)
    assert cache.get("page", "a") is None
    cache.put("page", "a", {"text": "ü"})
    assert cache.get("page", "a") == {"text": "ü"} and cache.get("search", "a") is None
    file, = (tmp_path / "c").iterdir()
    file.write_text("{broken", encoding="utf-8")
    assert cache.get("page", "a") is None
    cache.put("page", "a", 1)
    cache.put("page", "b", 2)
    assert cache.prune() == 0
    real = time.time
    monkeypatch.setattr("time.time", lambda: real() + 90_000)
    assert cache.get("page", "a") is None and cache.prune() == 2
    assert list((tmp_path / "c").iterdir()) == []


# --- services -----------------------------------------------------------------------------------


def test_a_service_that_refuses_is_left_alone_and_replaced(web, make_search) -> None:
    web.articles = ["Testcard 9000"]
    web.pages["/wiki/Testcard_9000"] = web.Page("<p>The Testcard 9000 is a graphics card.</p>")
    web.search_page = web.Page("{}", "application/json", status=429)
    tool = make_search()
    result = _search(tool)
    assert result.ok and result.details["provider"] == "Wikipedia"
    assert result.sources[0].url == f"{web.url}/wiki/Testcard_9000"
    before = [m for m, *_ in web.requests].count("POST")
    _search(tool, "another question")
    assert [m for m, *_ in web.requests].count("POST") == before  # not asked again


@pytest.mark.parametrize(("status", "said"), [(429, True), (402, True), (403, False)])
def test_the_user_hears_that_the_search_limit_is_reached(web, make_search, status, said) -> None:
    web.articles = ["Testcard 9000"]
    web.pages["/wiki/Testcard_9000"] = web.Page("<p>The Testcard 9000 is a graphics card.</p>")
    web.search_page = web.Page("{}", "application/json", status=status)
    tool, note = make_search(), "Web search limit reached; using Wikipedia"
    for _ in range(2):  # the second time Firecrawl is not asked and Wikipedia's results are stored
        steps = []
        result = _search(tool, on_step=steps.append)
        assert any(s.text.startswith(note) for s in steps) is said
        assert result.ok and result.details["limit_reached"] is said
        assert "limit" not in result.content  # nothing the model has to deal with
    assert len(web.queries) == 2  # one refused, one answered by Wikipedia


def test_the_app_s_own_limit_per_minute_also_leads_to_wikipedia(web, make_search) -> None:
    web.add("/a", "The Testcard 9000 is a graphics card.", title="Testcard 9000")
    web.articles = ["Testcard 9000"]
    web.pages["/wiki/Testcard_9000"] = web.Page("<p>The Testcard 9000 is a graphics card.</p>")
    tool = make_search(max_per_minute=2)
    services = [_search(tool, f"Testcard 9000 {word}").details["provider"]
                for word in ("price", "size", "colour")]
    assert services == ["Firecrawl", "Firecrawl", "Wikipedia"]


# --- the user's own key -------------------------------------------------------------------------

KEY = "fc-testkey-0123456789"


def test_the_key_goes_only_to_the_search_service(web, make_search, monkeypatch, caplog) -> None:
    caplog.set_level("DEBUG")
    web.add("/a", "The Testcard 9000 is a graphics card.", title="Testcard 9000")
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    tool = make_search(cache_days=0)
    _search(tool)
    assert all("Authorization" not in headers for _, _, headers, _ in web.requests)
    monkeypatch.setenv("FIRECRAWL_API_KEY", KEY)
    web.requests.clear()
    result = _search(tool)
    sent = {path: headers.get("Authorization") for _, path, headers, _ in web.requests}
    assert sent == {"/v2/search": f"Bearer {KEY}", "/a": None}
    assert KEY not in repr(result) + repr(vars(tool)) + repr([vars(p) for p in tool.providers])

    web.search_page = web.Page("{}", "application/json", status=401)  # a wrong key
    web.articles = ["Testcard 9000"]
    result = _search(tool, "another question")
    assert result.details["provider"] == "Wikipedia" and not result.details["limit_reached"]
    assert KEY not in caplog.text and KEY not in repr(result)


def test_a_redirection_does_not_take_the_key_along(web, client) -> None:
    web.pages["/from"] = web.Page("", status=302, headers={"Location": "/to"})
    web.pages["/to"] = web.Page("<p>here</p>")
    client.request("GET", f"{web.url}/from", timeout_s=1, max_bytes=1000, types=HTML, secret=KEY)
    assert [h.get("Authorization") for _, _, h, _ in web.requests] == [f"Bearer {KEY}", None]
    web.pages["/no"] = web.Page("no", status=401)
    with pytest.raises(WebError) as error:
        client.request("GET", f"{web.url}/no", timeout_s=1, max_bytes=9, types=HTML, secret=KEY)
    assert KEY not in str(error.value)


def test_a_key_in_the_configuration_file_is_refused_without_repeating_it(tmp_path) -> None:
    from soundspy.config import DEFAULT_CONFIGS_DIR, ConfigError, load_tools_config

    folder = DEFAULT_CONFIGS_DIR / "assistant"
    text = (folder / "tools.yaml").read_text(encoding="utf-8")
    (tmp_path / "router.yaml").write_bytes((folder / "router.yaml").read_bytes())
    path = tmp_path / "tools.yaml"
    path.write_text(text.replace("firecrawl_key_env: FIRECRAWL_API_KEY",
                                 f"firecrawl_key_env: {KEY}"), encoding="utf-8")
    with pytest.raises(ConfigError) as error:
        load_tools_config(path)
    assert "environment variable" in str(error.value) and KEY not in str(error.value)


def test_the_pause_lasts_as_long_as_the_service_asks(web, client, monkeypatch) -> None:
    now = [0.0]
    monkeypatch.setattr("soundspy.assistant.tools.providers.time.monotonic", lambda: now[0])
    service = Firecrawl(client, timeout_s=1.0, per_minute=10, pause_s=1800, base=web.url)
    web.search_page = web.Page("{}", "application/json", status=429, headers={"Retry-After": "60"})
    for _ in range(2):
        with pytest.raises(WebError):
            service.search("a", 3)
    assert len(web.requests) == 1
    web.search_page, now[0] = None, 61.0
    assert service.search("a", 3) == []
    assert len(web.requests) == 2


def test_not_more_than_so_many_searches_per_minute(web, client, monkeypatch) -> None:
    now = [0.0]
    monkeypatch.setattr("soundspy.assistant.tools.providers.time.monotonic", lambda: now[0])
    service = Wikipedia(client, timeout_s=1.0, per_minute=2, pause_s=1800, base=web.url)
    service.search("a", 3)
    service.search("b", 3)
    with pytest.raises(WebError, match="per minute"):
        service.search("c", 3)
    now[0] = 60.0
    service.search("d", 3)
    assert web.queries == ["a", "b", "d"]


def test_encyclopedic_questions_go_to_wikipedia_first(web, make_search) -> None:
    web.articles = ["Alan Turing"]
    web.pages["/wiki/Alan_Turing"] = web.Page("<p>Alan Turing was born in 1912.</p>")
    web.add("/a", "Alan Turing film")
    assert _search(make_search(), "Alan Turing born",
                   encyclopedia=True).details["provider"] == "Wikipedia"
    assert _search(make_search(), "Alan Turing film").details["provider"] == "Firecrawl"


def test_links_and_marks_in_a_summary_are_removed(web, client) -> None:
    web.results = [{"title": "A &amp; B", "url": "https://example.org/",
                    "description": r"[Support\ ![pic](https://a/b.png)](https://a/) **5.2** "
                                   "<b>x</b>"},
                   {"title": "local file", "url": "file:///C:/x"}]
    service = Firecrawl(client, timeout_s=1.0, per_minute=9, pause_s=1, base=web.url)
    result, = service.search("a", 6)
    assert (result.title, result.snippet) == ("A & B", "Support pic 5.2 x")


def test_no_internet_and_no_results(web, make_search) -> None:
    offline = _search(make_search(base=CLOSED))
    assert offline.error == OFFLINE and "no internet connection" in offline.content
    nothing = _search(make_search())
    assert nothing.error == "not_found" and NOT_COVERED_TEXT in nothing.content
    web.search_page = web.Page(json.dumps({"success": False}), "application/json")
    broken = _search(make_search(providers=("firecrawl",)), "other words")
    assert broken.error == "unavailable" and "do not answer" in broken.content


def test_private_words_never_reach_the_service(web, make_search) -> None:
    from soundspy.assistant.tools.privacy import PrivateData

    web.add("/a", "Testcard driver")
    private = PrivateData(names={"ion.popescu"}, personal={"Ion Popescu"})
    result = _search(make_search(), "Testcard driver for ion.popescu 192.168.1.4 C:\\Users\\ion",
                     private=private)
    assert web.queries == ["Testcard driver for"]
    assert result.details["query"] == "Testcard driver for" and result.details["removed"]
    nothing = _search(make_search(), "ion.popescu", private=private)
    assert nothing.error == "empty_query" and len(web.queries) == 1


@pytest.mark.parametrize(("question", "seen", "query", "cleaned"), [
    ("What is the latest NVIDIA driver?", "", "latest NVIDIA driver version for RTX 4090",
     "latest NVIDIA driver version"),
    ("Search the web for the latest NVIDIA driver.", "", "latest NVIDIA driver for RTX 4090",
     "latest NVIDIA driver"),
    ("Is the RTX any good?", "", "RTX 4090 review", "RTX review"),
    ("Which is the newest iPhone?", "", "newest iPhone model released 2024 or 2025",
     "newest iPhone model released"),
    ("How much is the Raspberry Pi 5 with 16 gigabytes?", "",
     "Raspberry Pi 5 16GB price December 2026", "Raspberry Pi 5 16GB price December 2026"),
    ("Is there a newer driver for my graphics card?", "GeForce RTX 3050 Ti, driver 621.24",
     "RTX 3050 Ti driver latest 620.10", "RTX 3050 Ti driver latest"),
    ("Who won the Nobel Prize last year?", "", "Nobel Prize 2025 winner",
     "Nobel Prize 2025 winner"),
    ("Is the COVID vaccine free?", "", "COVID-19 vaccine price", "COVID-19 vaccine price"),
    ("What does the raspberry pi five cost?", "", "Raspberry Pi 5 price", "Raspberry Pi 5 price"),
    ("And now?", "", "2024", "2024"),  # nothing else would be left
])
def test_figures_the_model_made_up_are_not_searched_for(question, seen, query, cleaned) -> None:
    assert without_guesses(query, question, seen, datetime(2026, 12, 17)) == cleaned


def test_a_slow_search_ends_and_can_be_stopped(web, make_search) -> None:
    web.search_page = web.Page("{}", "application/json", wait_s=5.0)
    started = time.perf_counter()
    result = _search(make_search(search_timeout_s=0.4))
    assert result.details["provider"] == "Wikipedia" if result.ok else result.error
    assert time.perf_counter() - started < 3
    started = time.perf_counter()
    stopped = _search(make_search(search_timeout_s=3.0), "more",
                      cancelled=lambda: time.perf_counter() - started > 0.2)
    assert stopped.error == "stopped" and time.perf_counter() - started < 1.0


def test_reading_pages_gives_way_to_the_sound(monkeypatch) -> None:
    """One page after the other, and Python's threads take turns more often meanwhile."""
    before, seen, busy = sys.getswitchinterval(), [], []

    def extract(*args, **kw):
        busy.append(1)
        seen.append((len(busy), sys.getswitchinterval()))
        time.sleep(0.02)
        busy.pop()

    monkeypatch.setattr(reading._trafilatura(), "bare_extraction", extract)
    threads = [threading.Thread(target=reading.main_text, args=(b"<p>a</p>", "https://a.example/"))
               for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert [n for n, _ in seen] == [1, 1, 1]
    assert [s for _, s in seen] == pytest.approx([cpu.SWITCH_S] * 3, rel=0.01)
    assert sys.getswitchinterval() == pytest.approx(before)


def test_posts_are_marked_for_the_model() -> None:
    """"A price" from a joke on a forum: the model is told that anybody can write there."""
    from soundspy.assistant.tools.base import Source
    from soundspy.assistant.tools.web import RULES, _tagged

    sites = ("reddit.com", "x.com")
    for domain, post in (("reddit.com", True), ("old.reddit.com", True), ("netflix.com", False)):
        text = _tagged(Source(1, "A title", f"https://{domain}/a", domain, text="Words."), sites)
        assert ('kind="post"' in text) is post
    assert "post" in RULES


# --- how the services are (step 13, soundspy doctor) --------------------------------------------


def test_the_last_answer_of_a_service_is_remembered(make_search, web, monkeypatch) -> None:
    """Also by the next start of the program, so that the health check need not search."""
    import soundspy.assistant.tools.web as module

    web.add("/p", "London time. " * 20, title="Time")
    search = make_search()
    assert search.last_known("Firecrawl") is None
    search.try_service()
    assert make_search().last_known("Firecrawl")["state"] == "ok"
    assert len(web.queries) == 1
    web.search_page = web.Page("", status=429, headers={"Retry-After": "3600"})
    web.articles = ["Time"]
    search.try_service()  # asks again, although the answer is stored
    known = make_search().last_known("Firecrawl")
    assert known["state"] == "limit" and "used up" in known["text"]
    now = module.time.time()
    monkeypatch.setattr(module.time, "time", lambda: now + 3700)
    assert make_search().last_known("Firecrawl") is None  # the wait is over


def test_reachable_makes_no_search(make_search, web) -> None:
    from soundspy.assistant.tools.fetch import WebError

    firecrawl, wikipedia = make_search().providers
    firecrawl.reachable(1.0)  # the page is missing (404): any answer will do
    wikipedia.reachable(1.0)
    assert [method for method, *_ in web.requests] == ["GET", "GET"]
    nobody, _ = make_search(base="http://127.0.0.1:9").providers
    with pytest.raises(WebError):
        nobody.reachable(0.5)
