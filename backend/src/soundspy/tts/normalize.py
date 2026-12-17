"""From text as it is written to text as it is said (step 12).

An answer is written for the eye: Markdown, source numbers, "16 GB", "3.15.3", links. :func:`spoken`
turns one sentence of it into plain words:

* Markdown marks, source numbers (``[1]``), emojis and web addresses disappear; a long command or
  formula becomes "the command on screen";
* units and signs become words ("16 GB" -> "sixteen gigabytes", "20 °C" -> "twenty degrees
  Celsius", "$5" -> "five dollars"), also where a number and its unit are written together;
* numbers become words here and not in the voice's own dictionary, which takes every number with
  four digits for a year ("2560 cores" -> "twenty-five sixty"): quantities, decimals ("point one
  five"), versions ("three point fifteen"), years, dates, times, ordinals and ranges;
* a few abbreviations that are said differently ("VRAM" -> "V RAM", "e.g." -> "for example").

Code blocks and tables are left out before (``sentences.py``). What is no word (file names,
identifiers) is kept as it is; ``phonemes.py`` then spells or guesses it.
"""

from __future__ import annotations

import re
import unicodedata

ON_SCREEN = "the command on screen"
LINK_ON_SCREEN = "the link on screen"

# --- numbers ------------------------------------------------------------------------------------

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
         "fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()
_SCALES = ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand"),
           (100, "hundred"))
_ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
            "nine": "ninth", "twelve": "twelfth"}


def cardinal(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    for size, name in _SCALES:
        if n >= size:
            many, rest = divmod(n, size)
            if many >= 1000 and size == 10**12:
                return " ".join(_ONES[int(d)] for d in str(n))  # no word for it: digit by digit
            return f"{cardinal(many)} {name}" + (f" {cardinal(rest)}" if rest else "")
    raise AssertionError(n)


def ordinal(n: int) -> str:
    head, sep, last = cardinal(n).rpartition("-") if "-" in cardinal(n).split()[-1] else \
        cardinal(n).rpartition(" ")
    last = _ORDINAL.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return f"{head}{sep}{last}"


def year(n: int) -> str:
    high, low = divmod(n, 100)
    if n % 1000 < 10:  # 2000, 2007
        return cardinal(n)
    if low == 0:
        return f"{cardinal(high)} hundred"
    return f"{cardinal(high)} {f'oh {_ONES[low]}' if low < 10 else cardinal(low)}"


def digits(text: str) -> str:
    return " ".join(_ONES[int(d)] for d in text)


def quantity(text: str) -> str:
    """"2,560" or "3.15" as an amount."""
    whole, dot, part = text.replace(",", "").partition(".")
    said = cardinal(int(whole)) if len(whole) == 1 or whole[0] != "0" else digits(whole)
    if not part.strip("0"):  # "4.0 GB"
        return said
    return f"{said} point {digits(part)}"


def version(text: str) -> str:
    """"3.15.3" as it is said of programs: every part is a number of its own."""
    return " point ".join(digits(p) if len(p) > 1 and p[0] == "0" or len(p) > 4
                          else cardinal(int(p)) for p in text.split("."))


def model_number(text: str) -> str:
    """"12450" in "i5-12450H", "7950" in "7950X": in pairs, as people say them."""
    head, tail = text[:-2], int(text[-2:])
    if len(head) == 3:
        first, hundreds = cardinal(int(head[:2])), _ONES[int(head[2])] if head[2] != "0" else ""
        return " ".join(filter(None, (first, hundreds, "" if hundreds and not tail else
                                      cardinal(tail), "hundred" if hundreds and not tail else "")))
    said = cardinal(int(head))
    if not tail:
        return f"{said} hundred"
    return f"{said} oh {_ONES[tail]}" if tail < 10 else f"{said} {cardinal(tail)}"


# --- units --------------------------------------------------------------------------------------

# written -> (one, more)
_UNITS: dict[str, tuple[str, str]] = {
    **{f"{p}B": (f"{w}byte", f"{w}bytes") for p, w in
       (("k", "kilo"), ("K", "kilo"), ("M", "mega"), ("G", "giga"), ("T", "tera"), ("P", "peta"))},
    **{f"{p}iB": (f"{w}byte", f"{w}bytes") for p, w in
       (("K", "kibi"), ("M", "mebi"), ("G", "gibi"), ("T", "tebi"))},
    **{f"{p}Hz": (f"{w}hertz", f"{w}hertz") for p, w in
       (("", ""), ("k", "kilo"), ("M", "mega"), ("G", "giga"), ("T", "tera"))},
    **{f"{p}bps": (f"{w}bit per second", f"{w}bits per second") for p, w in
       (("k", "kilo"), ("K", "kilo"), ("M", "mega"), ("G", "giga"))},
    **{f"{p}bit/s": (f"{w}bit per second", f"{w}bits per second") for p, w in
       (("k", "kilo"), ("M", "mega"), ("G", "giga"))},
    **{f"{p}B/s": (f"{w}byte per second", f"{w}bytes per second") for p, w in
       (("k", "kilo"), ("K", "kilo"), ("M", "mega"), ("G", "giga"))},
    "W": ("watt", "watts"), "kW": ("kilowatt", "kilowatts"), "MW": ("megawatt", "megawatts"),
    "kWh": ("kilowatt hour", "kilowatt hours"), "Wh": ("watt hour", "watt hours"),
    "mAh": ("milliamp hour", "milliamp hours"), "V": ("volt", "volts"),
    "°C": ("degree Celsius", "degrees Celsius"), "°F": ("degree Fahrenheit", "degrees Fahrenheit"),
    "℃": ("degree Celsius", "degrees Celsius"), "°": ("degree", "degrees"),
    "%": ("percent", "percent"), "dB": ("decibel", "decibels"),
    "fps": ("frame per second", "frames per second"), "FPS": ("frame per second",
                                                              "frames per second"),
    "nm": ("nanometer", "nanometers"), "mm": ("millimeter", "millimeters"),
    "cm": ("centimeter", "centimeters"), "km": ("kilometer", "kilometers"),
    "m": ("meter", "meters"), "m²": ("square meter", "square meters"),
    "km²": ("square kilometer", "square kilometers"), "ft": ("foot", "feet"),
    "km/h": ("kilometer per hour", "kilometers per hour"),
    "m/s": ("meter per second", "meters per second"), "mph": ("mile per hour", "miles per hour"),
    "kg": ("kilogram", "kilograms"), "g": ("gram", "grams"), "mg": ("milligram", "milligrams"),
    "ms": ("millisecond", "milliseconds"), "s": ("second", "seconds"),
    "µs": ("microsecond", "microseconds"), "ns": ("nanosecond", "nanoseconds"),
    "h": ("hour", "hours"), "min": ("minute", "minutes"), "px": ("pixel", "pixels"),
    "MP": ("megapixel", "megapixels"), "TFLOPS": ("teraflop", "teraflops"),
}
_UNIT = "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
_MONEY = {"$": ("dollar", "dollars"), "€": ("euro", "euros"), "£": ("pound", "pounds"),
          "¥": ("yen", "yen"), "₹": ("rupee", "rupees"), "USD": ("US dollar", "US dollars"),
          "EUR": ("euro", "euros"), "GBP": ("pound", "pounds"), "RON": ("leu", "lei")}
_SIGNS = r"US\$|[$€£¥₹]"
_SCALE = r"million|billion|trillion|thousand|[MB]n?|K"
_SCALE_WORDS = {"M": "million", "Mn": "million", "B": "billion", "Bn": "billion", "K": "thousand"}

_MONTHS = ("January February March April May June July August September October November "
           "December").split()
_MONTH = rf"(?:{'|'.join(_MONTHS)}|{'|'.join(m[:3] for m in _MONTHS)}|Sept)\b\.?"
_N = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_START = r"(?<![\w.,])"

_WORDS = {"VRAM": "V RAM", "SoC": "system on a chip", "vs.": "versus", "vs": "versus",
          "e.g.": "for example", "i.e.": "that is", "etc.": "and so on", "approx.": "about",
          "w/": "with", "AI's": "A I's"}
_FILE = re.compile(r"\b([\w-]+)\.(py|txt|js|ts|json|md|exe|dll|yaml|yml|csv|pdf|wav|ps1|sh|html|"
                   r"css|zip|log|ini|toml)\b")


def _unmarked(text: str) -> str:
    """Without Markdown, source numbers, addresses and emojis."""
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\((?:https?:|www\.|/|#)[^)]*\)", r"\1", text)
    text = re.sub(r"\s*\[\d{1,2}\]", "", text)
    text = re.sub(r"<?\bhttps?://[^\s<>)\]]+[^\s<>)\].,;:!?]>?", LINK_ON_SCREEN, text)
    text = re.sub(r"\b(?:www\.)?(?:[\w-]+\.)+(?:com|org|net|io|dev|ai|ro|eu|edu|gov|co|uk|de)/"
                  r"[^\s)\],;]*", LINK_ON_SCREEN, text)
    text = re.sub(r"\b(?:www\.)((?:[\w-]+\.)+\w+)", r"\1", text)

    def code(match: re.Match[str]) -> str:
        inside = match.group(1).strip()
        strange = len(re.findall(r"[\\|${}()<>=;:/\[\]*&]|--", inside))
        return ON_SCREEN if strange > 1 or len(inside) > 40 else inside

    text = re.sub(r"`([^`\n]+)`", code, text)
    text = re.sub(r"</?[A-Za-z][^<>]*>", " ", text)  # HTML
    text = re.sub(r"^\s*(?:#{1,6}\s+|>\s?|[-*+•]\s+(?:\[[ xX]\]\s+)?)", "", text)
    text = re.sub(r"(\*\*\*|\*\*|\*|~~)(?=\S)(.+?)(?<=\S)\1", r"\2", text)
    text = re.sub(r"(?<!\w)(__|_)(?=\S)(.+?)(?<=\S)\1(?!\w)", r"\2", text)
    text = re.sub(r"^\s*(\d{1,2})[.)]\s+", lambda m: f"{cardinal(int(m.group(1)))}: ", text)
    return "".join(c for c in text if unicodedata.category(c) not in ("So", "Cf", "Cs", "Co")
                   or c in "°℃")


def _numbers(text: str) -> str:
    def sub(pattern: str, change, flags: int = 0) -> None:
        nonlocal text
        text = re.sub(pattern, change, text, flags=flags)

    def unit(number: str, name: str) -> str:
        one, more = _UNITS[name]
        return f"{quantity(number)} {one if number == '1' else more}"

    def day(d: str) -> str:
        return ordinal(int(d))

    sub(r"(\d)\s?[x×*]\s?(?=10\s?\^)", r"\1 times ")
    sub(r"(\d)\s?\^\s?(\d+)", lambda m: f"{m[1]} to the power of {cardinal(int(m[2][:12]))}")
    sub(r"\b([iI][3579])-?(\d{4,5})(?=[A-Z]|\b)", lambda m: f"{m[1]} {model_number(m[2])} ")
    sub(r"(?<![\w.,$€£-])([1-9]\d{3})(?=[A-Z]+\d*[A-Z]*\b)(?!(?:KB|MB|GB|TB|MHz|GHz|Hz|K|W|V)\b)",
        lambda m: f"{model_number(m[1])} ")
    sub(r"\b802\.11\s?([a-z]{0,2})\b",
        lambda m: f"eight oh two dot eleven {' '.join(m[1].upper())}".rstrip())
    sub(r"\b(1[1-9]|20)([1-9]0)s\b",  # the 1990s
        lambda m: f"{cardinal(int(m[1]))} {cardinal(int(m[2]))[:-1]}ies")
    # dates
    sub(rf"\b({_MONTH}) (\d{{1,2}})(?:st|nd|rd|th)?\b(?![.,]?\d)(?:,? (\d{{4}})\b)?",
        lambda m: f"{_month(m[1])} {day(m[2])}" + (f", {year(int(m[3]))}" if m[3] else ""))
    sub(rf"\b(\d{{1,2}})(?:st|nd|rd|th)? (?:of )?({_MONTH})(?:,? (\d{{4}})\b)?",
        lambda m: f"{_month(m[2])} {day(m[1])}" + (f", {year(int(m[3]))}" if m[3] else ""))
    sub(r"(?<![\d-])(\d{4})-(\d{2})-(\d{2})(?![\d-])",
        lambda m: f"{_MONTHS[int(m[2]) - 1]} {day(m[3])}, {year(int(m[1]))}"
        if 1 <= int(m[2]) <= 12 and 1 <= int(m[3]) <= 31 else m[0])
    sub(rf"\b({_MONTH}) (\d{{4}})\b", lambda m: f"{_month(m[1])} {year(int(m[2]))}")
    # times: 10:30, 9:05 pm
    sub(rf"{_START}([01]?\d|2[0-3]):([0-5]\d)(?::[0-5]\d)?(?!\d)", lambda m: cardinal(int(m[1])) + (
        " o'clock" if m[2] == "00" else f" oh {_ONES[int(m[2])]}" if m[2][0] == "0"
        else f" {cardinal(int(m[2]))}"))
    # ranges: "3-5 GB", "2019–2024", "$5-10"
    sub(rf"(?<![\w.,-])(({_SIGNS})?(?:{_N}))\s?[–-]\s?(?=(?:{_SIGNS})?\d)(?![\d,.]+[-–]\d)",
        lambda m: f"{m[1]} to ")
    # money
    sub(rf"({_SIGNS})\s?({_N})(?:\s?({_SCALE})\b)?(?:\s(USD|EUR|GBP))?",
        lambda m: _money(m[1].replace("US", ""), m[2], m[3]))
    sub(rf"{_START}({_N})\s?([$€£¥₹]|(?:USD|EUR|GBP|RON)\b)", lambda m: _money(m[2], m[1], None))
    sub(rf"\b(USD|EUR|GBP|RON)\s?({_N})", lambda m: _money(m[1], m[2], None))
    # with a unit, also written together: "16GB", "-7 °C"
    sub(rf"(?<![\w.,])(?:(?<!\S)([-−]))?({_N})\s?({_UNIT})(?![\w/²])",
        lambda m: ("minus " if m[1] else "") + unit(m[2], m[3]))
    sub(rf"{_START}({_N})-(bit|inch|core|pin|watt|hour|minute|day|year|week|month|megapixel)\b",
        lambda m: f"{quantity(m[1])}-{m[2]}")
    sub(rf"{_START}({_N})\s?(million|billion|trillion|thousand)\b",
        lambda m: f"{quantity(m[1])} {m[2]}")
    # small words around numbers
    sub(rf"{_START}(\d+)(?:st|nd|rd|th)\b", lambda m: ordinal(int(m[1])))
    sub(r"(?<!\w)(\d+)/(\d+)(?![\d/])", lambda m: f"{m[1]} out of {m[2]}" if int(m[2]) > 9
        else f"{m[1]} over {m[2]}")
    sub(r"(\d)\s?[x×*]\s?(?=\d)", r"\1 by ")
    # versions: three parts, or behind a name, "version" or "v"
    sub(r"(?:\b[vV]ersion )?\b[vV](?=\d)", "version ")
    sub(rf"{_START}\d+(?:\.\d+){{2,}}(?!\w)", lambda m: version(m[0]))
    sub(r"\b((?:[Vv]ersions?|[Rr]elease|[A-Z][\w+#-]*)\s)(\d+\.\d+)(?![\w.]*\d)",
        lambda m: m[1] + version(m[2]))
    # years
    sub(r"(?<![\w.,$€£])(1[1-9]\d\d|20\d\d)(?=('s)?\b)(?!,\d|\.\d)",
        lambda m: year(int(m[1])) if _is_year(m) else m[0])
    # the rest: "500" in "TOP500", "RTX 3050" (said in pairs), "-7", "2560"
    sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ")
    sub(r"\b([A-Z][A-Z\d]{1,4}) (\d)(0)([1-9]0)\b",
        lambda m: f"{m[1]} {cardinal(int(m[2] + m[3]))} {cardinal(int(m[4]))}")
    sub(r"\b([A-Z][A-Z\d]{1,4}) ([1-9]\d)([1-9]\d|0[1-9])\b",
        lambda m: f"{m[1]} {cardinal(int(m[2]))} "
                  f"{cardinal(int(m[3])) if m[3][0] != '0' else f'oh {_ONES[int(m[3])]}'}")
    sub(rf"(?<!\S)[-−]({_N})", lambda m: f"minus {quantity(m[1])}")
    sub(_N, lambda m: quantity(m[0]) if len(m[0].replace(",", "").split(".")[0]) <= 15
        else digits(re.sub(r"\D", "", m[0])))
    return text


def _is_year(match: re.Match[str]) -> bool:
    number, before = int(match[1]), match.string[:match.start()].rstrip().lower()
    if 1900 <= number <= 2099:  # most numbers of this size
        return not re.match(r"\s?[a-z]*(cores?|watts?|people|times|users?|units?|pages?|points?)\b",
                            match.string[match.end():].lower())
    return re.search(r"\b(in|since|until|from|of|by|around|year|before|after)$", before) is not None


def _month(name: str) -> str:
    return next(m for m in _MONTHS if m.startswith(name[:3]))


def _money(sign: str, number: str, scale: str | None) -> str:
    one, more = _MONEY[sign]
    if scale:
        return f"{quantity(number)} {_SCALE_WORDS.get(scale, scale)} {more}"
    whole, _, cents = number.partition(".")
    if len(cents) == 2 and cents != "00" and sign not in ("¥", "₹", "RON"):
        small = "pence" if one == "pound" else "cents"
        said = f"{quantity(whole)} {one if whole == '1' else more} and {cardinal(int(cents))}"
        return said if whole == "0" else f"{said} {small}"
    if len(cents) == 2:
        number = whole if cents == "00" else number
    return f"{quantity(number)} {one if number == '1' else more}"


def spoken(text: str) -> str:
    """One sentence, as it is said; empty when nothing in it can be said."""
    text = _unmarked(text.replace("’", "'").replace("‘", "'").replace(" ", " "))
    for written, said in _WORDS.items():
        text = re.sub(rf"(?<![\w.]){re.escape(written)}(?![\w])", said, text)
    text = _FILE.sub(lambda m: f"{m[1]} dot {' '.join(m[2].upper())}", text)
    text = re.sub(r"\b([\w-]+)\.(com|org|net|io|dev|ai|js|NET)\b", r"\1 dot \2", text)
    text = _numbers(text)
    for sign, word in (("&", " and "), ("+", " plus "), ("=", " equals "), ("→", " to "),
                       ("±", " plus or minus "), ("•", ","), ("≈", " about "),
                       ("~", " about "), ("≤", " at most "), ("≥", " at least "),
                       ("<", " less than "), (">", " more than "), ("×", " times "),
                       ("%", " percent"), ("@", " at "), ("#", " ")):
        text = text.replace(sign, word)
    text = re.sub(r"\bC (?:plus ){2}", "C plus plus ", text.replace("  ", " "))
    text = re.sub(r"(?<=\w)/(?=\w)", " or ", text)
    text = re.sub(r"\s*\(([^()]*)\)", r", \1,", text)  # brackets are a short pause
    text = re.sub(r"\s[–—-]{1,2}\s|—", ", ", text)
    text = re.sub(r"[\\|*_`^{}\[\]<>\"“”]", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", " ".join(text.split()))
    text = re.sub(r",(?=[,.;:!?])|(?<=[.;:!?]),", "", re.sub(r",(\s*,)+", ",", text))
    text = text.strip(" ,;:-")
    return text if re.search(r"[A-Za-z]", text) else ""
