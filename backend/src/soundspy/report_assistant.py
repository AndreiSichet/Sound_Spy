"""The assistant's half of ``soundspy report`` (step 13), the experiment that joins it with Sound
Focus, and the long runs of the whole app. Like ``report.py``: only from stored result files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from soundspy.report_common import (
    AXIS,
    INK,
    INK2,
    SERIES,
    SURFACE,
    Dates,
    fmt,
    hbars,
    lines,
    load,
    pct,
    pyplot,
    save,
    source,
    style,
    table,
)

OWNER_READ = "the owner's own prompts, read aloud"


class AssistantResults:
    """Every stored result of the assistant (``None`` where a file is missing)."""

    def __init__(self, experiments: Path) -> None:
        def get(*parts: str) -> Any | None:
            return load(experiments.joinpath(*parts))

        self.dates = Dates(experiments)
        self.asr, self.tuning, self.names = (get("asr", f"{n}.json")
                                             for n in ("metrics", "tuning", "names"))
        self.real = [(f"asr/{p.name}", load(p))
                     for p in sorted((experiments / "asr").glob("real_*.json"))]
        self.llm, self.tools = get("llm", "metrics.json"), get("tools", "metrics.json")
        self.voices, self.speed, self.echo = (get("tts", f"{n}.json")
                                              for n in ("metrics", "speed", "echo"))
        self.e2e = get("e2e", "metrics.json")
        self.soak, self.switches, self.turns = (get("realtime", f"app_{n}.json")
                                                for n in ("soak", "switches", "turns"))
        self.cases = get("robustness.json")


# --- speech recognition -------------------------------------------------------------------------


def _enhancement(system: str) -> str:
    if system in ("raw", "baseline"):
        return {"raw": "raw microphone", "baseline": "Baseline"}[system]
    _, strength, *gate = system.split("_")
    return f"enhanced, {strength} dB" + (" + gate" if gate else "")


def section_asr(r: AssistantResults) -> list[str]:
    out = ["## 7. Speech recognition", "",
           "Push-to-talk → DeepFilterNet3 (10 dB, no gate) → Whisper (faster-whisper, on the "
           "graphics card). *Word error rate*: wrong, missing and extra words per word said; lower "
           "is better. Whisper's own text normaliser is applied to both texts (capitals, "
           "punctuation, numbers, spelling), extended by units and compounds (\"gigabytes\" = "
           "\"GB\").", ""]
    start = len(out)
    t = r.tuning
    if t:
        rows = [[f"`{name}`" + (" **(chosen)**" if name == t["model"] else ""),
                 pct(m["pooled_wer"], 1), pct(m["pooled_wer_raw"], 1), pct(m["clean_wer"], 1),
                 f"{m['cuda_s']:.2f}", f"{m['cpu_s']:.2f}", f"{m['vram_mb']:.0f}"]
                for name, m in t["models"].items()]
        made = source("soundspy evaluate asr --tune", day=r.dates("asr/tuning.json"),
                      data=f"LibriSpeech dev-clean, {t['n']} utterances (tuning split)",
                      references="the data set's transcripts")
        out += ["### The choice of the model and of the enhancement", "",
                *table(["model", "noisy, enhanced", "noisy, raw", "clean", "5 s of speech on the "
                        "card (s)", "on the processor (s)", "card (MB)"], rows), "", made, "",
                *table(["enhancement", "noisy", "clean"],
                       [[_enhancement(k) + (" **(chosen)**" if k == t["enhancement"] else ""),
                         pct(m["pooled_wer"], 1), pct(m["clean_wer"], 1)]
                        for k, m in t["enhancements"].items()]), "",
                "Stronger enhancement, and the gate that Sound Focus uses, sound better and are "
                "recognised worse: what they remove from a word, Whisper misses.", "", made, ""]
    if a := r.asr:
        chosen, systems = a["chosen"], list(next(iter(a["summary"].values())))
        spoken = [c for c in a["summary"] if not c.startswith("silence")]
        rows = [[c, *(pct(a["summary"][c][s]["wer"], 1) if s in a["summary"][c] else "–"
                      for s in systems)] for c in spoken]
        noisy = [c for c in spoken if c != "clean"]

        def pooled(system: str) -> float:
            cells = [a["summary"][c][system] for c in noisy]
            wrong = sum(x["substitutions"] + x["deletions"] + x["insertions"] for x in cells)
            return wrong / sum(x["words"] for x in cells)

        if noisy:
            rows.append(["**all noisy**", *(f"**{pct(pooled(s), 1)}**" if s in ("raw", chosen)
                                            else pct(pooled(s), 1) for s in systems)])
        out += ["### In noise", "",
                *table(["condition", *(_enhancement(s) for s in systems)], rows), "",
                f"The app uses *{_enhancement(chosen)}*.", "",
                "![Word error rate in noise](figures/asr_noise.png)", "",
                source("soundspy evaluate asr", day=r.dates("asr/metrics.json"),
                       data=f"LibriSpeech test-clean, {a['n']} utterances, mixed with music and "
                            "other sounds of the FSD50K / ESC-50 test split",
                       references="the data set's transcripts"), ""]
    if r.real:
        rows = []
        for _, d in r.real:
            for room, cells in d["summary"].items():
                n = next(iter(cells.values()))["n"]
                rows.append([d["role"], room, str(n), pct(cells["raw"]["wer"], 1),
                             pct(cells[d["chosen"]]["wer"], 1)])
        out += ["### The owner's room", "",
                *table(["prompts", "room", "n", "raw microphone", "as the app does it"], rows), "",
                source("soundspy evaluate asr --benchmark real --role held-out",
                       day=r.dates(*(f for f, _ in r.real)),
                       data="40 prompts read by the owner at the laptop, quiet and with music; the "
                            "held-out half was scored once", references=OWNER_READ), ""]
    if n := r.names:
        rows = [[c, f"{s['right_without']} of {s['named']}", f"{s['right_with']} of {s['named']}",
                 f"{s['invented_with']} of {s['ordinary']}"] for c, s in n["summary"].items()]
        out += ["### Names", "",
                "Whisper does not know \"Cluj\" or \"Ollama\". If something in the text resembles "
                "such a name, the recording is recognised a second time with the names given.", "",
                *table(["condition", "name right: one look", "with the second look",
                        "a name invented in an ordinary sentence"], rows), "",
                "Every invented name was the same: \"a llama\" in an ordinary sentence became "
                "\"Ollama\". A real word that sounds like a listed name is the price of the "
                "list.", "",
                source("soundspy evaluate voice --part names", day=n["date"],
                       data=f"sentences spoken by the project's {len(n['voices'])} synthetic "
                            "voices, clean and over pink noise",
                       references="the sentences that were synthesised"), ""]
    return out if len(out) > start else [*out, "*(no results: `soundspy evaluate asr`)*", ""]


# --- language model -----------------------------------------------------------------------------


def section_llm(r: AssistantResults) -> list[str]:
    out = ["## 8. Language model", ""]
    if r.llm is None:
        return [*out, "*(no results: `soundspy evaluate llm`)*", ""]
    d = r.llm
    models = sorted(d["models"].items(), key=lambda x: (-(x[1].get("owner") or 0),
                                                        -x[1]["automatic"]))
    rows = []
    for key, m in models:
        s = m["scores"]
        rows.append([m["title"] + (" **(chosen)**" if key == d["chosen"] else ""),
                     pct(m["automatic"]), pct(s["tech"]), pct(s["followup"]), pct(s["routing"]),
                     pct(s["unknown"]), f"{m['owner']:.2f}" if m.get("owner") else "–",
                     f"{m['speed']['first_token_s']:.2f}", f"{m['speed']['tokens_per_s']:.0f}",
                     f"{m['card_mb']:.0f}"])
    reviewed = max((len(m["owner_scores"]) for _, m in models if m.get("owner_scores")), default=0)
    return [*out, f"{d['questions']} questions written for this project, asked {d['seeds']} times "
            f"each ({d['settings']}), scored by patterns. Then the owner scored {reviewed} answers "
            "of each of the best models from 1 to 5 **without knowing which model wrote which**. "
            "The owner's scores decided: the automatic ones are too close to each other.", "",
            *table(["model", "automatic", "facts", "follow-ups", "tool choice", "\"I don't know\"",
                    "owner (1–5)", "first word (s)", "tokens/s", "card (MB)"], rows), "",
            source("soundspy evaluate llm   # then --score-review", day=r.dates("llm/metrics.json"),
                   data="`configs/llm/eval.yaml`",
                   references="patterns written with the questions; the owner's blind review"), "",
            "*Tool choice* is the model alone, with 10 questions; section 9 measures it properly. "
            "*Card*: everything on the graphics card while the model is loaded (4,096 MB in all).",
            ""]


# --- tools --------------------------------------------------------------------------------------

SPLITS = {"dev": "development half (the rules were tuned on it)", "test": "**test half**",
          "other": "**written by another language model**"}


def section_tools(r: AssistantResults) -> list[str]:
    out = ["## 9. Tools: this computer and the web", ""]
    d = r.tools
    if d is None:
        return [*out, "*(no results: `soundspy evaluate tools`)*", ""]
    day = r.dates("tools/metrics.json")
    rows = []
    for split, part in (d.get("routing") or {}).items():
        for system, name in (("model", "model alone"), ("hybrid", "hybrid router")):
            s = part["systems"][system]
            c = s["by_class"]
            rows.append([SPLITS[split], f"{part['questions']} × {part['runs']}", name,
                         pct(s["accuracy"]), pct(c["system"]), pct(c["search"]), pct(c["direct"]),
                         pct(s["by_rule"])])
    if rows:
        out += ["### The right tool", "", "Rules decide the clear questions (no model is asked), "
                "the language model the others.", "",
                *table(["questions", "n", "", "right", "this computer", "web search", "no tool",
                        "decided by a rule"], rows), "",
                source("soundspy evaluate tools --part routing --split test   # dev, other",
                       day=day, data="`configs/assistant/routing_eval.yaml`",
                       references="the right tool, written down with each question"), ""]
    if s := d.get("system"):
        out += ["### Answers about this computer", "",
                f"{s['questions']} questions × {s['runs']}: **{pct(s['correct'])}** of the answers "
                f"contain the value the tool read at that moment; {s['private']} results or "
                "answers with an address, a user name or a network name.", "",
                source("soundspy evaluate tools --part system", day=s["run"][:10],
                       data="`configs/assistant/system_eval.yaml`, this laptop",
                       references="automatic: the tool's own reading"), ""]
    if s := d.get("search"):
        f, a = s["facts"], s["absent"]
        checked = (f"checked by the owner on {s['checked_by_owner']}" if s["checked_by_owner"]
                   else "**not yet checked by the owner**")
        out += ["### Answers from the web", "",
                *table([f"{s['questions']} questions", ""], [
                    ["**correct, and a cited page says so**",
                     f"**{pct(s['correct_and_grounded'])}**"],
                    [f"facts that exist ({f['questions']}): correct", pct(f["correct"])],
                    ["… of the correct ones, a cited page says so", pct(f["grounded"])],
                    ["… at least one source cited", pct(f["cites"])],
                    [f"things that do not exist ({a['questions']}): the answer says so",
                     pct(a["correct"])],
                    ["figures found on no page (the program replaces them by \"the sources don't "
                     "state this\")", str(len(s["unfounded_ids"]))]]), "",
                source("soundspy evaluate tools --part search", day=s["run"][:10],
                       data="`configs/assistant/search_eval.yaml`, the real internet "
                            f"({', '.join(f'{k} {n}' for k, n in s['services'].items())} searches)",
                       references=f"looked up on {s['recorded']}, {checked}"), ""]
    timed = [(title, d[key]["time"]) for key, title in
             (("system", "this computer"), ("search", "web search, nothing stored")) if d.get(key)]
    if timed:
        out += ["### Time, from the question as text to the end of the answer", "",
                *table(["", "writing the query (s)", "searching (s)", "reading pages (s)",
                        "first word (s)", "done: median (s)", "95 % (s)"],
                       [[title, *(f"{t['stages'][k]:.2f}" if k in t["stages"] else "–"
                                  for k in ("query_s", "search_s", "read_s")),
                         f"{t['first_s']:.2f}", f"{t['done_s']:.2f}", f"{t['done_p95_s']:.2f}"]
                        for title, t in timed]), "",
                source("soundspy evaluate tools --fresh", day=day, data="the same questions"), ""]
    return out


# --- voice --------------------------------------------------------------------------------------


def section_voice(r: AssistantResults) -> list[str]:
    out = ["## 10. Voice", ""]
    if r.voices:
        kokoro, piper = r.voices["kokoro"], r.voices["piper"]
        rows = [["**Kokoro-82M (used)**", f"{kokoro['speed']['rtf']:.2f}",
                 f"{kokoro['speed']['rtf_worst']:.2f}", "Apache-2.0"]]
        rows += [[f"Piper {name}", f"{v['rtf']:.2f}", f"{v['rtf_worst']:.2f}", "GPL-3.0 (engine)"]
                 for name, v in piper.items()]
        out += ["Computing time on the processor per second of speech (the graphics card is full). "
                "Kokoro is the slowest, but below 1 it keeps ahead of what is being heard. It was "
                "chosen for its sound (livelier, less hiss) and its licence: the model and all "
                "its voices are Apache-2.0.", "",
                *table(["voice", "computing per second of speech (s)", "worst sentence", "licence"],
                       rows), "",
                source("soundspy evaluate voice --part speed   # Kokoro only",
                       day=r.dates("tts/metrics.json"),
                       data="16 sentences, each said once (a repeated one is faster)"), "",
                "Piper was measured in an environment outside the project, because of its licence.",
                ""]
    if s := r.speed:
        out += [f"Kokoro measured again with the final version ({s['date']}): {s['rtf']:.2f} s, "
                f"worst sentence {s['rtf_worst']:.2f}.", ""]
    if e := r.echo:
        on, off = e["with_guard"], e["without_guard"]
        out += ["**The microphone hears the loudspeakers.** The button was pressed while the "
                f"assistant spoke aloud and nobody else did ({e['date']}, the laptop's own "
                f"speakers and microphone): with the guard {on['became_a_question']} of "
                f"{on['presses']} recordings became a question, without it "
                f"{off['became_a_question']} of {off['presses']}. From the button to silence: at "
                f"most about {e['button_to_silence_ms']} ms.", ""]
    return out if len(out) > 2 else [*out, "*(no results: `soundspy evaluate voice`)*", ""]


# --- the whole app: times and resources ---------------------------------------------------------

STAGES = (("recognition_s", "(the recognition itself takes)"),
          ("text_s", "the recognised text appears"),
          ("first_word_s", "the first word of the answer is written"),
          ("done_s", "the answer is complete"),
          ("first_spoken_word_s", "the first word is heard"))


def _spread(s: dict[str, float] | None, digits: int = 2) -> list[str]:
    return ["–"] * 3 if not s else [f"{s[k]:.{digits}f}" for k in ("median", "p95", "max")]


def section_times(r: AssistantResults) -> list[str]:
    out = ["## 11. Response times and resources", ""]
    if r.soak is None:
        return [*out, "*(no results: `soundspy soak --app`)*", ""]
    s, q = r.soak["summary"], r.soak["summary"].get("questions") or {}
    day = r.soak["time"][:10]
    command = f"soundspy soak --app --minutes {r.soak['minutes']:g}"
    if q:
        out += ["Seconds **from letting go of the button**. The owner's recorded prompts were "
                f"played into the running app: {q['asked']} questions about this computer and of "
                "general knowledge, with spoken answers.", "",
                *table(["until …", "median (s)", "95 % (s)", "longest (s)"],
                       [[title, *_spread(q.get(key))] for key, title in STAGES]), "",
                "![From the button to the spoken answer](figures/response_times.png)", ""]
        if q.get("tokens_per_s") and q.get("voice_rtf"):
            out += [f"The model writes {q['tokens_per_s']['median']:.0f} tokens per second. The "
                    f"voice computes {q['voice_rtf']['median']:.2f} s per second of speech; "
                    f"{q['late_pieces']} of {q['pieces']} spoken pieces came later than the one "
                    "before had ended (a short pause between two sentences).", ""]
        out += [source(command, day=day, data="the owner's recorded prompts, quiet take; web "
                                              "questions are timed in section 9"), ""]
    rows = []
    for mode, title in (("semantic", "Sound Focus (Hybrid, Speech)"),
                        ("assistant", "Assistant, spoken answers")):
        if m := s.get(mode):
            cpu = m["cpu_percent"]
            rows.append([title, f"{m['card_mb'][-1]:.0f} / {m['card_peak_mb']:.0f}",
                         f"{m['ram_mb'][-1]:.0f}", f"{m['ollama_mb'][-1]:.0f}",
                         f"{cpu['median']:.0f} / {cpu['p95']:.0f} %",
                         f"{m['start_s']['median']:.1f} / {m['start_s']['max']:.1f}"])
    out += ["**What each mode takes**", "",
            *table(["mode", "graphics card, at the end / peak (MB)", "Sound Spy's memory (MB)",
                    "Ollama's memory (MB)", "processor, median / 95 % (100 % = one of 12 threads)",
                    "start of the mode, median / longest (s)"], rows), "",
            source(command, day=day, data=f"{r.soak['minutes']:g} minutes, the modes in turn"), ""]
    return out


# --- the experiment that joins both halves ------------------------------------------------------

KINDS = {"music": "music", "babble": "people talking", "room_music": "the owner's music",
         "all": "all noises"}
MEASURES = {"wer": "word errors", "understood": "right way", "correct": "right answer"}


def _condition(name: str) -> tuple[str, str]:
    kind, _, ratio = name.partition(" ")
    return KINDS.get(kind, kind), ratio.replace("-", "−")


def _points(value: float) -> str:
    return fmt(100 * value, "{:+.1f}")


def _change(d: dict[str, float]) -> str:
    value = _points(d["difference"])
    if d["low"] > 0 or d["high"] < 0:
        value = f"**{value}**"
    return f"{value} ({_points(d['low'])} … {_points(d['high'])})"


def section_e2e(r: AssistantResults) -> list[str]:
    out = ["## 12. Does Sound Focus help the assistant in noise?", ""]
    d = r.e2e
    if d is None or not d.get("answered"):
        return [*out, "*(no results: `soundspy evaluate e2e`)*", ""]
    s, chosen = d["summary"], d["configured"]
    systems = s["systems"]
    note = source("soundspy evaluate e2e", day=d["recognised"][:10],
                  data=f"{d['recordings']} recordings: {d['prompts']} prompts of the owner × "
                       f"{d['draws']} noises per kind and ratio (the test split's music and people "
                       "talking, the owner's music recorded in the room)",
                  references="the prompts as read; what is right was written down before the first "
                             "run (`configs/assistant/e2e_eval.yaml`), not checked by the owner")
    out += ["The same recordings go through the assistant's whole chain (recognition → router → "
            f"tools → {d['model']}) once as the microphone heard them and once through Sound "
            "Focus's speech enhancement, as the app does it (10 dB). 20 dB is there for contrast. "
            "Nothing was tuned on these results.", "",
            "- **word errors**: of all words said;",
            "- **right way**: the question went to the right place (this computer, the web, or "
            "neither);",
            f"- **right answer**: for the {d['checkable']} of {d['prompts']} prompts whose answer "
            "can be checked automatically: the value read on this computer, or the key facts. The "
            "web search is replaced by a stand-in.", "",
            "![Word errors and right answers against the noise](figures/e2e_noise.png)", "",
            *table(["speech to noise", *(f"{m}: {_enhancement(x)}" for m in MEASURES.values()
                                         for x in systems)],
                   [[_condition(name)[1] or name,
                     *(pct(cells[x][k], 1 if k == "wer" else 0) for k in MEASURES
                       for x in systems)]
                    for name, cells in s["conditions"].items()
                    if name == "clean" or name.startswith("all ")]), "", note, "",
            "**What the enhancement changes** (10 dB against the raw microphone), in percentage "
            "points with 95 % intervals over the prompts; **bold** where the interval does not "
            "contain 0:", "",
            *table(["noise", "speech to noise", *MEASURES.values()],
                   [[*_condition(name), *(_change(c[chosen][k]) for k in MEASURES)]
                    for name, c in s["differences"].items()]), "", note, ""]
    if web := d.get("web"):
        out += [f"**Web questions with the real search** at {web['snr_db']:+g} dB:", "",
                *table(["noise", "system", "heard", "right, and a cited page says so"],
                       [[KINDS.get(x["kind"], x["kind"]), _enhancement(x["system"]),
                         x["heard"] or "(nothing)", "yes" if x["good"] else "no"]
                        for x in web["rows"]]), "",
                source("soundspy evaluate e2e --part web", day=web["run"][:10],
                       data="3 prompts, one noise of each kind",
                       references=f"looked up on {web['recorded']}, not checked by the owner"), ""]
    return [*out, *conclusion(s, chosen), ""]


def conclusion(summary: dict[str, Any], chosen: str) -> list[str]:
    """In words, from the intervals: where it helps, where it hurts, where nothing can be shown."""
    out = ["**Read from the intervals:**", ""]
    for key, title in MEASURES.items():
        found: dict[bool, list[str]] = {True: [], False: []}
        for name, cells in summary["differences"].items():
            d = cells[chosen][key]
            if d["low"] > 0 or d["high"] < 0:
                better = d["difference"] < 0 if key == "wer" else d["difference"] > 0
                found[better].append(" ".join(_condition(name)).strip())
        out.append(f"- *{title}*: better with the enhancement for "
                   f"{'; '.join(found[True]) or 'no condition'}; worse for "
                   f"{'; '.join(found[False]) or 'no condition'}; elsewhere no difference can be "
                   "shown.")
    return out


# --- robustness ---------------------------------------------------------------------------------


def _first_last(values: list[float]) -> str:
    return f"{values[0]:.0f} → {values[-1]:.0f}"


def section_robustness(r: AssistantResults) -> list[str]:
    out = ["## 13. Robustness", ""]
    if r.cases:
        out += ["What can go wrong in front of an audience, tried on the real app:", "",
                *table(["case", "result", "what happens, what was changed"],
                       [[c["case"], c["result"], c["what"]] for c in r.cases["cases"]]), "",
                source(None, day=r.cases["date"], data="this laptop, the real app; where a failure "
                       "was simulated, the text says so"), ""]
    if d := r.soak:
        s, rows = d["summary"], []
        for mode, title in (("semantic", "Sound Focus"), ("assistant", "Assistant")):
            if m := s.get(mode):
                rows.append([title, str(m["periods"]),
                             str(m["underruns"]) if mode == "semantic" else "–", str(m["dropped"]),
                             fmt(m["rtf_p95_max"], "{:.2f}"), _first_last(m["ram_mb"]),
                             _first_last(m["ollama_mb"]), _first_last(m["card_mb"])])
        q = s.get("questions") or {}
        out += [f"### {d['minutes']:g} minutes, changing the mode every {d['turn_minutes']:g}", "",
                "Sound Focus with the microphone, Hybrid, Speech, Listen on but muted; the "
                f"assistant with {q.get('asked', 0)} recorded questions, one every half minute, "
                f"answers spoken {'aloud' if d.get('aloud') else 'at no volume'}. Memory: at the "
                "end of the mode's first → last turn.", "",
                *table(["mode", "turns", "underruns", "dropped blocks", "RTF p95 (worst)",
                        "Sound Spy (MB)", "Ollama (MB)", "graphics card (MB)"], rows), "",
                f"Questions refused: {q.get('refused', 0)}; answers with an error: "
                f"{q.get('errors', 0)}; warnings of the app: {s.get('problems', 0)}.", "",
                "![Memory during the soak](figures/soak_memory.png)", "",
                source(f"soundspy soak --app --minutes {d['minutes']:g}", day=d["time"][:10]), ""]
    if d := r.switches:
        b, a = d["before"], d["after"]
        out += [f"### {d['count']} mode changes as fast as possible", "",
                f"Start, stop after 0–3 s, start the other mode; {d['second_start_refused']} times "
                "Start was pressed twice (refused, as it should be). "
                f"{d['seconds']:.0f} s in all; starting and stopping took at most "
                f"{d['slowest_s']:.1f} s. Afterwards both modes started and a question was "
                "answered.", "",
                *table(["", "before", "after"], [
                    ["graphics card (MB)", f"{b['card_mb']:.0f}", f"{a['card_mb']:.0f}"],
                    ["Sound Spy's memory (MB)", f"{b['ram_mb']:.0f}", f"{a['ram_mb']:.0f}"],
                    ["threads", str(b["threads"]), str(a["threads"])]]), "",
                source("soundspy soak --app switches", day=d["time"][:10]), ""]
    if d := r.turns:
        out += [f"### A conversation of {d['turns']} questions", "",
                f"All {d['stored']} turns are stored, {d['not_done']} answers failed. The model "
                f"read at most {d['prompt_tokens_max']} tokens for an answer (it can hold 8,192; "
                "older turns are left out). First word: median "
                f"{d['first_word_s']['median']:.2f} s over all, "
                f"{d['first_word_last_10_s']['median']:.2f} s over the last ten. The transcript: "
                f"Markdown in {d['files']['md']['seconds']:.1f} s, PDF in "
                f"{d['files']['pdf']['seconds']:.1f} s.", "",
                source("soundspy soak --app turns", day=d["time"][:10]), ""]
    return out if len(out) > 2 else [*out, "*(no results: `soundspy soak --app`)*", ""]


NEGATIVE = (
    "**Sound Focus's own settings for speech recognition (step 09)**: what sounds best to a person "
    "(20–40 dB, gate) gave Whisper *more* errors than the untouched microphone; the assistant uses "
    "10 dB without a gate (section 7).",
    "**Names given to every recognition (step 12)**: Whisper then recited the list for 156 of 160 "
    "recordings of plain noise and made 8.6 % instead of 6.1 % errors in noise; now only a second "
    "look uses them (section 7).",
    "**The language model alone choosing the tool (step 11)**: about two of the 40 test questions "
    "went without the tool they need; clear rules before the model are faster and missed none "
    "(section 9).",
    "**DuckDuckGo as the search service (step 11)**: it answers programs with a test for humans. "
    "It was dropped rather than tricked.",
    "**The half-precision voice (step 12)**: as fast, but 30 of 270 real sentences came out as "
    "silence.",
)

LIMITATIONS = (
    "**The language model is small** (4 billion parameters, to fit on the card): general knowledge "
    "can be wrong, and only web answers are checked against their sources.",
    "**Only figures are checked against the pages**, not names or conclusions: the end-to-end run "
    "found a wrong race winner with a source mark (section 12).",
    "**A misheard question is answered with confidence**: \"Cluj\" heard as \"Queens\" gave the "
    "weather in Queens. The assistant does not ask back; the page shows what it heard.",
    "**Ollama keeps old prompts in memory** (up to 8 GB) unless `LLAMA_ARG_CACHE_RAM=0` is set for "
    "it; without the setting the app reloads the model above 4 GB, and a question asked then waits "
    "about 9 s.",
    "**The free web search has an unpublished daily limit**; after it only Wikipedia is asked, "
    "which is weak on prices, news and versions.",
    "**Names** outside the list in `configs/asr/default.yaml` may be misheard.",
    "**Every voice counts**: another person talking next to the laptop is recognised too, and the "
    "enhancement cannot remove them (section 12, people talking).",
    "**English only**, push-to-talk, one question at a time.",
)


# --- figures ------------------------------------------------------------------------------------


def _noise_figure(plt, path: Path, panels, labels: list[str], title: str) -> Path:
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.4))
    for ax, (name, series, above, top) in zip(axes, panels, strict=True):
        style(ax, grid="y")
        lines(ax, range(len(labels)), series, "{:.0f}", above)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-0.35, len(labels) - 0.65)
        # a value written under its point needs room there when the point is near zero
        low = any(v is not None and v < 0.08 * top
                  for (_, values, _), up in zip(series, above, strict=True) if not up
                  for v in values)
        ax.set_ylim(-0.09 * top if low else 0, top)
        ax.set_title(name, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("speech to noise")
    handles, names = axes[0].get_legend_handles_labels()
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.legend(handles, names, frameon=False, fontsize=9, ncol=len(names), loc="upper center",
               bbox_to_anchor=(0.5, 0.02))
    save(fig, path)
    plt.close(fig)
    return path


def _percent(cells: dict, names: list[str], system: str, key: str) -> list[float | None]:
    return [None if cells[n][system][key] is None else 100 * cells[n][system][key] for n in names]


def figures(r: AssistantResults, folder: Path) -> list[Path]:
    plt, made = pyplot(), []
    if a := r.asr:
        ratios = [c.split(" ", 1)[1] for c in a["summary"] if c.startswith("music ")]
        panels = []
        for kind, title in (("music", "music: word errors (%)"),
                            ("background", "other sounds: word errors (%)")):
            names = [*(f"{kind} {x}" for x in ratios), "clean"]
            panels.append((title, [(_enhancement(s), _percent(a["summary"], names, s, "wer"), c)
                                   for s, c in (("raw", SERIES[1]), (a["chosen"], SERIES[0]))],
                           (True, False), 36))
        made.append(_noise_figure(plt, folder / "asr_noise.png", panels,
                                  [*(x.replace("-", "−") for x in ratios), "clean"],
                                  "Recognition of read speech in noise (test set)"))
    if r.e2e and r.e2e.get("answered"):
        s = r.e2e["summary"]
        names = [*(n for n in s["conditions"] if n.startswith("all ")), "clean"]
        pairs = (("raw", SERIES[1]), (r.e2e["configured"], SERIES[0]))
        panels = [(title, [(_enhancement(x), _percent(s["conditions"], names, x, key), c)
                           for x, c in pairs], above, top)
                  for key, title, above, top in (
                      ("wer", "word errors (%)", (True, False), 36),
                      ("correct", "right answer (%)", (False, True), 108))]
        made.append(_noise_figure(plt, folder / "e2e_noise.png", panels,
                                  [n.removeprefix("all ").replace("-", "−") for n in names],
                                  "The owner's questions in noise, all noises together"))
    if q := ((r.soak or {}).get("summary") or {}).get("questions"):
        shown = [(title, q[key]) for key, title in STAGES[1:] if q.get(key)]
        fig, ax = plt.subplots(figsize=(7, 2.6))
        style(ax)
        hbars(ax, [t for t, _ in shown], [("median", [v["median"] for _, v in shown], SERIES[0]),
                                          ("95 %", [v["p95"] for _, v in shown], SERIES[1])],
              "{:.2f}")
        ax.set_xlim(0, max(v["p95"] for _, v in shown) * 1.15)
        ax.set_xlabel("seconds after letting go of the button")
        ax.set_title("A spoken question", loc="left", fontsize=11, color=INK)
        ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.25))
        path = folder / "response_times.png"
        save(fig, path)
        plt.close(fig)
        made.append(path)
    if r.soak and r.soak.get("samples"):
        made.append(_memory_figure(plt, r.soak, folder / "soak_memory.png"))
    return made


def _memory_figure(plt, soak: dict[str, Any], path: Path) -> Path:
    rows = [x for x in soak["samples"] if x.get("card_mb") is not None]
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 4.0), sharex=True)
    minutes = [x["t_s"] / 60 for x in rows]
    for ax, key, title, colour in ((axes[0], "card_mb", "graphics card (MB)", SERIES[0]),
                                   (axes[1], "ram_mb", "Sound Spy's memory (MB)", SERIES[2])):
        style(ax, grid="y")
        ax.plot(minutes, [x[key] for x in rows], color=colour, linewidth=2.0)
        ax.set_ylim(0, max(x[key] for x in rows) * 1.25)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        for p in soak["periods"]:
            at = p["t_s"] / 60
            ax.axvline(at, color=AXIS, linewidth=0.8, zorder=1)
            if ax is axes[0]:
                ax.annotate("Focus" if p["mode"] == "semantic" else "Assistant", (at, 1.0),
                            xycoords=("data", "axes fraction"), xytext=(3, -3),
                            textcoords="offset points", va="top", fontsize=7, color=INK2)
    axes[1].set_xlabel("minutes")
    axes[1].set_xlim(0, max(minutes, default=1.0))
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    save(fig, path)
    plt.close(fig)
    return path
