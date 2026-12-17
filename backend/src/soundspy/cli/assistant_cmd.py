"""``soundspy assistant``: things to do around the voice assistant (step 12).

    soundspy assistant warm-cache [--file configs/assistant/demo_questions.txt]

``warm-cache`` asks the demonstration's questions once, on the day of the demonstration, so that
their searches and pages are stored (``assistant/warm.py``). Run it with Sound Spy closed or in
Assistant mode; it needs Ollama and the internet.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

NAME = "assistant"
HELP = "the voice assistant: store the searches of the demonstration's questions"


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(NAME, help=HELP, description=HELP)
    actions = parser.add_subparsers(dest="action", metavar="<action>", required=True)
    warm = actions.add_parser("warm-cache", help="ask the demonstration's questions once, so that "
                                                 "their searches are stored for a day")
    warm.add_argument("--file", type=Path, default=None,
                      help="one question per line (default: configs/assistant/demo_questions.txt)")
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    from soundspy.assistant.warm import Warmed, read_questions, warm_cache
    from soundspy.config import ConfigError, load_config
    from soundspy.llm import models
    from soundspy.llm.base import LLMError

    def show(w: Warmed) -> None:
        how = f'"{w.query}" ({w.service})' if w.query and w.service else \
            "no web search needed" if w.ok else "the search failed"
        print(f"{'ok' if w.ok else '--'}  {w.question}\n    {how}, {w.answer.total_s:.1f} s\n"
              f"    {' '.join((w.answer.text or w.answer.error or '').split())[:200]}", flush=True)

    try:
        config = load_config()
        if config.tools is None or config.llm is None:
            raise ConfigError("the assistant has no tools or no language model")
        questions = read_questions(args.file or config.tools.evaluation.demo)
        client = models.make_client(config)
        was_loaded = client.loaded() is not None  # by the app, which still needs it then
        models.load_model(config)
        try:
            results = warm_cache(config, questions, client, on_result=show)
        finally:
            if not was_loaded:
                models.unload_model(config)
    except (ConfigError, LLMError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    stored = [w for w in results if w.query and w.ok]
    hours = 24 * config.tools.web.cache_days
    print(f"\n{len(stored)} searches stored for {hours:g} hours.")
    if any(w.limited for w in results):
        print("The search service's free limit is reached for now: some results are from "
              "Wikipedia only. Run the command again later for better ones.")
    return 0 if all(w.ok for w in results) else 1
