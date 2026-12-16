"""``soundspy llm``: the assistant's language model in Ollama (step 10).

    soundspy llm status              is Ollama running, where is the model, is it on the card
    soundspy llm pull [--model KEY]  install the configured model (or another of llm.models)
    soundspy llm ask "What is a GPU?"   one question on the command line

``status`` ends with exit code 1 and the exact commands when something is missing.
"""

from __future__ import annotations

import argparse
import sys

NAME = "llm"
HELP = "the assistant's language model: status, installation, one question"


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(NAME, help=HELP, description=HELP)
    actions = parser.add_subparsers(dest="action", metavar="<action>", required=True)
    actions.add_parser("status", help="what is installed, where, and what is loaded")
    pull = actions.add_parser("pull", help="install the language model (download once)")
    pull.add_argument("--model", default=None, help="a key of llm.models (default: llm.model)")
    ask = actions.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    ask.add_argument("--model", default=None)
    parser.set_defaults(handler=run)


def _progress():
    shown = [""]

    def show(what: str, share: float | None) -> None:
        line = what if share is None else f"{what}  {share:4.0%}"
        if line == shown[0]:
            return
        if sys.stdout.isatty():
            print(f"\r{line:<70}", end="", flush=True)
        elif what != shown[0].split("  ")[0]:
            print(what, flush=True)
        shown[0] = line

    return show


def _status(config) -> int:
    from soundspy.llm import models

    spec = config.llm.models[config.llm.model]
    found = models.status(config)
    print(f"Ollama        : {'version ' + found.version if found.version else 'not running'} "
          f"({config.llm.host})")
    print(f"model         : {spec.title} (in Ollama: {spec.name}; licence: {spec.license})")
    if found.files:
        print(f"stored in     : {found.files[0].parent}")
    if found.loaded:
        share = models.gpu_share(found.loaded) or 0.0
        print(f"in memory     : {found.loaded.get('size', 0) / 2**20:.0f} MB, {share:.0%} on the "
              f"graphics card, context {found.loaded.get('context_length', '?')} tokens")
    elif found.state == "ready":
        print("in memory     : no (it is loaded when the assistant starts)")
    lines = models.advice(config, found)
    if lines:
        print()
        print("\n".join(lines))
        return 1
    print("ready")
    return 0


def run(args: argparse.Namespace) -> int:
    from soundspy.config import ConfigError, load_config
    from soundspy.llm import models
    from soundspy.llm.base import LLMError

    try:
        config = load_config()
        if getattr(args, "model", None) and args.model not in config.llm.models:
            raise ConfigError(f"unknown model {args.model!r}; models: {sorted(config.llm.models)}")
        if args.action == "status":
            return _status(config)
        if args.action == "pull":
            spec = models.ensure_model(config, args.model, progress=_progress())
            print(f"\n{spec.title} is installed as {spec.name}")
            found = models.status(config)
            if args.model in (None, config.llm.model) and (lines := models.advice(config, found)):
                print("\n".join(lines))
            return 0
        from soundspy.assistant.agent import Agent
        from soundspy.assistant.memory import Conversation

        agent = Agent(models.make_client(config, args.model), config.llm)
        answer = agent.answer(Conversation(config.llm.system_prompt), args.question,
                              lambda piece: print(piece, end="", flush=True))
        print()
        if answer.error:
            print(f"error: {answer.error}", file=sys.stderr)
            return 1
        r = answer.record()
        print(f"[{r['model']}: first word {r['timings']['first_token_s']} s, "
              f"{r['timings']['tokens_per_s']} tokens/s, {r['tokens']['answer']} tokens]")
        return 0
    except (ConfigError, LLMError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
