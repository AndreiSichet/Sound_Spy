"""``soundspy doctor``: is everything there that Sound Spy needs? (step 13, ``soundspy/doctor.py``)

    soundspy doctor              every check; about a gigabyte of model files is verified
    soundspy doctor --quick      without verifying the files' contents
    soundspy doctor --search     also one real web search: are free searches left for today?
    soundspy doctor --offline    no request to the internet

Prints what to do about every warning and error. Exit code 1 if there is an error. ``soundspy app``,
and so ``start.ps1``, makes the checks of ``--quick --offline --brief`` before it starts the server.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

NAME = "doctor"
HELP = "check microphone, graphics card, models, Ollama, disks and internet; says how to fix them"

MARKS = {"ok": "OK     ", "warning": "WARNING", "error": "ERROR  "}
COLORS = {"ok": "32", "warning": "33", "error": "31"}


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(NAME, help=HELP, description=HELP)
    parser.add_argument("--quick", action="store_true", help="do not verify the files' contents")
    parser.add_argument("--offline", action="store_true", help="make no request to the internet")
    parser.add_argument("--search", action="store_true", help="make one real web search")
    parser.add_argument("--brief", action="store_true", help="print only warnings and errors")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.set_defaults(handler=run)


def report(checks, *, brief: bool = False, color: bool = False) -> str:
    lines = []
    width = max((len(c.title) for c in checks), default=0)
    for c in checks:
        if brief and c.state == "ok":
            continue
        mark = f"\033[{COLORS[c.state]}m{MARKS[c.state]}\033[0m" if color else MARKS[c.state]
        lines.append(f"{mark}  {c.title:<{width}}  {c.text}")
        lines += [f"{'':9}  -> {step}" for step in c.fix if c.state != "ok"]
    problems = {s: sum(c.state == s for c in checks) for s in ("error", "warning")}
    if not any(problems.values()):
        lines.append("All checks passed.")
    elif not brief:
        lines.append("")
        lines.append(", ".join(f"{n} {s}{'' if n == 1 else 's'}" for s, n in problems.items() if n)
                     + f"; {sum(c.state == 'ok' for c in checks)} of {len(checks)} checks are OK")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    from soundspy import doctor
    from soundspy.config import ConfigError, load_config
    from soundspy.user_settings import apply_user_settings

    try:
        config = apply_user_settings(load_config())
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    started = time.perf_counter()
    checks = doctor.run_checks(config, checksums=not args.quick, network=not args.offline,
                               search=args.search)
    if args.json:
        print(json.dumps([c.as_dict() for c in checks], indent=2, ensure_ascii=False))
    else:
        print(report(checks, brief=args.brief, color=sys.stdout.isatty()))
        if not args.brief:
            print(f"({time.perf_counter() - started:.1f} s)")
    return 1 if doctor.worst(checks) == doctor.ERROR else 0
