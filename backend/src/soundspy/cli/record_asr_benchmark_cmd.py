"""``soundspy record-asr-benchmark``: read the prompts aloud for the real-room ASR benchmark.

    soundspy record-asr-benchmark [--parts quiet music] [--session ID] [--notes "..."]

Shows the 40 prompts of ``configs/asr/prompts.txt`` one by one, first for a **quiet** room, then
again with **music** playing from the phone. For every prompt: Enter, read it aloud, Enter. The
two key presses play the part of pressing and releasing push-to-talk; the microphone records the
whole time (see ``training/real_asr.py`` for why). Other keys before reading:

    r = read the previous prompt again (the new reading replaces it)
    s = skip this prompt          q = end this part (what was read is kept)

``--session`` continues a session, e.g. to record the music part another day. Score it with
``soundspy evaluate asr --benchmark real --session ID [--role tuning|held-out]``.
"""

from __future__ import annotations

import argparse
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from soundspy.cli.common import (
    USER_ERRORS,
    add_profile_arguments,
    fail,
    load_profile,
    print_device_line,
)
from soundspy.cli.record_dataset_cmd import new_session_id
from soundspy.config import AppConfig
from soundspy.io.base import AudioSource
from soundspy.io.storage import RecordingWriter
from soundspy.training.real_asr import PARTS, Prompt, benchmark_root, prompts_path, read_prompts

NAME = "record-asr-benchmark"
HELP = "read the prompts aloud (quiet room, then music) for the speech recognition benchmark"

ROOMS = {
    "quiet": "a quiet room: no music, nobody else talking",
    "music": "play music from the phone at a normal listening level, about a metre away, and "
             "keep it playing",
}


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(NAME, help=HELP, description=HELP)
    add_profile_arguments(parser)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    parser.add_argument("--session", default=None,
                        help="add the parts to an existing session (default: a new one)")
    parser.add_argument("--notes", default="", help="notes stored with the recordings")
    parser.set_defaults(handler=run)


class ContinuousTake:
    """Writes everything the source delivers to one recording, on its own thread;
    :attr:`frames` is the position now."""

    def __init__(self, source: AudioSource, writer: RecordingWriter, chunk_frames: int) -> None:
        self.source, self.writer = source, writer
        self.chunk_frames = chunk_frames
        self.error: Exception | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="soundspy-take", daemon=True)

    def start(self) -> None:
        self._thread.start()

    @property
    def frames(self) -> int:
        if self.error is not None:
            raise self.error
        return self.writer.frames

    def _run(self) -> None:
        try:
            for chunk in self.source.chunks(self.chunk_frames):
                if self._stop.is_set():
                    break
                self.writer.write(chunk)
        except Exception as exc:  # noqa: BLE001 - raised again where the position is asked for
            self.error = exc

    def finish(self) -> Path:
        self._stop.set()
        self._thread.join(timeout=5.0)
        return self.writer.close()


def read_part(prompts: Sequence[Prompt], position: Callable[[], int],
              ask: Callable[[str], str], marks: dict[int, dict[str, Any]]) -> None:
    """The dialogue of one part; fills ``marks`` (prompt number -> mark) as it goes, so an
    interruption keeps what was read."""
    i = 0
    while i < len(prompts):
        prompt = prompts[i]
        print(f"\n[{i + 1}/{len(prompts)}]  {prompt.text}")
        try:
            key = ask("   Enter, then read it aloud (r=previous again, s=skip, q=end) > "
                      ).strip().lower()
            if key == "q":
                break
            if key == "s":
                i += 1
                continue
            if key == "r":
                i = max(0, i - 1)
                continue
            if key:
                print(f"   unknown key {key!r}")
                continue
            start = position()
            ask("   ... reading: Enter when you have finished > ")
        except EOFError:
            break
        marks[prompt.number] = {"prompt": prompt.number, "text": prompt.text, "start": start,
                                "stop": position()}
        i += 1


def record_session(config: AppConfig, source: AudioSource, prompts: Sequence[Prompt],
                   parts: Sequence[str], *, session: str, notes: str = "",
                   profile: str | None = None, ask: Callable[[str], str] = input) -> list[Path]:
    """Record ``parts`` with an open ``source``; returns the WAVs."""
    folder = benchmark_root(config) / session
    print(f"Session {session} -> {folder}")
    saved = []
    for part in parts:
        if (folder / f"{part}.wav").exists():
            raise ValueError(f"{part} is already recorded in {folder}: start a new session, or "
                             "delete the file first")
        print(f"\n== {part}: {ROOMS[part]}.\n   {len(prompts)} prompts, about five minutes. "
              "Read them as you would ask them.")
        try:
            if ask("   Enter when the room is ready (s = skip this part) > "
                   ).strip().lower() == "s":
                continue
        except EOFError:
            break
        extra: dict[str, Any] = {"asr_benchmark_session": session, "part": part, "marks": []}
        writer = RecordingWriter(folder, source.sample_rate, source.num_channels, label=part,
                                 notes=notes, profile=profile, metadata=source.describe(),
                                 stem=part, extra=extra)
        take = ContinuousTake(source, writer, config.engine.chunk_frames(source.sample_rate))
        marks: dict[int, dict[str, Any]] = {}
        take.start()
        try:
            read_part(prompts, lambda t=take: t.frames, ask, marks)
        finally:  # also after Ctrl+C: the sidecar is written with what was marked
            writer.extra["marks"] = [marks[number] for number in sorted(marks)]
            path = take.finish()
        saved.append(path)
        print(f"\nSaved {path} ({len(writer.extra['marks'])} prompts, "
              f"{writer.duration_s / 60:.1f} min)")
    if saved:
        print("\nScore it with:\n"
              f"   soundspy evaluate asr --benchmark real --session {session} --role held-out")
    return saved


def run(args: argparse.Namespace) -> int:
    from soundspy.io.devices import resolve_input
    from soundspy.io.mic_source import MicSource

    try:
        config, profile = load_profile(args)
        prompts = read_prompts(prompts_path(config))
        resolved = resolve_input(profile)
        print_device_line(resolved)
        session = args.session or new_session_id()
        for part in args.parts:  # a fresh stream per part: nothing queues up between them
            with MicSource(resolved, config.capture) as mic:
                record_session(config, mic, prompts, [part], session=session, notes=args.notes,
                               profile=resolved.profile_name)
    except (*USER_ERRORS, ValueError, RuntimeError) as exc:
        return fail(exc)
    except KeyboardInterrupt:
        print("\nInterrupted (what was read so far is saved).")
        return 130
    return 0
