"""Is a recognition result speech at all? (step 09)

Whisper always tries to write something: for a cough, a door or plain noise it returns nothing,
or one of a few phrases that end many of the videos it was trained on ("Thank you.", "you").
Such a result must not become a question. The model gives two hints: ``no_speech_prob`` and
``avg_logprob``. A result is rejected when

* the text has fewer than ``min_chars`` letters or digits (``"empty"``);
* the model thinks there was no speech **and** is unsure of its words: ``no_speech_prob`` above
  and ``avg_logprob`` below their thresholds (``"no_speech"``; either alone also happens on
  quiet or mumbled speech);
* the model merely doubts that there was speech (``no_speech_prob`` above ``doubt``, lower) and
  the whole text is a known noise phrase (``"noise_phrase"``) or one piece repeated over and
  over (``"repeated"``: "Okay. Okay. Okay. Okay."). A clearly spoken "Thank you" or "No, no, no"
  passes.

Repetition has its own rule because the model is very *sure* of the words of such a loop, so
``avg_logprob`` does not show it: before it, 20 % of the recordings of background noise alone
were accepted on dev-clean, with it 3 %; on other noises than the rule was written for 15 % and
3 % (step 09). Of 2,400 recordings of speech it rejected three, all of them recognised as a loop.

The thresholds are in ``configs/asr/default.yaml``, ``reject``.
"""

from __future__ import annotations

import re

from soundspy.asr.base import Transcript
from soundspy.config import AsrRejectConfig

# One piece of text three times or more in a row, the shortest such piece first.
_LOOP = re.compile(r"(.{1,80}?)\1{2,}")


def plain(text: str) -> str:
    """Lower-case letters, digits and single spaces."""
    kept = "".join(c if c.isalnum() else " " for c in text.lower().replace("'", ""))
    return " ".join(kept.split())


def repeated_share(text: str) -> float:
    """How much of the text (0...1, spaces ignored) is one piece repeated in a row."""
    letters = plain(text).replace(" ", "")
    longest = max((m.end() - m.start() for m in _LOOP.finditer(letters)), default=0)
    return longest / max(len(letters), 1)


def reject_reason(transcript: Transcript, config: AsrRejectConfig) -> str | None:
    """``None`` for a usable result, else ``"empty"``, ``"no_speech"``, ``"noise_phrase"`` or
    ``"repeated"``."""
    text = plain(transcript.text)
    if len(text.replace(" ", "")) < config.min_chars:
        return "empty"
    if (transcript.no_speech_prob > config.no_speech_prob
            and (transcript.avg_logprob is None or transcript.avg_logprob < config.avg_logprob)):
        return "no_speech"
    if transcript.no_speech_prob > config.doubt:
        if text in config.phrases:
            return "noise_phrase"
        if repeated_share(text) >= config.repeated_share:
            return "repeated"
    return None
