"""From words to sounds (step 12).

English spelling says little about pronunciation, so the voice model does not read letters but
sounds, in the alphabet it was trained with. ``misaki`` (Apache-2.0, by the maker of the voice) does
the translation: a large dictionary, rules for endings, and a small tagger that decides between
"use" (noun) and "use" (verb). Two things are added here:

* names the dictionary lacks: first ``pronunciations`` of ``configs/tts/default.yaml``, then letter
  by letter for abbreviations, then a guess from the spelling (``spelling.py``). The package's own
  answer to unknown words is eSpeak NG, whose licence (GPL) does not fit this project;
* nothing is downloaded while the app runs: the tagger is loaded from D:.
"""

from __future__ import annotations

import logging
import re
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from soundspy.tts.base import TtsUnavailable
from soundspy.tts.spelling import SpellingModel

log = logging.getLogger(__name__)

TAGGER, SPELLING = "en_core_web_sm", "checkpoint20.npz"


def _modules() -> tuple[Any, Any]:
    try:
        with warnings.catch_warnings():  # about a spelling of importlib's functions
            warnings.simplefilter("ignore")
            import spacy
            from misaki import en
    except ImportError as exc:
        raise TtsUnavailable('spoken answers are not installed (pip install -e ".[tts]")') from exc
    return spacy, en


class Phonemizer:
    """Text in words -> sounds, for American and British voices."""

    def __init__(self, folder: Path, pronunciations: Mapping[str, str]) -> None:
        self._spacy, self._en = _modules()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._tagger = self._spacy.load(folder / TAGGER, enable=["tok2vec", "tagger"])
        self._spelling = SpellingModel(folder / SPELLING)
        self._own = dict(pronunciations)
        self._readers: dict[bool, Any] = {}

    def _reader(self, british: bool) -> Any:
        if british not in self._readers:
            en = self._en
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lexicon = en.Lexicon(british)
            for word, sounds in self._own.items():
                lexicon.golds[word] = sounds.replace("O", "Q") if british else sounds
            # its own start-up looks for the tagger among the installed packages and would
            # download it: the same object, put together from what is here
            reader = en.G2P.__new__(en.G2P)
            reader.version, reader.british, reader.unk = None, british, ""
            reader.nlp, reader.lexicon = self._tagger, lexicon
            reader.fallback = lambda token: (self._unknown(token.text, lexicon), 1)
            self._readers[british] = reader
        return self._readers[british]

    def _unknown(self, text: str, lexicon: Any) -> str:
        said = []
        for word in re.findall(r"[^\W\d_]+", text):
            known = self._own.get(word)
            if known is None and (word.isupper() and len(word) <= 5 or len(word) == 1):
                known = lexicon.get_NNP(word)[0]  # letter by letter
            said.append(known or self._spelling(word, british=lexicon.british))
        return " ".join(said)

    def __call__(self, text: str, *, british: bool = False) -> str:
        sounds, _ = self._reader(british)(text, preprocess=False)
        return sounds
