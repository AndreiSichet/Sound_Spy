# Copyright 2018 Kyubyong Park (kbpark.linguist@gmail.com) and Jongseok Kim
# (https://github.com/ozmig77)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""How a word that stands in no dictionary is probably said (step 12).

Adapted from g2p_en 2.1.0 (https://github.com/Kyubyong/g2p), ``g2p.py``: the small recurrent network
(one GRU reads the letters, one writes the sounds) that was trained on the CMU dictionary, with its
weights ``checkpoint20.npz``. Changed for Sound Spy: only this network (no dictionary, tagger or
number reading, which need NLTK and downloads), one shared step function, and the sounds are
translated from ARPABET to the voice's phonetic alphabet.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

LETTERS = ["<pad>", "<unk>", "</s>", *"abcdefghijklmnopqrstuvwxyz"]
_VOWELS = "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split()
SOUNDS = ["<pad>", "<unk>", "<s>", "</s>",
          *(f"{v}{n}" for v in ("AA", "AE", "AH", "AO", "AW", "AY") for n in "012"),
          "B", "CH", "D", "DH", *(f"{v}{n}" for v in ("EH", "ER", "EY") for n in "012"),
          "F", "G", "HH", *(f"{v}{n}" for v in ("IH", "IY") for n in "012"),
          "JH", "K", "L", "M", "N", "NG", *(f"{v}{n}" for v in ("OW", "OY") for n in "012"),
          "P", "R", "S", "SH", "T", "TH", "UH0", "UH1", "UH2", "UW", "UW0", "UW1", "UW2",
          "V", "W", "Y", "Z", "ZH"]
START, END, LONGEST = 2, 3, 20
# ARPABET -> the voice's alphabet (A = ay, I = eye, O = oh, W = ow, Y = oy)
TO_VOICE = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "W", "AY": "I", "EH": "ɛ", "ER": "ɜɹ",
    "EY": "A", "IH": "ɪ", "IY": "i", "OW": "O", "OY": "Y", "UH": "ʊ", "UW": "u", "B": "b",
    "CH": "ʧ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "ʤ", "K": "k", "L": "l",
    "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ",
    "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ"}
BRITISH = {"O": "Q", "ɑ": "ɒ", "ɜɹ": "ɜː", "əɹ": "ə"}


def _gru(x: np.ndarray, h: np.ndarray, w_ih: np.ndarray, w_hh: np.ndarray, b_ih: np.ndarray,
         b_hh: np.ndarray) -> np.ndarray:
    """One step of a gated recurrent unit; the weights hold reset, update and new state."""
    size = h.size
    a, b = w_ih @ x + b_ih, w_hh @ h + b_hh
    gates = 1.0 / (1.0 + np.exp(-(a[:2 * size] + b[:2 * size])))
    reset, update = gates[:size], gates[size:]
    new = np.tanh(a[2 * size:] + reset * b[2 * size:])
    return (1.0 - update) * new + update * h


class SpellingModel:
    def __init__(self, weights: Path) -> None:
        with np.load(weights) as data:
            self._w = {name: data[name] for name in data.files}

    def arpabet(self, word: str) -> list[str]:
        w = self._w
        letters = [LETTERS.index(c) if c in LETTERS else 1 for c in word.lower()] + [2]
        h = np.zeros(w["enc_w_hh"].shape[1], np.float32)
        for i in letters:
            h = _gru(w["enc_emb"][i], h, w["enc_w_ih"], w["enc_w_hh"], w["enc_b_ih"],
                     w["enc_b_hh"])
        out: list[str] = []
        last = START
        for _ in range(LONGEST):
            h = _gru(w["dec_emb"][last], h, w["dec_w_ih"], w["dec_w_hh"], w["dec_b_ih"],
                     w["dec_b_hh"])
            last = int((w["fc_w"] @ h + w["fc_b"]).argmax())
            if last == END:
                break
            out.append(SOUNDS[last])
        return out

    def __call__(self, word: str, *, british: bool = False) -> str:
        said = ""
        for sound in self.arpabet(word):
            name, stress = sound.rstrip("012"), sound[-1]
            if name not in TO_VOICE:
                continue
            symbol = TO_VOICE[name]
            if name in _VOWELS and stress == "0":
                symbol = {"ʌ": "ə", "ɜɹ": "əɹ"}.get(symbol, symbol)
            if british:
                symbol = BRITISH.get(symbol, symbol)
            said += {"1": "ˈ", "2": "ˌ"}.get(stress, "") + symbol
        return said
