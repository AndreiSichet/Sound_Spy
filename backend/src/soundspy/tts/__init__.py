"""Spoken answers (step 12): sentences of a streamed answer -> words -> sounds -> the speakers.

``sentences.py`` cuts the answer into pieces, ``normalize.py`` turns a piece into words as they are
said, ``phonemes.py`` into sounds, ``kokoro.py`` into audio (all behind ``base.Synthesizer``), and
``speech.py`` computes and plays the pieces on its own threads. Offline, on the processor."""
