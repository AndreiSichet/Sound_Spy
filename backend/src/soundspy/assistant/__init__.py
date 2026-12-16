"""The voice assistant (step 09: push-to-talk speech input; steps 10-12 add the answers).

``utterance.py`` collects what is said while push-to-talk is held (on the audio thread),
``worker.py`` recognises it (on its own thread), ``store.py`` keeps the session on disk, and
``session.py`` ties them together. Everything runs on this computer.
"""
