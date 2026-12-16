"""The language model (step 10): a local model behind a small interface.

``base.py`` is the interface (messages, streamed events, errors), ``ollama.py`` talks to the
Ollama program on this computer, ``models.py`` installs, loads and frees the configured model.
Nothing here uses the internet except ``soundspy llm pull``, which downloads a model once.
"""
