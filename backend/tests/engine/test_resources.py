"""What counts as Ollama's memory (step 13)."""

from __future__ import annotations

from types import SimpleNamespace

import psutil

from soundspy.engine import resources


def _process(name: str | None, mb: float, gone: bool = False) -> SimpleNamespace:
    def memory_info() -> SimpleNamespace:
        if gone:
            raise psutil.NoSuchProcess(1)
        return SimpleNamespace(rss=int(mb * 2**20))
    return SimpleNamespace(info={"name": name}, memory_info=memory_info)


def test_ollamas_memory_is_its_server_and_model_servers_only(monkeypatch) -> None:
    found = [_process("ollama.exe", 40), _process("llama-server.exe", 1500),
             _process("ollama app.exe", 4400),  # its tray program, holding a downloaded update
             _process("Ollama App.exe", 10), _process("python.exe", 900), _process(None, 5),
             _process("llama-server.exe", 70, gone=True)]  # ended while it was being read
    monkeypatch.setattr(psutil, "process_iter", lambda attrs: iter(found))
    assert resources.ollama_memory_mb() == 1540.0
