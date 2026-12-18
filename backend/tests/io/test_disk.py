"""Free disk space (step 13): the messages and their limits."""

from __future__ import annotations

from soundspy.config import DiskConfig, load_config
from soundspy.io import disk

LIMITS = DiskConfig(warn_free_gb=5.0, min_free_gb=1.0)


def test_the_limits(tmp_path, monkeypatch) -> None:
    free = {"bytes": 20e9}
    monkeypatch.setattr(disk, "free_bytes", lambda path: free["bytes"])
    assert disk.is_low(tmp_path, LIMITS) is None and disk.is_full(tmp_path, LIMITS) is None
    free["bytes"] = 3.2e9
    assert "only 3.2 GB are free on" in disk.is_low(tmp_path, LIMITS)
    assert disk.is_full(tmp_path, LIMITS) is None
    free["bytes"] = 0.4e9
    assert "only 0.4 GB" in disk.is_full(tmp_path, LIMITS)


def test_a_drive_that_does_not_answer_is_no_verdict(tmp_path, monkeypatch) -> None:
    def gone(path):
        raise OSError("no such drive")

    monkeypatch.setattr(disk, "free_bytes", gone)
    assert disk.is_low(tmp_path, LIMITS) is None and disk.is_full(tmp_path, LIMITS) is None


def test_the_folder_need_not_exist(tmp_path) -> None:
    assert disk.free_bytes(tmp_path / "not" / "yet") > 0
    limits = load_config().disk
    assert 0 < limits.min_free_gb < limits.warn_free_gb
