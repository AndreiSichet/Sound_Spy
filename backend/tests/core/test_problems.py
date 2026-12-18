"""Messages about failures (step 13): the program's own are shown as they are, others explained."""

from soundspy.core.problems import explain
from soundspy.io.speaker_sink import OutputLostError


def test_what_the_user_reads() -> None:
    assert explain(OutputLostError("The headphones were unplugged.")) == \
        "The headphones were unplugged."
    text = explain(ValueError("shapes (3,) (4,)"))
    assert "ValueError: shapes (3,) (4,)" in text and "soundspy.log" in text
    assert "memory" in explain(MemoryError())


def test_why_a_device_does_not_open() -> None:
    from soundspy.core.problems import device_reason

    for text, reason in (
            ("Error opening OutputStream: Device unavailable [PaErrorCode -9985]",
             "Device unavailable"), ("no output device", "no output device"), ("", "OSError")):
        assert device_reason(OSError(text) if text else OSError()) == reason
