"""What the user reads when something fails (step 13)."""

from __future__ import annotations

import re

LOG = "data\\logs\\soundspy.log"


def device_reason(exc: BaseException) -> str:
    """Why an audio device did not open, without PortAudio's "Error opening OutputStream:" and
    "[PaErrorCode -9985]"."""
    text = re.sub(r"\s*\[PaErrorCode [^\]]*\]", "", str(exc))
    return re.sub(r"^Error opening \w+:\s*", "", text).strip(" .") or type(exc).__name__


def explain(exc: BaseException) -> str:
    """Sound Spy's own errors are written for the user and stand alone. Of anything else the user
    gets what it is and where the details are: the caller has logged the traceback."""
    if type(exc).__module__.partition(".")[0] == "soundspy" and str(exc):
        return str(exc)
    if isinstance(exc, MemoryError):
        return "This computer ran out of memory. Close other programs and try again."
    return f"Something unexpected happened ({type(exc).__name__}: {exc}). Details are in {LOG}."
