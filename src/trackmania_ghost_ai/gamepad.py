"""Pre-flight check for TMRL's virtual Xbox 360 controller (ViGEmBus, Windows).

TMRL creates the controller on the first ``reset()``, inside rtgym's background
thread.  If that fails, ``reset()`` blocks forever and training hangs instead of
exiting, so the CLI runs this check before anything starts.

Run ``python -m trackmania_ghost_ai.gamepad`` for a standalone check.
"""

from __future__ import annotations

import logging
import subprocess
import sys

logger = logging.getLogger(__name__)

# ViGEmBus gives a new controller only 1 second to start, and the first time
# Windows sets one up takes longer.  The half-started controller then stays
# plugged in until its process exits, which also makes a retry in the same
# process use a new, equally unprepared device.  So each attempt runs in a
# child process that keeps a failed controller plugged in while Windows
# finishes setting it up; the next attempt reuses that device.
_SETUP_GRACE_SECONDS = 10
_PROBE = f"""
import sys
import time

import vgamepad

try:
    vgamepad.VX360Gamepad()
except Exception as exc:
    print(exc, file=sys.stderr)
    if "TARGET_NOT_PLUGGED_IN" in str(exc):
        time.sleep({_SETUP_GRACE_SECONDS})
    sys.exit(1)
"""

_VIGEM_HINTS = {
    "VIGEM_ERROR_BUS_NOT_FOUND": "The ViGEmBus driver is not installed.",
    "VIGEM_ERROR_TARGET_NOT_PLUGGED_IN": (
        "Windows could not start the virtual controller. Check ViGEmBus and "
        "the Xbox 360 controller driver (xusb22)."
    ),
}


def check_virtual_gamepad(attempts: int = 3) -> None:
    """Raise ``RuntimeError`` if TMRL cannot create its virtual Xbox 360 controller."""
    if sys.platform != "win32":
        return
    for attempt in range(1, attempts + 1):
        result = subprocess.run(
            [sys.executable, "-c", _PROBE], capture_output=True, text=True, check=False
        )
        if result.returncode == 0:
            return
        error = (result.stderr.strip().splitlines() or ["unknown error"])[-1]
        if attempt == attempts or "TARGET_NOT_PLUGGED_IN" not in error:
            hints = [hint for code, hint in _VIGEM_HINTS.items() if code in error]
            raise RuntimeError(
                " ".join(
                    [f"Cannot create TMRL's virtual Xbox 360 controller ({error}).", *hints]
                )
            )
        logger.warning(
            "The virtual Xbox 360 controller did not start in time (attempt %d of %d); "
            "Windows may still be setting it up. Retrying ...",
            attempt,
            attempts,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        check_virtual_gamepad()
    except RuntimeError as exc:
        sys.exit(str(exc))
    print("Virtual Xbox 360 controller OK")
