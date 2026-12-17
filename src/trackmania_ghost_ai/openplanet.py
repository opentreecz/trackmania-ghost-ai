"""TrackMania's game data from Openplanet's TMRL Grab Data plugin, through outages.

The plugin sends one packet of 11 floats per game frame, but only while a car
is on a loaded map, and it serves one connection at a time.  TMRL's own client
fails after 10 s without data, which kills rtgym's background thread: the
worker then hangs with the virtual controller held.  It also never reconnects
after the plugin is reloaded.  ``OpenPlanetClient`` replaces it in TMRL's
interfaces (see ``environment.resolve_tmrl_interface``): it waits as long as
it takes, says what to check, and reconnects.
"""

from __future__ import annotations

import logging
import socket
import struct
import threading
import time

logger = logging.getLogger(__name__)

# TMRL's limit: without data for this long, the game is gone.  The client
# warns, and the episode ends once data is back (``environment.GhostGymEnv``).
OUTAGE_SECONDS = 10.0
REMIND_SECONDS = 60.0  # the warning repeats this often while the game stays gone
RETRY_SECONDS = 1.0  # pause before connecting again


class OpenPlanetClient:
    """Drop-in replacement for TMRL's ``TM2020OpenPlanetClient`` that never gives up."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9000,
                 struct_str: str = "<" + "f" * 11, connect=socket.create_connection):
        self._address = (host, port)
        self._packet = struct.Struct(struct_str)
        self._connect = connect
        self._lock = threading.Lock()
        self._data: bytes | None = None
        self._status = f"connecting to the plugin on {host}:{port}"
        threading.Thread(target=self._receive_forever, name="OpenPlanetClient",
                         daemon=True).start()

    def _receive_forever(self) -> None:
        host, port = self._address
        while True:
            try:
                with self._connect(self._address, timeout=None) as sock:
                    self._status = "connected to the plugin, but it sends nothing"
                    self._receive(sock)
                self._status = "the plugin closed the connection"
            except OSError as exc:
                self._status = f"no connection to the plugin on {host}:{port}: {exc}"
            time.sleep(RETRY_SECONDS)

    def _receive(self, sock) -> None:
        """Keep the newest complete packet until the plugin closes the connection."""
        size = self._packet.size
        pending = b""
        while chunk := sock.recv(4096):
            pending += chunk
            end = len(pending) - len(pending) % size
            if end:
                with self._lock:
                    self._data = pending[end - size:end]
                pending = pending[end:]

    def retrieve_data(self, sleep_if_empty: float = 0.01, timeout: float = OUTAGE_SECONDS):
        """The game's next packet, as a tuple of floats.

        Unlike TMRL's client, this never fails: after ``timeout`` seconds
        without data it warns, then again every minute, and keeps waiting.
        """
        start = time.monotonic()
        warn_after = timeout
        while True:
            with self._lock:
                data, self._data = self._data, None
            if data is not None:
                break
            waited = time.monotonic() - start
            if waited >= warn_after:
                logger.warning(
                    "No data from TrackMania for %.0f s (%s). Is the map loaded? If the "
                    "Openplanet log (F3 > Openplanet > Log) shows an error, reload the plugin: "
                    "F3 > Developer > (Re)load plugin > TMRL Grab Data. Waiting ...",
                    waited, self._status,
                )
                warn_after += REMIND_SECONDS
            time.sleep(sleep_if_empty)
        if warn_after > timeout:
            logger.info("TrackMania data is back after %.0f s.", time.monotonic() - start)
        return self._packet.unpack(data)
