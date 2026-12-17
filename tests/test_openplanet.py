"""The game data client: newest packets, reconnects and outages, without the game."""

from __future__ import annotations

import logging
import queue
import struct
import threading

from trackmania_ghost_ai import openplanet

PACKET = struct.Struct("<" + "f" * 11)


def _packet(value: float) -> bytes:
    return PACKET.pack(*[value] * 11)


class FakeSocket:
    """A connection to the plugin: ``recv`` returns what the test puts in ``chunks``."""

    def __init__(self, chunks: queue.Queue):
        self.chunks = chunks

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def recv(self, size):
        return self.chunks.get()


class FakePlugin:
    """Answers connection attempts in order: an exception fails one, a queue connects."""

    def __init__(self, *attempts):
        self.attempts = iter(attempts)

    def connect(self, address, timeout):
        attempt = next(self.attempts, None)
        if attempt is None:
            threading.Event().wait()  # no more connections: the client stays idle
        if isinstance(attempt, Exception):
            raise attempt
        return FakeSocket(attempt)


def test_client_returns_the_newest_complete_packet():
    chunks = queue.Queue()
    client = openplanet.OpenPlanetClient(connect=FakePlugin(chunks).connect)

    chunks.put(_packet(1.0) + _packet(2.0) + _packet(3.0)[:20])
    assert client.retrieve_data() == (2.0,) * 11
    chunks.put(_packet(3.0)[20:])
    assert client.retrieve_data() == (3.0,) * 11


def test_client_reconnects_when_the_plugin_restarts(monkeypatch):
    monkeypatch.setattr(openplanet, "RETRY_SECONDS", 0.0)
    first, second = queue.Queue(), queue.Queue()
    refused = ConnectionRefusedError("the plugin is not loaded")
    client = openplanet.OpenPlanetClient(connect=FakePlugin(refused, first, second).connect)

    first.put(_packet(1.0))
    assert client.retrieve_data() == (1.0,) * 11
    first.put(b"")  # the plugin closed the connection, e.g. it was reloaded
    second.put(_packet(2.0))
    assert client.retrieve_data() == (2.0,) * 11


def test_client_waits_out_an_outage_and_says_what_to_check(caplog):
    chunks = queue.Queue()
    client = openplanet.OpenPlanetClient(connect=FakePlugin(chunks).connect)
    threading.Timer(0.3, chunks.put, [_packet(4.0)]).start()

    with caplog.at_level(logging.INFO, logger=openplanet.__name__):
        assert client.retrieve_data(timeout=0.05) == (4.0,) * 11

    warning, back = [r for r in caplog.records if r.name == openplanet.__name__]
    assert warning.levelno == logging.WARNING
    assert "No data from TrackMania" in warning.getMessage()
    assert "TMRL Grab Data" in warning.getMessage()
    assert "back after" in back.getMessage()
