"""Socket-pair transport for test environments that forbid even loopback binds."""

from __future__ import annotations

import http.client
import socket
import threading
from http.server import ThreadingHTTPServer

import pytest


def enable_local_http(monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", 0))
        except PermissionError:
            pass
        else:
            return

    servers: dict[int, ThreadingHTTPServer] = {}
    stopped: dict[ThreadingHTTPServer, threading.Event] = {}
    accept_lock = threading.Lock()

    def bind(server: ThreadingHTTPServer) -> None:
        assert server.server_address == ("127.0.0.1", 0)
        server.server_name = "127.0.0.1"
        server.server_port = 40000 + len(servers)
        servers[server.server_port] = server
        stopped[server] = threading.Event()

    def serve(server: ThreadingHTTPServer, poll_interval: float = 0.5) -> None:
        stopped[server].wait(15)

    def connect(conn: http.client.HTTPConnection) -> None:
        assert conn.host == "127.0.0.1"
        if conn.port not in servers:
            raise ConnectionRefusedError
        client, peer = socket.socketpair()
        client.settimeout(conn.timeout if isinstance(conn.timeout, (int, float)) else 10)
        conn.sock = client
        # A real accept loop starts handlers serially. Concurrent process_request
        # calls race when the server registers threads to join on close.
        with accept_lock:
            servers[conn.port].process_request(peer, ("127.0.0.1", 50000))

    monkeypatch.setattr(ThreadingHTTPServer, "server_bind", bind)
    monkeypatch.setattr(ThreadingHTTPServer, "server_activate", lambda server: None)
    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", serve)
    monkeypatch.setattr(ThreadingHTTPServer, "shutdown", lambda server: stopped[server].set())
    monkeypatch.setattr(http.client.HTTPConnection, "connect", connect)
