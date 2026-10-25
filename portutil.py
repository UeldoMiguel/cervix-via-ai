"""Bind each service to its own fixed, exclusive TCP port.

Every service in this project (the API, the dashboard) binds to exactly one
port, always the same one, with no automatic fallback to a different port
if that one is taken. There used to be a fallback (`find_available_port()`,
scanning up from a preferred port) — it caused real bugs here, repeatedly:
the dashboard drifting onto a port the API also considered using, or onto
whatever port a stale leftover process from an earlier run still held,
while `.runtime/api_port.txt` pointed somewhere else — silent port drift
masquerading as "it just works." Failing loudly and immediately when a
port is already taken, instead of silently choosing another one, is what
actually keeps the two services on distinct, predictable ports.

Kept at the repo root (not under app/ or frontend/) so both the backend and
the HTTP-only frontend can import it without crossing that boundary.
"""
from __future__ import annotations

import socket


class PortInUseError(RuntimeError):
    """Raised instead of silently falling back to a different port."""

    def __init__(self, port: int, host: str = "127.0.0.1") -> None:
        super().__init__(
            f"Port {port} on {host} is already in use. This project no "
            f"longer falls back to a different port automatically — each "
            f"service (API, dashboard) owns one fixed port, exclusively, "
            f"so the two can never collide or drift apart from what "
            f".runtime/api_port.txt records. Free it first — "
            f"`netstat -ano | findstr :{port}` then `taskkill /F /PID "
            f"<pid>` — or point this service at a different port via its "
            f"own env var (API_PORT for the API, DASHBOARD_PORT for the "
            f"dashboard)."
        )


def bind_exclusive_socket(
    port: int, host: str = "127.0.0.1", backlog: int = 2048
) -> socket.socket:
    """Binds and returns a listening socket on exactly `port` — one bind
    attempt, no scanning for a nearby free one. Raises `PortInUseError` on
    failure. The caller hands the returned socket straight to its server
    (e.g. `uvicorn.Server(config).run(sockets=[sock])`) rather than binding
    a second socket moments later — closing the gap a second process could
    otherwise win between "we confirmed it was bindable" and "the real
    server actually binds it" (observed live, historically, as WinError
    10048 from exactly that gap)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((host, port))
    except OSError as exc:
        sock.close()
        raise PortInUseError(port, host) from exc
    sock.listen(backlog)
    return sock
