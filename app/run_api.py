"""API launcher — binds one fixed, exclusive port, no fallback.

Starts uvicorn on API_PORT (default 8085). If that port is already taken,
this fails immediately with a clear error instead of silently picking a
different one — see portutil.py's own docstring for why the API and
dashboard each owning one fixed, predictable port matters here. Binds the
socket itself via `portutil.bind_exclusive_socket()` and hands that exact
socket to uvicorn, so there's no separate check-then-bind gap a second
process could win in between.

Not 8000: that port turned out to already be one of the user's other,
unrelated desktop apps' own port on this machine (see the "sibling project
ports" reference) — 8085 is the next free slot in that same registry, kept
exclusive to this project alone.

The port actually used is written to .runtime/api_port.txt so the dashboard
(frontend/config.py) and the device simulator can find the API without the
user having to pass --api-url by hand. It always matches API_PORT now (no
more silent drift onto a different, unannounced port), but the file stays
as the single source of truth those callers read.

Run:
    python -m app.run_api
    API_PORT=8010 python -m app.run_api
"""
from __future__ import annotations

import os
from pathlib import Path

import uvicorn

from portutil import bind_exclusive_socket

REPO_ROOT = Path(__file__).resolve().parent.parent
PORT_FILE = REPO_ROOT / ".runtime" / "api_port.txt"


def main() -> None:
    port = int(os.getenv("API_PORT", "8085"))
    sock = bind_exclusive_socket(port, host="127.0.0.1")

    PORT_FILE.parent.mkdir(exist_ok=True)
    PORT_FILE.write_text(str(port), encoding="utf-8")

    config = uvicorn.Config("app.api.main:app", host="127.0.0.1", port=port)
    server = uvicorn.Server(config)
    server.run(sockets=[sock])


if __name__ == "__main__":
    main()
