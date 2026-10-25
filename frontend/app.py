"""Cervix-VIA AI — clinical dashboard entrypoint (NiceGUI).

Same native/browser dual-mode convention as the sibling
`cachoeirinha-regulation` dashboard (`APP_NATIVE`) and the dissertation's
own `cervix_gui` panel — same house pattern, applied here per the project
plan's instruction to reuse it (§10, §16). The native window also reuses
that sibling's `window_icon` module (taskbar icon via AppUserModelID +
WM_SETICON) and opens fullscreen.

Modes:
    APP_NATIVE=1 (default)  native desktop window (pywebview), fullscreen.
                            Uses port=0, so the OS assigns an ephemeral
                            port atomically at bind time — no separate
                            check-then-bind gap, so no port race is
                            possible here. This is what the desktop
                            shortcut / iniciar.bat actually runs.
    APP_NATIVE=0            browser tab at http://localhost:8080 — one
                            fixed, exclusive port, like the API
                            (portutil.py). If it's already taken, this
                            exits immediately with a clear error instead of
                            silently drifting to a different port: that
                            fallback used to exist here (a supervisor
                            process retrying candidate ports one at a
                            time) and was itself the cause of real bugs —
                            the dashboard ending up on a port the API also
                            considered, or a port
                            `.runtime/api_port.txt` didn't expect.

Requires the API running first (see the repo README):
    python -m app.run_api

Run:
    python -m frontend.app
    APP_NATIVE=0 python -m frontend.app
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from nicegui import ui

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from portutil import bind_exclusive_socket  # noqa: E402

from . import window_icon  # noqa: E402
from .config import APP_TITLE, ICON_ICO, WINDOW_HEIGHT, WINDOW_WIDTH, is_native  # noqa: E402

# Page modules register their @ui.page route on import.
from .pages import (  # noqa: F401,E402
    dashboard,
    data_acquisition,
    dicom,
    evaluation,
    history,
    home,
    image_detail,
    overview,
    results,
    settings_page,
    transmission,
)


def _run_ui(port: int) -> None:
    params: dict = dict(
        title=APP_TITLE,
        storage_secret=os.getenv("STORAGE_SECRET", "cervix-via-ai-dev"),
        reload=False,
        dark=True,
        favicon=str(ICON_ICO) if ICON_ICO.exists() else "🔬",
    )
    if is_native():
        window_icon.set_app_id()
        if ICON_ICO.exists():
            window_icon.apply_when_window_opens(ICON_ICO)
        # Fullscreen is the default opening mode (like the sibling panels).
        # The in-app header still has its own nav — no OS chrome is needed.
        params.update(native=True, fullscreen=True, window_size=(WINDOW_WIDTH, WINDOW_HEIGHT), port=0)
    else:
        params.update(port=port, show=False)
    ui.run(**params)


def _ensure_api_running() -> None:
    """Auto-start the API this dashboard depends on, if nothing is already
    answering on it — the desktop shortcut's own `iniciar.bat` already
    starts both API and dashboard together, but that's just one launch
    path: a dashboard opened any other way (a stray
    `pythonw -m frontend.app`, or the API process having died on its own
    sometime after launch, independently of this one) used to just sit
    there showing an "API not reachable" card until someone noticed and
    started `app.run_api` by hand. Only ever touches a same-machine API —
    an explicit `CERVIX_VIA_API_URL` override pointing elsewhere is the
    caller's own responsibility, not something this should manage — and
    only starts one if the health check fails, never alongside an already-
    healthy instance."""
    import subprocess
    import time

    import requests

    from .config import api_base_url

    url = api_base_url()
    if not (url.startswith("http://127.0.0.1") or url.startswith("http://localhost")):
        return

    def healthy() -> bool:
        try:
            return requests.get(f"{url}/health", timeout=1.5).ok
        except requests.exceptions.RequestException:
            return False

    if healthy():
        return

    repo_root = Path(__file__).resolve().parent.parent
    with open(repo_root / "api_log.txt", "ab") as log:
        subprocess.Popen(
            [sys.executable, "-m", "app.run_api"],
            cwd=str(repo_root),
            stdout=log,
            stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )

    # Model load (torch/EfficientNet-B4, possibly onto CUDA) can take a
    # while — poll instead of a fixed sleep, but don't block the dashboard
    # from opening forever if it never comes up; every page already
    # handles an unreachable API gracefully (see e.g. overview.py).
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline and not healthy():
        time.sleep(0.5)


def main() -> None:
    if is_native():
        _run_ui(port=0)
        return

    port = int(os.getenv("DASHBOARD_PORT", "8080"))
    # Claim-then-release probe: raises portutil.PortInUseError immediately
    # if this exact port is already held by something else. Probed on
    # 0.0.0.0, not 127.0.0.1 — ui.run() itself binds all interfaces
    # (its `host` parameter defaults to None, which resolves to 0.0.0.0),
    # and a 127.0.0.1-only probe can succeed to bind right alongside an
    # existing 0.0.0.0 listener on Windows, missing the real conflict
    # (observed live: the probe passed, then ui.run()'s own bind failed a
    # moment later anyway — still no silent drift, just a less immediate
    # error than binding on the same interface ui.run() actually uses).
    # There's still a brief gap before ui.run() binds it for real — it has
    # no public way to accept an already-bound socket, unlike uvicorn's own
    # `Server.run(sockets=...)` (app/run_api.py uses that instead for
    # exactly this reason) — but that only matters if something else grabs
    # this exact port in the handful of milliseconds in between; ui.run()
    # then exits on its own bind failure rather than drifting elsewhere.
    probe = bind_exclusive_socket(port, host="0.0.0.0")
    probe.close()
    _run_ui(port)


if __name__ == "__main__":
    # Only the true top-level launch, never the pywebview child re-import
    # (__mp_main__, see _run_ui's own docstring context) — one auto-start
    # attempt per real launch, not one per process.
    _ensure_api_running()
if __name__ in {"__main__", "__mp_main__"}:
    main()
