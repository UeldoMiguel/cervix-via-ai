"""Dashboard-only presentation config (colours, menu, API location).

Same split as the sibling course projects (`cachoeirinha-regulation`'s
Health Regulation System dashboard, and the dissertation's own `cervix_gui`
panel) — the UI has no hard dependency on the AI/backend stack, only an HTTP
base URL, per the project plan's own instruction to reuse that pattern (§10,
§16).
"""
from __future__ import annotations

import os
from pathlib import Path

APP_TITLE = "Cervix -VIA AI"
APP_SUBTITLE = "Intelligent Digital Health System for Cervical Cancer Screening Using AI and IoHT"

REPO_ROOT = Path(__file__).resolve().parent.parent

# Accent — distinct from the sibling regulation dashboard's teal (#0E7C86),
# a magenta befitting a women's-health screening tool. CSS var --cor-accent.
ACCENT = "#AD1457"
ACCENT_SOFT = "#D81B60"

LABEL_COLOR = {
    "negative_or_low_grade": "#2E7D32",   # green — reassuring
    "high_grade_or_cancer": "#C62828",    # red — needs follow-up
}

# route -> (icon, label). Order mirrors the clinical pathway (project plan
# §6): capture at the point of care -> already-acquired EMR images -> REST/
# FHIR transmission -> specialist review -> results back to the health unit.
MENU: list[tuple[str, str, str]] = [
    ("/", "home", "Home"),
    ("/overview", "dashboard", "Overview"),
    ("/capture", "camera_alt", "Capture & Assess"),
    ("/data-acquisition", "perm_media", "Data Acquisition"),
    ("/dicom", "burst_mode", "DICOM Conversion"),
    ("/transmission", "cloud_sync", "Transmission"),
    ("/evaluation", "fact_check", "Specialist Evaluation"),
    ("/results", "assignment_turned_in", "Results"),
    ("/history", "history", "Examination History"),
    ("/settings", "settings", "Settings"),
]

#: One accent colour per launcher card on the Home screen (`pages/home.py`)
#: — same idea as the sibling `cachoeirinha-regulation` dashboard's own
#: `CARD_COLOR`, distinct hues so the grid reads at a glance.
CARD_COLOR: dict[str, str] = {
    "overview": "#00897B",
    "capture": ACCENT,
    "data_acquisition": "#43A047",
    "dicom": "#6D4C41",
    "transmission": "#FB8C00",
    "evaluation": "#D81B60",
    "results": "#1E88E5",
    "history": "#546E7A",
    "settings": "#3F51B5",
}

WINDOW_WIDTH = 1360
WINDOW_HEIGHT = 900

ICON_ICO = REPO_ROOT / "assets" / "cervix_via_ai.ico"
ICON_PNG = REPO_ROOT / "assets" / "cervix_via_ai.png"
DEVICE_CAMERA_IMAGE = REPO_ROOT / "assets" / "device_camera.png"
_API_PORT_FILE = REPO_ROOT / ".runtime" / "api_port.txt"


def api_base_url() -> str:
    """Explicit override wins; otherwise read the port app/run_api.py wrote
    (an API_PORT override there changes this too); finally fall back to
    this project's own fixed default, 8085 — not 8000, which turned out to
    collide with one of the user's other, unrelated desktop apps on this
    machine (see the "sibling project ports" reference)."""
    override = os.getenv("CERVIX_VIA_API_URL")
    if override:
        return override
    if _API_PORT_FILE.exists():
        try:
            return f"http://127.0.0.1:{int(_API_PORT_FILE.read_text().strip())}"
        except ValueError:
            pass
    return "http://127.0.0.1:8085"


def is_native() -> bool:
    """True when running as the pywebview desktop window (APP_NATIVE!=0) —
    same convention as the sibling dashboards, so the same launch habits
    (double-click shortcut vs. `APP_NATIVE=0` for a browser tab) carry over."""
    return os.getenv("APP_NATIVE", "1") not in {"0", "false", "False"}
