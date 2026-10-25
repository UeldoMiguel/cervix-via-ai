"""Theme: dark/light preference (persisted) + the shared CSS block.

Adapted from the same pattern used in the sibling `cachoeirinha-regulation`
dashboard's `theme.py` (`.cr-card`/`.cr-banner` there) — renamed to `.cva-*`
here, same mechanics.
"""
from __future__ import annotations

from nicegui import app, ui

from .config import ACCENT, ACCENT_SOFT

_CSS = f"""
:root {{
    --cor-accent: {ACCENT};
    --cor-accent-soft: {ACCENT_SOFT};
}}

.cva-card {{
    transition: transform .2s ease, box-shadow .2s ease, filter .2s ease;
}}
.cva-card:hover {{
    transform: translateY(-3px);
    box-shadow: 0 10px 34px rgba(0,0,0,.45);
    filter: brightness(1.06);
}}

.cva-home-card {{
    transition: transform .22s ease, box-shadow .22s ease, filter .22s ease;
    transform-origin: center center;
    cursor: pointer;
}}
.cva-home-card:hover {{
    transform: scale(1.05);
    box-shadow: 0 12px 44px rgba(0,0,0,.55);
    filter: brightness(1.12);
    z-index: 10;
}}

.body--dark {{ color: #fff; }}
.body--dark .text-grey-7,
.body--dark .text-grey-6 {{ color: rgba(255,255,255,.65) !important; }}
.body--dark .q-card {{ background: #1e1e2e; }}
.body--dark .cva-title {{ color: #fff !important; text-shadow: 0 1px 3px rgba(0,0,0,.45); }}
.body--light .cva-title {{ color: #4a0e2b !important; }}

.cva-menu-item {{
    border-radius: 10px;
    transition: background-color .16s ease, transform .16s ease;
    cursor: pointer;
}}
.cva-menu-item:not(.cva-menu-ativo):hover {{
    background-color: color-mix(in srgb, var(--cor-accent) 22%, transparent) !important;
    transform: translateX(3px);
}}
.cva-menu-ativo {{ background-color: var(--cor-accent) !important; }}
.cva-menu-ativo .q-icon, .cva-menu-ativo .q-item__label {{ color: #fff !important; }}

/* The disclaimer banner — deliberately high-contrast, never optional. */
.cva-banner {{
    border-left: 4px solid var(--cor-accent);
    background: color-mix(in srgb, var(--cor-accent) 14%, transparent);
    border-radius: 6px;
}}

/* Privacy/LGPD/HIPAA note — visually distinct (blue, not accent pink) so it
   never reads as the clinical disclaimer above it. */
.cva-privacy {{
    border-left: 4px solid #1565C0;
    background: color-mix(in srgb, #1565C0 12%, transparent);
    border-radius: 6px;
}}

.q-btn.bg-primary {{ background: var(--cor-accent) !important; }}

/* Pipeline strip — stays fixed at the top of the scroll area (right below
   the header) instead of scrolling away, so progress is visible no matter
   how far down a long page (e.g. Capture & Assess's FHIR JSON viewer) the
   reader has scrolled. Needs an explicit background — sticky content is
   opaque over whatever scrolls beneath it, or the badges would look like
   they're overlapping page content instead of sitting above it.
   `top` sits at the header's own height (--cva-header-h, measured and kept
   live by layout.py's own script), not 0 — NiceGUI's `ui.header()` is
   `position: fixed`, outside the document's normal flow, so "top: 0" would
   stick this element to the very top of the viewport, underneath/behind
   that fixed header, instead of just below it. */
.cva-pipeline-sticky {{
    position: sticky;
    top: var(--cva-header-h, 84px);
    z-index: 20;
    padding: 6px 0;
    margin: -6px 0 0 0;
}}
.body--dark .cva-pipeline-sticky {{ background: #121212; }}
.body--light .cva-pipeline-sticky {{ background: #fff; }}
"""


DEFAULT_ZOOM = 100
ZOOM_MIN = 75
ZOOM_MAX = 150


def salvar_tema(escuro: bool) -> None:
    app.storage.user["dark_mode"] = bool(escuro)


def aplicar_tema() -> ui.dark_mode:
    ui.add_css(_CSS)
    escuro = bool(app.storage.user.get("dark_mode", True))
    return ui.dark_mode(escuro)


def salvar_zoom(value: int) -> None:
    app.storage.user["zoom_level"] = max(ZOOM_MIN, min(ZOOM_MAX, int(value)))


def aplicar_zoom() -> int:
    """Page-content zoom (Settings screen), persisted per user. Applied via
    the CSS `zoom` property on the content column in `layout.py` — the
    header and left drawer stay full-size so navigation never shrinks."""
    return int(app.storage.user.get("zoom_level", DEFAULT_ZOOM))
