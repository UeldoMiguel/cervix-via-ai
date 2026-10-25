"""Shared page shell: header + left drawer + mandatory disclaimer banner.

Structure mirrors the sibling `cachoeirinha-regulation` dashboard's
`layout.py` (`montar_layout()`, `banner_apoio_decisao()`) — same pattern,
applied to this project's own rule instead of that project's: every page
that can show a classification carries `disclaimer_banner()`, matching
project plan Rule 6/7 ("AI-assisted assessment — not a diagnosis"). It is
not optional and not something a page can render conditionally.
"""
from __future__ import annotations

import sys
from contextlib import contextmanager

from nicegui import app, ui

from . import interop
from .config import APP_SUBTITLE, APP_TITLE, ICON_PNG, MENU, is_native
from .theme import ZOOM_MAX, ZOOM_MIN, aplicar_tema, aplicar_zoom, salvar_tema, salvar_zoom
from .widgets import pipeline_strip

_ZOOM_STEP = 5

#: Ctrl+scroll zoom — bound once per browser tab (the `window.__cvaZoomBound`
#: guard), not once per page render, since NiceGUI navigation doesn't reload
#: the page: re-running this on every `montar_layout()` call would stack a
#: new `wheel` listener on `window` each time, and zoom would accelerate by
#: one extra step per listener after every navigation. The target element is
#: looked up by id at scroll time (not captured once), so it always finds
#: whichever page's content column is live. Ctrl+scroll is the browser's own
#: native page-zoom gesture — `preventDefault()` only fires when `ctrlKey` is
#: set, so plain scrolling (the overwhelming majority of wheel events) is
#: left completely alone.
_ZOOM_JS = f"""
if (!window.__cvaZoomBound) {{
    window.__cvaZoomBound = true;
    window.addEventListener('wheel', function(e) {{
        if (!e.ctrlKey) return;
        e.preventDefault();
        const el = document.getElementById('cva-zoom-target');
        if (!el) return;
        let current = parseInt(el.style.zoom || '100', 10);
        if (isNaN(current)) current = 100;
        let next = current + (e.deltaY < 0 ? {_ZOOM_STEP} : -{_ZOOM_STEP});
        next = Math.max({ZOOM_MIN}, Math.min({ZOOM_MAX}, next));
        el.style.zoom = next + '%';
        // NiceGUI's `.on(..., args=['value'])` reads own enumerable
        // properties directly off the event object (see nicegui.js's
        // stringifyEventArgs) — not `event.detail.value` — so `value` is
        // attached directly to the event, not nested under `detail`.
        const ev = new CustomEvent('cva-zoom');
        ev.value = next;
        el.dispatchEvent(ev);
    }}, {{passive: false}});
}}
"""

#: NiceGUI's `ui.header()` renders as a Quasar `q-header`, which is
#: `position: fixed` — outside the document's normal flow. `.cva-pipeline-
#: sticky` (theme.py) needs to stick right below it, at `top: <header
#: height>`, not `top: 0` (which would tuck the strip behind the fixed
#: header instead of under it). Measured live rather than hardcoded so a
#: header that wraps to an extra line (a long subtitle, a narrow window)
#: still gets the strip positioned correctly under it. Re-measures on
#: resize; the `window.__cvaHeaderResizeBound` guard is the same
#: one-listener-per-tab pattern `_ZOOM_JS` uses, for the same reason.
_HEADER_HEIGHT_JS = """
(function() {
    function measure() {
        const header = document.querySelector('.q-header');
        if (header) {
            document.documentElement.style.setProperty(
                '--cva-header-h', header.getBoundingClientRect().height + 'px'
            );
        }
    }
    measure();
    if (!window.__cvaHeaderResizeBound) {
        window.__cvaHeaderResizeBound = true;
        window.addEventListener('resize', measure);
    }
})();
"""

DISCLAIMER_TEXT = (
    "AI-assisted assessment — not a diagnosis. The AI does not diagnose: "
    "it classifies and explains, but every result is decision-support "
    "output that the clinician must independently evaluate against the "
    "image itself before making any clinical decision."
)


def _window_buttons() -> None:
    """Minimize / close — same as the sibling dashboard, needed because the
    native window opens without an OS title bar."""

    def _minimize() -> None:
        try:
            app.native.main_window.minimize()
        except Exception:  # noqa: BLE001
            pass

    def _close() -> None:
        try:
            app.native.main_window.destroy()
        except Exception:  # noqa: BLE001
            sys.exit(0)

    ui.button(icon="remove", on_click=_minimize).props("round dense unelevated").style(
        "background:#F57F17!important;color:white!important;min-width:36px;min-height:36px;"
    ).tooltip("Minimize")
    ui.button(icon="close", on_click=_close).props("round dense unelevated").style(
        "background:#c62828!important;color:white!important;min-width:36px;min-height:36px;"
    ).tooltip("Close")


def disclaimer_banner() -> None:
    with ui.row().classes("cva-banner w-full items-center gap-2 px-3 py-2"):
        ui.icon("info", size="20px").classes("text-[var(--cor-accent)]")
        ui.label(DISCLAIMER_TEXT).classes("text-sm")


def next_page_button(rota_ativa: str) -> None:
    """A "Next: <page>" button, walking `MENU` in its own order (Home ->
    Overview -> the 6-step pathway -> History -> Settings) — the same
    order the left drawer already lists, so "next" never contradicts what
    a reader sees there. Omitted on the last page (Settings): nothing to
    walk forward to, and looping back to Home would just relabel the Home
    menu item that's already one click away.

    `montar_layout()` places this automatically right after a page's own
    content, unless that page passes `show_next_button=False` (Capture &
    Assess does, because its "Generated FHIR resources" card ends in an
    expandable JSON viewer that can grow very tall — the button belongs
    above that card, called explicitly from `dashboard.py`, not stranded
    below a viewer someone may not have scrolled to)."""
    rotas = [r for r, _icon, _rotulo in MENU]
    try:
        idx = rotas.index(rota_ativa)
    except ValueError:
        return  # a detail route (e.g. /data-acquisition/{id}) not itself in MENU
    if idx + 1 >= len(MENU):
        return
    proxima_rota, _icon, proximo_rotulo = MENU[idx + 1]
    ui.separator().classes("mt-2")
    with ui.row().classes("w-full justify-end"):
        ui.button(
            f"Next: {proximo_rotulo}",
            icon="arrow_forward",
            on_click=lambda r=proxima_rota: ui.navigate.to(r),
        ).props("color=primary")


@contextmanager
def montar_layout(rota_ativa: str, show_pipeline_strip: bool = True, show_next_button: bool = True):
    """`show_pipeline_strip=False` is for Capture & Assess only — that page
    drives the strip live (spinner -> check -> green) with its own
    `@ui.refreshable`, so rendering this static copy too would duplicate
    it. Every other page gets this one, reflecting whatever the last run
    on Capture & Assess left in `pipeline_state.py`.

    `show_next_button=False` is also Capture & Assess only — see
    `next_page_button()`'s own docstring for why it calls that function
    itself instead of taking the automatic placement below.

    After a page's own content, every route in `interop.PERTINENT_ROUTES`
    (the six FHIR/DICOM-touching screens) also gets `interop.render()` —
    the "Interoperability / Payload JSON / Payload XML / REST example /
    Data transmission" accordions, generated live from a real exam on file
    rather than a hand-written example."""
    dark = aplicar_tema()
    ui.colors(primary="#AD1457")

    with ui.header().classes("items-center justify-between px-5 py-3").style(
        "background: linear-gradient(90deg, #AD1457 0%, #2a0a17 100%)"
    ):
        with ui.row().classes("items-center gap-4 no-wrap cursor-pointer").on(
            "click", lambda: ui.navigate.to("/")
        ):
            if ICON_PNG.exists():
                ui.image(str(ICON_PNG)).classes("w-11 h-11 rounded-lg shrink-0")
            else:
                ui.icon("biotech", size="42px").classes("text-white")
            with ui.column().classes("gap-0"):
                ui.label(APP_TITLE).classes("cva-title text-3xl font-bold text-white")
                ui.label(APP_SUBTITLE).classes("text-base text-white opacity-80")
        with ui.row().classes("items-center gap-2"):
            ui.label("Decision support — the decision is clinical").classes(
                "text-sm text-white opacity-80 hidden lg:block"
            )
            ui.button(
                icon="dark_mode",
                on_click=lambda: (salvar_tema(not dark.value), dark.toggle()),
            ).props("flat round color=white").tooltip("Toggle light/dark theme")
            if is_native():
                _window_buttons()
    ui.run_javascript(_HEADER_HEIGHT_JS)

    with ui.left_drawer(value=True, bordered=True).classes("p-2 gap-1").props("width=260"):
        for rota, icone, rotulo in MENU:
            ativo = rota == rota_ativa
            with ui.item(on_click=lambda r=rota: ui.navigate.to(r)).classes(
                "cva-menu-item " + ("cva-menu-ativo" if ativo else "")
            ):
                with ui.item_section().props("avatar"):
                    ui.icon(icone, size="24px")
                with ui.item_section():
                    ui.item_label(rotulo).classes("text-lg font-medium")

    conteudo = ui.column().classes("w-full p-4 gap-4").props("id=cva-zoom-target").style(
        f"zoom:{aplicar_zoom()}%"
    )
    conteudo.on("cva-zoom", lambda e: salvar_zoom(e.args["value"]))
    ui.run_javascript(_ZOOM_JS)
    with conteudo:
        if show_pipeline_strip:
            with ui.element("div").classes("cva-pipeline-sticky w-full"):
                pipeline_strip()
        yield
        if show_next_button:
            next_page_button(rota_ativa)
        if rota_ativa in interop.PERTINENT_ROUTES:
            interop.render(rota_ativa)
