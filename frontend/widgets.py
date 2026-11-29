"""Shared UI widgets so every page lays its KPIs out the same way.

`kpi`, `kpi_grid` and the other small building blocks every page shares.
"""
from __future__ import annotations

from contextlib import contextmanager

from nicegui import ui

from . import pipeline_state


@contextmanager
def kpi_grid(min_px: int = 210):
    with ui.element("div").classes("grid gap-3 w-full items-stretch").style(
        f"grid-template-columns:repeat(auto-fit,minmax({min_px}px,1fr))"
    ) as grid:
        yield grid


def kpi(label: str, icon: str, value: str = "—") -> ui.label:
    with ui.card().classes("cva-card p-4 h-full"):
        with ui.row().classes("items-center gap-2 no-wrap"):
            ui.icon(icon, size="24px").classes("text-[var(--cor-accent)]")
            ui.label(label).classes("text-xs text-grey-6 uppercase")
        return ui.label(value).classes("text-3xl font-bold")


def shortcut_card(title: str, icon: str, route: str) -> None:
    with ui.card().classes("cva-card flex-1 min-w-[240px] p-4 cursor-pointer").on(
        "click", lambda r=route: ui.navigate.to(r)
    ):
        with ui.row().classes("items-center gap-3"):
            ui.icon(icon, size="30px").classes("text-[var(--cor-accent)]")
            ui.label(title).classes("text-base font-medium")


def pipeline_tag(text: str) -> None:
    """Small uppercase badge stating this screen's place in the clinical
    pipeline the whole project is built around — capture at the point of
    care -> EMR archive -> REST/FHIR transmission -> specialist review ->
    results back to the health unit (see Overview for the full walkthrough).
    Put at the top of every page, right under its title, so a reader never
    has to guess how a given screen fits into the others."""
    ui.badge(text).style(
        "background:var(--cor-accent)!important;color:white!important;"
        "font-size:0.72rem;padding:5px 12px;text-transform:uppercase;"
        "letter-spacing:.03em"
    )


def pipeline_strip() -> None:
    """The 10-stage AI pipeline as a 2x5 grid of chips, shown on every
    screen (`layout.montar_layout()` renders it right under the header) so
    progress stays visible wherever you navigate to. Light pink fill (a 30%
    tint of the software's own accent colour) = not started yet; solid
    accent pink with a spinner = Capture & Assess's own run in progress;
    solid dark green with a check = that specific stage's own action
    confirmed it done
    (a capture run reaching FHIR resource generation, an "Acquire" click on
    Data Acquisition, a "Convert to DICOM"/"Convert all" on DICOM
    Conversion, a "Transmit"/"Transmit all" on Transmission — each
    independent, see pipeline_state.py). State lives in `pipeline_state.py`,
    not here — this function only ever reads it; that state is never reset
    on navigation, only advanced by the action each stage actually
    represents, so marks made on an earlier screen stay visible on every
    later one instead of vanishing when you move on. A fixed 5-column grid
    (rather than a wrapping flex row) is what actually guarantees two even
    rows of five regardless of how each stage's own label wraps — flex-wrap
    would happily wrap to 2, 3 or 6-and-4 depending on the longest label at
    the current width."""
    st = pipeline_state.state
    with ui.element("div").classes("grid w-full gap-2").style(
        "grid-template-columns:repeat(5,minmax(0,1fr))"
    ):
        for i, (icon, text) in enumerate(pipeline_state.STAGES):
            is_green = i in st["green"]
            is_stage_spinner = i in st.get("spinning_stages", set())
            started = is_green or i <= st["active_index"] or is_stage_spinner
            is_spinner = (
                is_stage_spinner or (st["spinning"] and i == st["active_index"])
            ) and not is_green
            classes = "items-center justify-center gap-1 px-2 py-1 rounded "
            if started:
                classes += "text-white"
                style = (
                    "background:#2E7D32!important" if is_green
                    else "background:var(--cor-accent)!important"
                )
            else:
                # Light pink fill (not the accent's full solid strength) —
                # the box itself carries the colour, not just its text/icon.
                classes += "text-white"
                style = (
                    "background:color-mix(in srgb, var(--cor-accent) 30%, "
                    "transparent)!important"
                )
            with ui.row().classes(classes + "flex-nowrap").style(style):
                if is_spinner:
                    ui.spinner(size="16px", color="white")
                elif started:
                    ui.icon("check_circle", size="16px").classes("shrink-0")
                else:
                    ui.icon(icon, size="16px").classes("shrink-0")
                ui.label(text).classes("text-xs leading-tight min-w-0")


def open_lightbox(url: str) -> None:
    """Real-size view of one image, in a modal dialog — attach to any
    `ui.image` with `.classes("cursor-pointer").on("click", lambda u=url:
    open_lightbox(u))`. Deliberately a plain `ui.html("<img>")`, not
    `ui.image()`: NiceGUI's `ui.image` renders Quasar's `q-img` component,
    which is a sized *container* the actual `<img>` fills via
    `object-fit` — give it no explicit width/height/ratio and it collapses
    to 0x0 and the image never even loads, it doesn't just show small. A
    bare `<img>` has no such container and sizes to its own true pixel
    dimensions by default — same real-pixels principle as
    data_acquisition.py's own archive lightbox (which hardcodes 800x600
    via `ui.image` because every archive image is that exact size); this
    one serves callers whose images are very differently shaped and not
    known in advance (a raw capture, a Grad-CAM overlay, the wide
    multi-method XAI panel), so native HTML sizing does the job `ui.image`
    can't here. The surrounding card caps at the viewport with
    `overflow:auto` so a larger-than-screen image scrolls rather than the
    dialog being forced off-screen — a clip, never a shrink."""
    with ui.dialog() as dialog, ui.card().classes("p-2").style(
        "max-width:95vw;max-height:90vh;overflow:auto"
    ):
        ui.html(f'<img src="{url}" style="display:block;max-width:none;">')
        ui.button("Close", on_click=dialog.close).props("flat")
    dialog.open()


def privacy_note(text: str) -> None:
    """LGPD/HIPAA note — put on any screen that touches something those laws
    class as sensitive personal health data (an image, a patient identifier,
    a free-text clinical note, a transmission of any of those): what this
    screen does with it, and a pointer to docs/privacy.md for the full
    discussion (data classification, access control gaps, retention). A
    separate, blue-styled `.cva-privacy` banner rather than reusing
    `disclaimer_banner()`'s accent pink, so a reader never confuses "this is
    not a diagnosis" with "this is personal data" — two different warnings,
    both real, neither optional to say once and never repeat."""
    with ui.row().classes("cva-privacy w-full items-center gap-2 px-3 py-2"):
        ui.icon("privacy_tip", size="20px").classes("text-[#1565C0]")
        ui.label(text).classes("text-sm")


def local_time(iso: str | None, *, seconds: bool = False) -> str:
    """Display form of a stored timestamp. Every timestamp is STORED in UTC
    (ISO 8601, see repository.py / simulator.py); screens show it in this
    machine's local time zone (e.g. America/Sao_Paulo, UTC-3), not UTC."""
    if not iso:
        return "—"
    from datetime import datetime, timezone
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return iso
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone().strftime("%Y-%m-%d %H:%M:%S" if seconds else "%Y-%m-%d %H:%M")


def footnote_refs(refs: list[str]) -> None:
    """Numbered reference list in footnote-sized type, for a screen that
    makes a citable claim (e.g. "this is store-and-forward, not RPM") —
    matching the numbering used inline in that claim's own text
    (`[1]`, `[2]`, ...), same academic sources as docs/architecture.md's
    own "Digital-health taxonomy" section so the two never drift apart."""
    with ui.column().classes("gap-0.5 mt-2"):
        for i, ref in enumerate(refs, start=1):
            ui.label(f"[{i}] {ref}").classes("text-xs text-grey-6 leading-snug")


def kpi_nav(label: str, icon: str, value: str, route: str) -> None:
    """A `kpi()` card that's also a shortcut — click it to open the page the
    number came from. Used on the Overview/home screen so each page's own
    headline metric doubles as its entry point."""
    with ui.card().classes("cva-card p-4 h-full cursor-pointer").on(
        "click", lambda r=route: ui.navigate.to(r)
    ):
        with ui.row().classes("items-center justify-between no-wrap"):
            with ui.row().classes("items-center gap-2 no-wrap"):
                ui.icon(icon, size="24px").classes("text-[var(--cor-accent)]")
                ui.label(label).classes("text-xs text-grey-6 uppercase")
            ui.icon("arrow_forward", size="16px").classes("text-grey-6")
        ui.label(value).classes("text-3xl font-bold")
