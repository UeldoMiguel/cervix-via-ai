"""Home screen — launcher card grid.

Same pattern as the sibling `cachoeirinha-regulation` dashboard's own
`home.py` (Regulação de Exames / Painel Cervix AI / Simulação de
Investimentos house style): a centred title and a grid of large cards that
scale on hover and navigate on click.

Each card shows ONLY a representative icon and the screen name in
uppercase — no numbers, no KPIs (those live on the Overview screen,
exactly like the sibling project keeps them on its own separate
`overview.py` rather than on `home.py`).
"""
from __future__ import annotations

from nicegui import ui

from ..config import CARD_COLOR
from ..layout import montar_layout

# (colour key, icon, UPPERCASE name, route)
_CARDS: list[tuple[str, str, str, str]] = [
    ("overview", "dashboard", "OVERVIEW", "/overview"),
    ("capture", "camera_alt", "CAPTURE & ASSESS", "/capture"),
    ("data_acquisition", "perm_media", "DATA ACQUISITION", "/data-acquisition"),
    ("dicom", "burst_mode", "DICOM CONVERSION", "/dicom"),
    ("transmission", "cloud_sync", "TRANSMISSION", "/transmission"),
    ("evaluation", "fact_check", "SPECIALIST EVALUATION", "/evaluation"),
    ("results", "assignment_turned_in", "RESULTS", "/results"),
    ("history", "history", "EXAMINATION HISTORY", "/history"),
    ("settings", "settings", "SETTINGS", "/settings"),
]


def _card(color: str, icon: str, name: str, route: str) -> None:
    # Sizing mirrors the reference panels: 340x290 card, 170px icon band
    # with a 7rem icon, 120px title band with a text-2xl name.
    with ui.card().classes("cva-home-card p-0 overflow-hidden").style(
        f"width:340px;height:290px;border-top:7px solid {color};"
        f"border-bottom:7px solid {color};"
    ).on("click", lambda: ui.navigate.to(route)):
        with ui.row().classes("w-full items-center justify-center").style(
            f"height:170px;background:linear-gradient(135deg,{color}18,{color}40)"
        ):
            ui.icon(icon).style(f"font-size:7rem;color:{color}")
        with ui.column().classes("px-6 w-full justify-center").style("height:120px"):
            ui.label(name).classes("text-2xl font-bold leading-tight")


@ui.page("/")
def page() -> None:
    with montar_layout("/", show_pipeline_strip=False):
        with ui.column().classes("w-full items-center gap-2 mt-4 mb-8"):
            ui.label("CERVIX -VIA AI").classes(
                "cva-title text-5xl font-bold text-center leading-tight")
            ui.label(
                "Intelligent Digital Health System for Cervical Cancer "
                "Screening Using AI and IoHT"
            ).classes("text-grey-6 text-2xl text-center max-w-[980px]")
            ui.label(
                "An AI-Assisted, IoHT-Connected System for Visual Cervical Screening"
            ).classes("text-grey-6 text-lg italic text-center")
            ui.label(
                "Objective: connect every step from image capture at the point "
                "of care to a specialist's final clinical decision, over "
                "standard REST/HL7 FHIR interoperability. Pick a screen below "
                "to open it — they follow the pipeline left to right, top to "
                "bottom (see Overview for the full step-by-step walkthrough)."
            ).classes("text-base text-grey-6 text-center max-w-[980px]")

        with ui.row().classes("flex-wrap justify-center gap-8 w-full max-w-[1108px] mx-auto"):
            for key, icon, name, route in _CARDS:
                _card(CARD_COLOR[key], icon, name, route)
