"""Results — the report returned to the health unit: AI assessment +
specialist decision, combined, for every exam that has been reviewed.

No sibling-project page maps directly onto this one (the regulation
dashboard's workflow ends at its own `evaluation.py` model comparison); this
screen is this project's own closing step in the pathway the project plan
lays out in §6 — DEVICE -> API -> AI -> FHIR -> CLINICAL DASHBOARD -> back to
the health unit as a report ("laudo").
"""
from __future__ import annotations

from nicegui import ui

from .. import api_client
from ..config import LABEL_COLOR
from ..layout import disclaimer_banner, montar_layout
from ..widgets import kpi, kpi_grid, open_lightbox, pipeline_tag, privacy_note


@ui.page("/results")
def page() -> None:
    with montar_layout("/results"):
        ui.label("Results").classes("text-2xl font-bold")
        pipeline_tag("Step 6 of 6 — Report to health unit")
        ui.label(
            "Final reports ready to return to the originating health unit: "
            "the AI-assisted assessment plus the specialist's confirm/"
            "override decision, side by side."
        ).classes("text-sm text-grey-6")
        disclaimer_banner()
        privacy_note(
            "Privacy (LGPD/HIPAA): this report ties a pseudonymous patient "
            "id to a health classification and any clinical notes — "
            "sensitive personal health data under LGPD (Art. 5, XIII) and "
            "HIPAA PHI. A real deployment sending this back to the health "
            "unit needs the access control this MVP doesn't have — see "
            "docs/privacy.md."
        )

        # One row per image, kept only if that image's own newest exam has
        # been reviewed — see api_client.latest_exam_per_image's own
        # docstring for why filtering by status first (before dedup) can
        # wrongly show a stale reviewed exam for an image re-captured
        # (and now pending again) since.
        reviewed = api_client.latest_exam_per_image(status="reviewed")

        with kpi_grid():
            kpi("Reports ready", "assignment_turned_in", str(len(reviewed)))
            kpi("AI/specialist agreement", "compare_arrows", _agreement_rate(reviewed))

        if not reviewed:
            ui.label("No reviewed examinations yet — see Specialist Evaluation.").classes(
                "text-grey-6 italic"
            )
            return

        for row in reviewed:
            _report_card(row)


def _agreement_rate(reviewed: list[dict]) -> str:
    if not reviewed:
        return "—"
    confirmed = sum(1 for r in reviewed if (r.get("specialist_decision") or "").startswith("Confirmed"))
    return f"{confirmed}/{len(reviewed)}"


def _report_card(row: dict) -> None:
    record = api_client.get_examination(row["exam_id"])
    color = LABEL_COLOR.get(record["prediction_label"], "#666")
    overridden = "Overridden" in (record.get("specialist_decision") or "")
    with ui.expansion(
        f'{record["image_id"]} · {record["exam_id"][:8]}… · {record["patient_id"]} · '
        f'{record.get("specialist_decision") or "—"}',
        icon="description",
    ).classes("w-full cva-card"):
        with ui.row().classes("w-full gap-4 flex-wrap items-start p-2"):
            with ui.column().classes("gap-1"):
                ui.label("Captured image").classes("text-xs text-grey-6 uppercase")
                ui.image(api_client.image_url(record["image_id"])).classes(
                    "w-48 rounded cursor-pointer"
                ).on(
                    "click", lambda u=api_client.image_url(record["image_id"]): open_lightbox(u)
                ).tooltip("Click to view enlarged")
            with ui.column().classes("gap-1"):
                ui.label("Acetowhite epithelium (CIELAB)").classes("text-xs text-grey-6 uppercase")
                ui.image(api_client.gradcam_url(record["image_id"])).classes(
                    "w-48 rounded cursor-pointer"
                ).on(
                    "click", lambda u=api_client.gradcam_url(record["image_id"]): open_lightbox(u)
                ).tooltip("Click to view enlarged")
            with ui.column().classes("gap-1 flex-[2] min-w-[360px]"):
                ui.label("XAI multi-method panel").classes("text-xs text-grey-6 uppercase")
                ui.image(api_client.xai_panel_url(record["image_id"])).classes(
                    "w-full rounded cursor-pointer"
                ).props("fit=contain").on(
                    "click", lambda u=api_client.xai_panel_url(record["image_id"]): open_lightbox(u)
                ).tooltip("Click to view enlarged")
                ui.label(
                    "Grad-CAM++, Grad-CAM and Eigen-CAM (control) run "
                    "independently, plus their consensus region and "
                    "acetowhite overlap. Runs on the full, uncropped frame "
                    "+ its ROI mask (not the cropped input the "
                    "classification below uses), so its own P(high-grade) "
                    "can read slightly differently — both are genuine, "
                    "they answer different questions."
                ).classes("text-xs text-grey-6 italic")
            with ui.column().classes("gap-1 flex-1 min-w-[280px]"):
                ui.label("AI-assisted assessment").classes("text-xs text-grey-6 uppercase")
                with ui.row().classes("items-center gap-2"):
                    ui.badge(record["prediction_label"]).style(
                        f"background:{color}!important;color:white!important;padding:4px 10px"
                    )
                    ui.label(f'{record["confidence"]:.1%} confidence').classes("text-sm")
                with ui.column().classes("gap-0 mt-1"):
                    ui.label("Recommendation:").classes("text-sm text-grey-6")
                    ui.label(record["recommendation"]).classes("text-sm text-grey-6")

                ui.label("Specialist report").classes("text-xs text-grey-6 uppercase mt-2")
                with ui.row().classes("items-center gap-2"):
                    ui.icon("warning" if overridden else "check_circle",
                             size="18px").classes(
                        "text-amber-600" if overridden else "text-green-600")
                    ui.label(record.get("specialist_decision") or "—").classes(
                        "text-sm font-medium"
                    )
                ui.label(f'By {record.get("specialist_id") or "—"} · '
                          f'{(record.get("reviewed_at") or "")[:16].replace("T", " ")}').classes(
                    "text-xs text-grey-6"
                )
                if record.get("specialist_note"):
                    ui.label(f'"{record["specialist_note"]}"').classes(
                        "text-sm italic mt-1"
                    )

            ui.button(
                "View FHIR DiagnosticReport", icon="description",
                on_click=lambda eid=record["exam_id"]: ui.navigate.to("/transmission"),
            ).props("flat dense color=primary")
