"""Results — the report returned to the health unit: AI assessment +
specialist decision, combined, for every exam that has been reviewed.

This screen is this project's own closing step in the pathway the project plan
lays out in §6 — DEVICE -> API -> AI -> FHIR -> CLINICAL DASHBOARD -> back to
the health unit as a report ("laudo").
"""
from __future__ import annotations

import json

from nicegui import ui

from .. import api_client
from ..config import LABEL_COLOR
from ..layout import disclaimer_banner, montar_layout
from ..widgets import footnote_refs, kpi, kpi_grid, open_lightbox, pipeline_tag, privacy_note, local_time


@ui.page("/results")
def page() -> None:
    with montar_layout("/results"):
        ui.label("Results").classes("text-2xl font-bold")
        pipeline_tag("Step 6 of 6 — Report to health unit")
        ui.label(
            "Final reports ready to return to the originating health unit: "
            "the AI-assisted assessment plus the specialist's confirm/"
            "override decision, side by side. The specialist's decision is "
            "read from the exam record (GET /examinations/{exam_id}); it is "
            "not yet part of the FHIR payload — the FHIR DiagnosticReport is "
            "generated at capture time from the AI result alone."
        ).classes("text-sm text-grey-6")
        disclaimer_banner()
        privacy_note(
            "Privacy (LGPD/HIPAA): this report ties a pseudonymous patient "
            "id to a health classification and any clinical notes — "
            "sensitive personal data (\"dado pessoal sensível\", LGPD Art. "
            "5, II, and Art. 11 [1]) and protected health information under "
            "HIPAA when linked to an individual [2]. A real deployment "
            "sending this back to the health unit needs the access control "
            "this MVP doesn't have — see docs/privacy.md."
        )
        footnote_refs([
            "Brasil. Lei nº 13.709, de 14 de agosto de 2018 (Lei Geral de "
            "Proteção de Dados Pessoais — LGPD). Diário Oficial da União.",
            "U.S. Department of Health and Human Services (2002). "
            "Standards for Privacy of Individually Identifiable Health "
            "Information (HIPAA Privacy Rule), 45 C.F.R. Parts 160 and 164.",
        ])

        # One row per image, kept only if that image's own newest exam has
        # been reviewed — see api_client.latest_exam_per_image's own
        # docstring for why filtering by status first (before dedup) can
        # wrongly show a stale reviewed exam for an image re-captured
        # (and now pending again) since.
        reviewed = api_client.latest_exam_per_image(status="reviewed")

        with kpi_grid():
            kpi("Reports ready", "assignment_turned_in", str(len(reviewed)))
            kpi("AI/specialist agreement", "compare_arrows", _agreement_rate(reviewed))
            kpi("Confirmed · Overridden · Inconclusive", "fact_check", _decision_breakdown(reviewed))

        if not reviewed:
            ui.label("No reviewed examinations yet — see Specialist Evaluation.").classes(
                "text-grey-6 italic"
            )
            return

        for row in reviewed:
            _report_card(row)


def _decision_kind(decision: str | None) -> str:
    d = decision or ""
    if d.startswith("Confirmed"):
        return "confirmed"
    if d.startswith("Overridden"):
        return "overridden"
    if d.startswith("Inconclusive"):
        return "inconclusive"
    return "other"


def _agreement_rate(reviewed: list[dict]) -> str:
    """Agreement among reviews that reached a decision — an inconclusive
    review (repeat exam requested) is neither agreement nor disagreement,
    so it is left out of the denominator."""
    kinds = [_decision_kind(r.get("specialist_decision")) for r in reviewed]
    decided = [k for k in kinds if k in ("confirmed", "overridden")]
    if not decided:
        return "—"
    return f"{decided.count('confirmed')}/{len(decided)}"


def _decision_breakdown(reviewed: list[dict]) -> str:
    kinds = [_decision_kind(r.get("specialist_decision")) for r in reviewed]
    return f"{kinds.count('confirmed')} · {kinds.count('overridden')} · {kinds.count('inconclusive')}"


def _report_card(row: dict) -> None:
    record = api_client.get_examination(row["exam_id"])
    color = LABEL_COLOR.get(record["prediction_label"], "#666")
    kind = _decision_kind(record.get("specialist_decision"))
    icon, icon_color = {
        "confirmed": ("check_circle", "text-green-600"),
        "overridden": ("warning", "text-amber-600"),
        "inconclusive": ("help", "text-grey-6"),
    }.get(kind, ("help", "text-grey-6"))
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
                    "Grad-CAM++, Grad-CAM, HiResCAM and Eigen-CAM "
                    "(class-agnostic control) run independently; the three "
                    "class-specific methods form the consensus region and "
                    "MERGE, plus the acetowhite overlap. Runs on the full frame "
                    "+ its hand-drawn ROI mask (used only to measure attention "
                    "outside the cervix). The default model classifies that "
                    "same full frame, so P(high-grade) matches; only the "
                    "baseline model (ROI-cropped input) can read slightly "
                    "differently."
                ).classes("text-xs text-grey-6 italic")
            with ui.column().classes("gap-1 flex-1 min-w-[280px]"):
                ui.label("AI-assisted assessment").classes("text-xs text-grey-6 uppercase")
                with ui.row().classes("items-center gap-2"):
                    ui.badge(record["prediction_label"]).style(
                        f"background:{color}!important;color:white!important;padding:4px 10px"
                    )
                    ui.label(
                        f'{record["confidence"]:.1%} confidence · threshold {record["threshold"]:.2f}'
                    ).classes("text-sm")
                ui.label(f'Captured {local_time(record.get("created_at"))}').classes(
                    "text-xs text-grey-6"
                )
                with ui.column().classes("gap-0 mt-1"):
                    ui.label("Recommendation:").classes("text-sm text-grey-6")
                    ui.label(record["recommendation"]).classes("text-sm text-grey-6")

                ui.label("Specialist report").classes("text-xs text-grey-6 uppercase mt-2")
                with ui.row().classes("items-center gap-2"):
                    ui.icon(icon, size="18px").classes(icon_color)
                    ui.label(record.get("specialist_decision") or "—").classes(
                        "text-sm font-medium"
                    )
                ui.label(f'By {record.get("specialist_id") or "—"} · '
                          f'{local_time(record.get("reviewed_at"))}').classes(
                    "text-xs text-grey-6"
                )
                if record.get("specialist_note"):
                    ui.label(f'"{record["specialist_note"]}"').classes(
                        "text-sm italic mt-1"
                    )

        with ui.expansion("View FHIR DiagnosticReport", icon="data_object").classes(
            "w-full"
        ).props("dense"):
            ui.label(
                "This exam's own DiagnosticReport, live from GET "
                "/fhir/examinations/{exam_id}. Generated at capture time from "
                "the AI result — it does not include the specialist's decision "
                "shown above."
            ).classes("text-xs text-grey-6 mb-1")
            bundle = api_client.fhir_examination_bundle(record["exam_id"])
            report = next(
                (e["resource"] for e in bundle.get("entry", [])
                 if e["resource"].get("resourceType") == "DiagnosticReport"),
                None,
            )
            ui.code(json.dumps(report, indent=2) if report else "—", language="json").classes("w-full")
