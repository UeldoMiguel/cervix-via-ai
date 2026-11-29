"""Specialist Evaluation — exams awaiting a human gynecologist/pathologist
decision (POST /examinations/{exam_id}/review).

This page is the actual clinical decision point the whole project plan
is built around — "the AI classifies and explains; the
clinician decides" — so it is the one screen in this app that writes a
human judgement back onto an examination, never edits the AI's own result.

Clicking "Evaluate" on a queue row opens that exam's evaluation form
directly beneath its own row (an accordion, not a shared panel at the
bottom of the whole queue) — the captured image, its acetowhite-epithelium
overlay and the multi-method XAI panel (Grad-CAM++, Grad-CAM, HiResCAM,
Eigen-CAM, consensus and MERGE), and three explicit
actions: Corroborate the AI finding, Correct it (override the label), or
flag it Inconclusive, plus an always-available field to append clinical
notes regardless of which action is chosen.
"""
from __future__ import annotations

from nicegui import ui

from .. import api_client, pipeline_state
from ..config import LABEL_COLOR
from ..layout import disclaimer_banner, montar_layout
from ..widgets import footnote_refs, kpi, kpi_grid, open_lightbox, pipeline_strip, pipeline_tag, privacy_note, local_time

_ACTIONS = ["Corroborate AI finding", "Change clinical classification", "Inconclusive — repeat exam"]


@ui.page("/evaluation")
def page() -> None:
    with montar_layout("/evaluation", show_pipeline_strip=False):
        @ui.refreshable
        def pipeline_flow() -> None:
            pipeline_strip()

        with ui.element("div").classes("cva-pipeline-sticky w-full"):
            pipeline_flow()

        ui.label("Specialist Evaluation").classes("text-2xl font-bold")
        pipeline_tag("Step 5 of 6 — Clinical decision")
        ui.label(
            "Exams the AI has assessed, awaiting a gynecologist/pathologist's "
            "confirmation or override. Click Evaluate to open that exam's "
            "form right below it — corroborate the AI finding, correct it, "
            "or flag it inconclusive, with room to append clinical notes. "
            "The specialist's decision is the clinically binding one — the "
            "AI's classification is never edited, only annotated."
        ).classes("text-sm text-grey-6")
        disclaimer_banner()
        with ui.column().classes("cva-banner w-full gap-1 px-3 py-2"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("schema", size="20px").classes("text-[var(--cor-accent)]")
                ui.label(
                    "Classification note: what happens on this screen is "
                    "risk stratification, not personalized medicine. "
                    "Personalized (precision) medicine is defined in the "
                    "literature as tailoring care to an individual's "
                    "genomic, molecular, or biomarker profile [1][2]. WHO's "
                    "own screen-and-treat guideline [3] is the "
                    "deliberate opposite of that: a population-based, "
                    "single-visit, protocol-driven algorithm designed so "
                    "conduct does not depend on individualized workup — "
                    "exactly how it reduces loss-to-follow-up in "
                    "low-resource settings. A personalized-medicine "
                    "strategy is not the right fit for this project's "
                    "screening use case, and this project does not claim "
                    "to implement one."
                ).classes("text-sm")
            footnote_refs([
                "Collins, F.S., Varmus, H. (2015). A New Initiative on "
                "Precision Medicine. New England Journal of Medicine, "
                "372(9), 793–795.",
                "National Research Council (US) (2011). Toward Precision "
                "Medicine: Building a Knowledge Network for Biomedical "
                "Research and a New Taxonomy of Disease. National "
                "Academies Press.",
                "World Health Organization (2021). WHO guideline for "
                "screening and treatment of cervical pre-cancer lesions "
                "for cervical cancer prevention, 2nd ed. — see also docs/"
                "architecture.md, 'Digital-health taxonomy'.",
            ])
        with ui.column().classes("cva-banner w-full gap-1 px-3 py-2"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("gavel", size="20px").classes("text-[var(--cor-accent)]")
                ui.label(
                    "Responsibility note: under CFM Resolution 2.454/2026 [1] "
                    "the physician stays responsible for the clinical "
                    "decision and the AI output is advice only — which is "
                    "why this review step is mandatory and only the "
                    "specialist's decision is clinically binding. Beware of "
                    "automation bias: read the image itself first; the "
                    "classification and the heatmaps are interpretation "
                    "aids that show where the model looked, not evidence "
                    "of a lesion."
                ).classes("text-sm")
            footnote_refs([
                "Conselho Federal de Medicina (2026). Resolução CFM nº "
                "2.454/2026. Brasília: CFM.",
            ])
        privacy_note(
            "Privacy (LGPD/HIPAA): the clinical note field below is free "
            "text — anything written there about a patient is sensitive "
            "personal data (\"dado pessoal sensível\", LGPD Art. 5, II, "
            "and Art. 11 [1]) and protected health information under HIPAA "
            "when linked to an individual [2]; avoid entering real "
            "patient-identifying details. See docs/privacy.md."
        )
        footnote_refs([
            "Brasil. Lei nº 13.709, de 14 de agosto de 2018 (Lei Geral de "
            "Proteção de Dados Pessoais — LGPD). Diário Oficial da União.",
            "U.S. Department of Health and Human Services (2002). "
            "Standards for Privacy of Individually Identifiable Health "
            "Information (HIPAA Privacy Rule), 45 C.F.R. Parts 160 and 164.",
        ])

        queue_box = ui.column().classes("w-full gap-3")
        kpi_box = ui.row().classes("w-full")

        def refresh() -> None:
            # One row per image, kept only if that image's own newest exam
            # is still pending — see api_client.latest_exam_per_image's
            # own docstring for why filtering by status first (before
            # dedup) can wrongly resurface an already-reviewed image.
            pending = api_client.latest_exam_per_image(status="pending")
            kpi_box.clear()
            with kpi_box, kpi_grid():
                kpi("Awaiting review", "pending_actions", str(len(pending)))
            _render_queue(pending, queue_box, refresh, pipeline_flow)

        refresh()


def _render_queue(pending: list[dict], queue_box, refresh, pipeline_flow) -> None:
    queue_box.clear()
    with queue_box:
        ui.label("Evaluation queue").classes("text-lg font-semibold")
        if not pending:
            ui.label("No examinations pending review.").classes("text-grey-6 italic")
            return
        for row in pending:
            _queue_row(row, refresh, pipeline_flow)


def _queue_row(row: dict, refresh, pipeline_flow) -> None:
    exam_id = row["exam_id"]
    color = LABEL_COLOR.get(row["prediction_label"], "#666")

    with ui.column().classes("w-full gap-0"):
        with ui.row().classes("items-center gap-3 w-full no-wrap cva-card p-2 rounded"):
            ui.label(local_time(row["created_at"])).classes("text-xs w-32")
            ui.label(row["image_id"]).classes("font-semibold text-sm w-20")
            ui.label(f'Case: {row["patient_id"]}').classes("text-sm w-40")
            ui.badge(row["prediction_label"]).style(f"background:{color}!important;color:#fff!important")
            ui.label(f'{row["confidence"]:.1%}').classes("text-sm w-16")
            evaluate_btn = ui.button("Evaluate", icon="visibility").props("dense flat color=primary")

        detail_box = ui.column().classes("w-full")

        state = {"open": False}

        def toggle() -> None:
            state["open"] = not state["open"]
            detail_box.clear()
            evaluate_btn.props(f"icon={'expand_less' if state['open'] else 'visibility'}")
            if state["open"]:
                with detail_box:
                    _render_form(
                        exam_id, row["prediction_label"], detail_box, state,
                        evaluate_btn, refresh, pipeline_flow,
                    )

        evaluate_btn.on_click(toggle)


def _render_form(
    exam_id: str, ai_label: str, detail_box, state: dict, evaluate_btn, refresh, pipeline_flow,
) -> None:
    record = api_client.get_examination(exam_id)
    color = LABEL_COLOR.get(record["prediction_label"], "#666")

    with ui.card().classes("cva-card w-full p-4 mt-1 ml-4"):
        ui.label(f"Reviewing exam {exam_id}").classes("text-lg font-semibold")
        with ui.row().classes("w-full gap-4 flex-wrap items-start mt-2"):
            with ui.column().classes("gap-1"):
                ui.label("Captured image").classes("text-xs text-grey-6 uppercase")
                ui.image(api_client.image_url(record["image_id"])).classes(
                    "w-56 rounded cursor-pointer"
                ).on(
                    "click", lambda u=api_client.image_url(record["image_id"]): open_lightbox(u)
                ).tooltip("Click to view enlarged")
            with ui.column().classes("gap-1"):
                ui.label("Acetowhite epithelium (CIELAB)").classes("text-xs text-grey-6 uppercase")
                ui.image(api_client.gradcam_url(record["image_id"])).classes(
                    "w-56 rounded cursor-pointer"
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
            with ui.column().classes("gap-2"):
                ui.badge(record["prediction_label"]).style(
                    f"background:{color}!important;color:white!important;font-size:0.9rem;padding:6px 12px"
                )
                ui.label(f'AI confidence: {record["confidence"]:.1%}').classes("text-sm")
                ui.label(f'Threshold: {record["threshold"]:.2f}').classes("text-sm")
                ui.label(f'Tissue bounding box (px): {record["bounding_box"]}').classes("text-sm")
                ui.label(f'Recommendation: {record["recommendation"]}').classes("text-sm text-grey-6")

        ui.separator().classes("my-2")
        ui.label("Evaluation").classes("font-semibold")
        specialist = ui.input("Specialist id (pseudonymous)", value="specialist-01").props("dense").classes("w-48")

        ui.label("1. Action").classes("font-semibold text-sm mt-2")
        action = ui.radio(_ACTIONS, value=_ACTIONS[0]).props("inline")

        correct_options = [
            lbl for lbl in ("negative_or_low_grade", "high_grade_or_cancer") if lbl != ai_label
        ] or ["negative_or_low_grade", "high_grade_or_cancer"]
        correction_row = ui.row().classes("items-center gap-3 mt-1")
        with correction_row:
            ui.label("Reclassify as:").classes("text-sm text-grey-6")
            corrected_label = ui.select(correct_options, value=correct_options[0]).props("dense").classes("w-64")
        correction_row.set_visibility(False)
        action.on_value_change(
            lambda e: correction_row.set_visibility(e.value == "Change clinical classification")
        )

        ui.label("2. Additional information (optional)").classes("font-semibold text-sm mt-3")
        ui.label(
            "Append clinical context regardless of the action above — this "
            "is not itself a fourth decision, just a note attached to "
            "whichever one you pick."
        ).classes("text-xs text-grey-6")
        note = ui.textarea(
            label="Append clinical context",
            placeholder="e.g. colposcopy correlation, biopsy plan, patient "
            "history, VIA findings",
        ).classes("w-full").props("dense")

        with ui.row().classes("gap-2 mt-3"):
            submit_btn = ui.button("Submit evaluation", icon="check_circle").props("color=primary")
            ui.button("Cancel", icon="close", on_click=lambda: _close(detail_box, state, evaluate_btn)).props(
                "flat dense"
            )

        def submit() -> None:
            if action.value == "Corroborate AI finding":
                decision = "Confirmed AI finding"
            elif action.value == "Change clinical classification":
                reclass = "negative" if corrected_label.value == "negative_or_low_grade" else "high-risk"
                decision = f"Overridden — reclassified as {reclass}"
            else:
                decision = "Inconclusive — repeat exam requested"

            submit_btn.props("loading")
            try:
                api_client.submit_review(
                    exam_id,
                    specialist_id=specialist.value or "unspecified",
                    decision=decision,
                    note=note.value or "",
                )
                pipeline_state.mark_green(pipeline_state.EVALUATION_STAGE)
                pipeline_flow.refresh()
                ui.notify("Evaluation recorded — see Results.", type="positive")
                refresh()
            except Exception as exc:  # noqa: BLE001
                ui.notify(f"Failed to submit: {exc}", type="negative")
            finally:
                submit_btn.props(remove="loading")

        submit_btn.on_click(submit)


def _close(detail_box, state: dict, evaluate_btn) -> None:
    state["open"] = False
    detail_box.clear()
    evaluate_btn.props("icon=visibility")
