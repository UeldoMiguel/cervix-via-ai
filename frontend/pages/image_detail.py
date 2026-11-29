"""Image Detail (`/data-acquisition/{image_id}`) — the "view more complete
data" screen a professional reaches by clicking an image in the Data
Acquisition archive: full-size image, archive/dataset provenance, and (if
the image has already been processed) its most recent AI-assisted exam —
classification, Grad-CAM++ overlay, the multi-method XAI panel (see
app/xai_panel.py), and a link into that exam's own Specialist Evaluation /
Results record.

Not part of the 6-step clinical pathway itself (see `pipeline_tag` below) —
it's a detail view reached FROM step 2 (Data Acquisition), the same way
Results' expansion cards drill into one exam.
"""
from __future__ import annotations

from nicegui import ui

from .. import api_client
from ..config import LABEL_COLOR
from ..layout import montar_layout
from ..widgets import open_lightbox, pipeline_tag, privacy_note, local_time


@ui.page("/data-acquisition/{image_id}")
def page(image_id: str) -> None:
    with montar_layout("/data-acquisition"):
        images = {img["image_id"]: img for img in api_client.demo_images()}
        img = images.get(image_id)

        ui.button(
            "Back to archive", icon="arrow_back",
            on_click=lambda: ui.navigate.to("/data-acquisition"),
        ).props("unelevated dense").style(
            "background:var(--cor-accent)!important;color:white!important"
        )

        if img is None:
            ui.label(f"Unknown image id {image_id!r}.").classes("text-lg mt-2")
            return

        ui.label(f"Image Detail — {image_id}").classes("text-2xl font-bold mt-2")
        pipeline_tag("Detail view — from Step 2, Data Acquisition")
        privacy_note(
            "Privacy (LGPD/HIPAA): this screen ties one image to a case id "
            "and a ground-truth label — sensitive personal health data "
            "under LGPD (Art. 5, II) and HIPAA PHI in a real deployment. "
            "The case id here is the de-identified IARC dataset's own "
            "pseudonymous id, not a real patient identifier. See "
            "docs/privacy.md."
        )

        exams = [
            e for e in api_client.list_examinations(limit=1000)
            if e["image_id"] == image_id
        ]
        exams.sort(key=lambda e: e["created_at"], reverse=True)

        with ui.row().classes("w-full gap-4 flex-wrap items-stretch mt-2"):
            with ui.card().classes("cva-card p-3 justify-start"):
                ui.label("Archive image").classes("font-semibold text-sm")
                ui.image(api_client.image_url(image_id)).classes(
                    "w-96 rounded cursor-pointer"
                ).on(
                    "click", lambda u=api_client.image_url(image_id): open_lightbox(u)
                ).tooltip("Click to view enlarged")

            with ui.card().classes("cva-card flex-1 min-w-[300px] p-4"):
                ui.label("Archive metadata").classes("font-semibold")
                for k, v in [
                    ("Image id", img["image_id"]),
                    ("Case id (pseudonymous)", img["case_id"]),
                    ("Role in demo set", img["role"]),
                    ("Ground-truth label (dataset)", img["ground_truth_label"]),
                    ("Times processed by AI", str(len(exams))),
                ]:
                    with ui.row().classes("justify-between w-full max-w-md"):
                        ui.label(k).classes("text-grey-6 text-sm")
                        ui.label(str(v)).classes("text-sm font-medium")
                ui.label(
                    "Ground-truth label is this project's own validation "
                    "data (see data/demo/README.md) — a real EMR would not "
                    "carry this field; it's shown here for the same reason "
                    "the archive's own \"role\" text already names cases "
                    "like \"Known miss\"."
                ).classes("text-xs text-grey-6 mt-2")

        if not exams:
            with ui.card().classes("cva-card w-full p-4 mt-4"):
                ui.label("Not yet processed by AI").classes("font-semibold")
                ui.label(
                    "No examination on file for this image yet — run one "
                    "from Capture & Assess."
                ).classes("text-sm text-grey-6")
                ui.button(
                    "Go to Capture & Assess", icon="camera_alt",
                    on_click=lambda: ui.navigate.to("/capture"),
                ).props("flat dense color=primary mt-2")
            return

        latest = api_client.get_examination(exams[0]["exam_id"])
        color = LABEL_COLOR.get(latest["prediction_label"], "#666")

        with ui.card().classes("cva-card w-full p-4 mt-4"):
            ui.label(
                f'Most recent AI-assisted assessment ({len(exams)} on file)'
            ).classes("font-semibold")
            with ui.row().classes("w-full gap-4 flex-wrap items-start mt-2"):
                with ui.column().classes("gap-1"):
                    ui.label("Acetowhite epithelium (CIELAB)").classes("text-xs text-grey-6 uppercase")
                    ui.image(api_client.gradcam_url(image_id)).classes(
                        "w-72 rounded cursor-pointer"
                    ).on(
                        "click", lambda u=api_client.gradcam_url(image_id): open_lightbox(u)
                    ).tooltip("Click to view enlarged")
                with ui.column().classes("gap-1 flex-[2] min-w-[420px]"):
                    ui.label("XAI multi-method panel").classes("text-xs text-grey-6 uppercase")
                    ui.image(api_client.xai_panel_url(image_id)).classes(
                        "w-full rounded cursor-pointer"
                    ).props("fit=contain").on(
                        "click", lambda u=api_client.xai_panel_url(image_id): open_lightbox(u)
                    ).tooltip("Click to view enlarged")
                    ui.label(
                        "Grad-CAM++, Grad-CAM, HiResCAM and Eigen-CAM "
                        "(class-agnostic control) run independently; the three "
                        "class-specific methods form the consensus region and "
                        "MERGE, plus the acetowhite overlap — the same tool used to "
                        "pick the demo images with the strongest cross-method "
                        "agreement (see data/demo/README.md). Runs on the full "
                        "frame + its hand-drawn ROI mask (used only to measure "
                        "attention outside the cervix). The default model "
                        "classifies that same full frame, so P(high-grade) matches; "
                        "only the baseline model (ROI-cropped input) can read "
                        "slightly differently."
                    ).classes("text-xs text-grey-6 italic mt-1")
                with ui.column().classes("gap-1"):
                    ui.badge(latest["prediction_label"]).style(
                        f"background:{color}!important;color:white!important;"
                        "padding:6px 12px"
                    )
                    ui.label(f'Confidence: {latest["confidence"]:.1%}').classes("text-sm")
                    ui.label(f'Recommendation: {latest["recommendation"]}').classes(
                        "text-sm text-grey-6"
                    )
                    ui.label(
                        f'Review status: {latest["review_status"]}'
                        + (f' — {latest["specialist_decision"]}' if latest.get("specialist_decision") else "")
                    ).classes("text-sm")
                    ui.label(f'Exam id: {latest["exam_id"]}').classes("text-xs text-grey-6")
                    ui.button(
                        "Open in Specialist Evaluation / Results", icon="fact_check",
                        on_click=lambda: ui.navigate.to(
                            "/evaluation" if latest["review_status"] == "pending" else "/results"
                        ),
                    ).props("flat dense color=primary")

        if len(exams) > 1:
            ui.label("All examinations for this image").classes(
                "text-lg font-semibold mt-4"
            )
            ui.table(
                columns=[
                    {"name": "created_at", "label": "Created (local time)", "field": "created_local", "align": "left"},
                    {"name": "exam_id", "label": "Exam id", "field": "exam_id", "align": "left"},
                    {"name": "prediction_label", "label": "Label", "field": "prediction_label", "align": "left"},
                    {"name": "review_status", "label": "Review status", "field": "review_status", "align": "left"},
                ],
                rows=[{**e, "created_local": local_time(e["created_at"], seconds=True)} for e in exams],
                row_key="exam_id",
            ).classes("w-full").props("flat bordered dense")
