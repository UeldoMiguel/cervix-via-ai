"""Examination history — traceability view (project plan §19, Level 3:
"can a given dashboard result be traced back to its exam, device, and FHIR
resource ids?"). Backed by GET /examinations.

Shows one row per image (its newest exam only), like every other exam
listing in the project (api_client.latest_per_image) — a deliberate choice
here specifically, worth flagging: this demo's 12-image library gets
re-captured many times over a session, and every one of those captures is
a real, distinct exam record, not a duplicate to be collapsed away. Full,
un-deduplicated traceability of every one of them is still one call away
(`api_client.list_examinations(limit=50)` without the filter, or
`GET /examinations` directly) — this screen just doesn't default to it, to
stay consistent with the rest of the project's listings.
"""
from __future__ import annotations

from nicegui import ui

from .. import api_client
from ..layout import disclaimer_banner, montar_layout
from ..widgets import pipeline_tag, privacy_note


@ui.page("/history")
def page() -> None:
    with montar_layout("/history"):
        ui.label("Examination History").classes("text-2xl font-bold")
        pipeline_tag("Cross-cutting — spans every step of the pathway")
        ui.label(
            "Objective: full traceability. Every exam that has passed "
            "through any step of the pipeline above (Capture & Assess, Data "
            "Acquisition, DICOM Conversion, Transmission, Specialist "
            "Evaluation, Results), in one audit trail — a given result can "
            "be traced back to its "
            "exam, device, and FHIR resource ids."
        ).classes("text-sm text-grey-6")
        disclaimer_banner()
        privacy_note(
            "Privacy (LGPD/HIPAA): a full audit trail like this one is "
            "itself sensitive personal health data (LGPD Art. 5, XIII; "
            "HIPAA PHI) — pseudonymous patient ids only, no real identity "
            "anywhere in this table. See docs/privacy.md."
        )

        with ui.card().classes("cva-card w-full p-4"):
            ui.label("Every demo image's most recent AI-assisted assessment in "
                     "this deployment, most recent first — not every run: an "
                     "image re-captured several times shows only its latest "
                     "exam here.").classes("text-sm text-grey-6")

            rows = api_client.latest_per_image(api_client.list_examinations(limit=50))
            columns = [
                {"name": "created_at", "label": "Created (UTC)", "field": "created_at", "align": "left"},
                {"name": "exam_id", "label": "Exam id", "field": "exam_id", "align": "left"},
                {"name": "patient_id", "label": "Patient id", "field": "patient_id", "align": "left"},
                {"name": "device_id", "label": "Device id", "field": "device_id", "align": "left"},
                {"name": "image_id", "label": "Image", "field": "image_id", "align": "left"},
                {"name": "prediction_label", "label": "Label", "field": "prediction_label", "align": "left"},
                {"name": "confidence", "label": "Confidence", "field": "confidence", "align": "right"},
            ]
            for row in rows:
                row["confidence"] = f'{row["confidence"]:.1%}'
            ui.table(columns=columns, rows=rows, row_key="exam_id").classes("w-full")

            if not rows:
                ui.label("No examinations yet — run one from Capture & Assess.").classes(
                    "text-grey-6 italic mt-2"
                )
