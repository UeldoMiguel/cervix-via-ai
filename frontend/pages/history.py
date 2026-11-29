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
from ..widgets import footnote_refs, pipeline_tag, privacy_note, local_time


@ui.page("/history")
def page() -> None:
    with montar_layout("/history"):
        ui.label("Examination History").classes("text-2xl font-bold")
        pipeline_tag("Cross-cutting — spans every step of the pathway")
        ui.label(
            "Objective: traceability. For each demo image, its most recent "
            "exam (among the last 50) and the ids that tie a result back to "
            "where it came from — exam, device, FHIR Observation and "
            "DiagnosticReport, model version — plus whether a specialist "
            "has reviewed it. This is an exam listing, not an access audit "
            "log: the prototype records no log of who viewed or changed "
            "what (see docs/privacy.md). Every capture is a stored exam; "
            "the full, un-deduplicated list is GET /examinations."
        ).classes("text-sm text-grey-6")
        disclaimer_banner()
        privacy_note(
            "Privacy (LGPD/HIPAA): a listing that ties patient ids to health "
            "classifications is itself sensitive personal data (\"dado "
            "pessoal sensível\", LGPD Art. 5, II, and Art. 11 [1]) and "
            "protected health information under HIPAA when linked to an "
            "individual [2] — pseudonymous patient ids only, no real "
            "identity anywhere in this table. See docs/privacy.md."
        )
        footnote_refs([
            "Brasil. Lei nº 13.709, de 14 de agosto de 2018 (Lei Geral de "
            "Proteção de Dados Pessoais — LGPD). Diário Oficial da União.",
            "U.S. Department of Health and Human Services (2002). "
            "Standards for Privacy of Individually Identifiable Health "
            "Information (HIPAA Privacy Rule), 45 C.F.R. Parts 160 and 164.",
        ])

        with ui.card().classes("cva-card w-full p-4"):
            ui.label("Every demo image's most recent AI-assisted assessment in "
                     "this deployment, most recent first — not every run: an "
                     "image re-captured several times shows only its latest "
                     "exam here.").classes("text-sm text-grey-6")

            rows = api_client.latest_per_image(api_client.list_examinations(limit=50))
            columns = [
                {"name": "created_at", "label": "Created (local time)", "field": "created_local", "align": "left"},
                {"name": "exam_id", "label": "Exam id", "field": "exam_id", "align": "left"},
                {"name": "patient_id", "label": "Patient id", "field": "patient_id", "align": "left"},
                {"name": "device_id", "label": "Device id", "field": "device_id", "align": "left"},
                {"name": "image_id", "label": "Image", "field": "image_id", "align": "left"},
                {"name": "prediction_label", "label": "Label", "field": "prediction_label", "align": "left"},
                {"name": "confidence", "label": "Confidence", "field": "confidence", "align": "right"},
                {"name": "model_version", "label": "Model version", "field": "model_version", "align": "left"},
                {"name": "fhir_observation_id", "label": "FHIR Observation id",
                 "field": "fhir_observation_id", "align": "left"},
                {"name": "fhir_diagnosticreport_id", "label": "FHIR DiagnosticReport id",
                 "field": "fhir_diagnosticreport_id", "align": "left"},
                {"name": "review_status", "label": "Review status", "field": "review_status", "align": "left"},
                {"name": "specialist_decision", "label": "Specialist decision",
                 "field": "specialist_decision", "align": "left"},
            ]
            for row in rows:
                row["confidence"] = f'{row["confidence"]:.1%}'
                row["created_local"] = local_time(row["created_at"], seconds=True)
                for key in ("fhir_observation_id", "fhir_diagnosticreport_id", "specialist_decision"):
                    row[key] = row.get(key) or "—"
            ui.table(columns=columns, rows=rows, row_key="exam_id").classes("w-full").props(
                "wrap-cells"
            )

            if not rows:
                ui.label("No examinations yet — run one from Capture & Assess.").classes(
                    "text-grey-6 italic mt-2"
                )
