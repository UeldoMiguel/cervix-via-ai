"""Data-access functions for the `examinations` table.

Deliberately plain functions over a small dataclass, not a full repository
class or ORM — there is exactly one table and one caller (app/api) so far;
see project plan §12/§13 for why this stays minimal for the MVP.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from ..inference import AssessmentResult
from .db import get_connection


@dataclass
class ExaminationRecord:
    exam_id: str
    patient_id: str
    device_id: str
    image_id: str
    image_path: str
    created_at: str
    model_version: str
    prediction_label: str
    confidence: float
    threshold: float
    bounding_box: tuple[int, int, int, int] | None
    gradcam_path: str
    roi_cropped: bool
    recommendation: str
    fhir_observation_id: str | None = None
    fhir_diagnosticreport_id: str | None = None
    review_status: str = "pending"  # pending | reviewed — set by set_review()
    specialist_id: str | None = None
    specialist_decision: str | None = None
    specialist_note: str | None = None
    reviewed_at: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def create_examination(
    *,
    patient_id: str,
    device_id: str,
    image_id: str,
    result: AssessmentResult,
) -> ExaminationRecord:
    """Persists one AI-assisted assessment. Returns the stored record,
    including the generated `exam_id` the caller needs for GET lookups."""
    record = ExaminationRecord(
        exam_id=str(uuid.uuid4()),
        patient_id=patient_id,
        device_id=device_id,
        image_id=image_id,
        image_path=result.image_path,
        created_at=datetime.now(timezone.utc).isoformat(),
        model_version=result.model_version,
        prediction_label=result.label,
        confidence=result.probability_high_grade,
        threshold=result.threshold,
        bounding_box=result.bounding_box,
        gradcam_path=result.gradcam_overlay_path,
        roi_cropped=result.roi_cropped,
        recommendation=result.recommendation,
    )
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO examinations (
                exam_id, patient_id, device_id, image_id, image_path,
                created_at, model_version, prediction_label, confidence,
                threshold, bounding_box, gradcam_path, roi_cropped,
                recommendation, fhir_observation_id, fhir_diagnosticreport_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.exam_id, record.patient_id, record.device_id,
                record.image_id, record.image_path, record.created_at,
                record.model_version, record.prediction_label,
                record.confidence, record.threshold,
                json.dumps(record.bounding_box) if record.bounding_box else None,
                record.gradcam_path, int(record.roi_cropped),
                record.recommendation, record.fhir_observation_id,
                record.fhir_diagnosticreport_id,
            ),
        )
    return record


def get_examination(exam_id: str) -> ExaminationRecord | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM examinations WHERE exam_id = ?", (exam_id,)
        ).fetchone()
    if row is None:
        return None
    return _row_to_record(row)


def list_examinations(limit: int = 50, review_status: str | None = None) -> list[ExaminationRecord]:
    """`review_status`: None (default) returns every exam; "pending" backs the
    Specialist Evaluation queue; "reviewed" backs the Results screen."""
    with get_connection() as conn:
        if review_status is None:
            rows = conn.execute(
                "SELECT * FROM examinations ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM examinations WHERE review_status = ? "
                "ORDER BY created_at DESC LIMIT ?",
                (review_status, limit),
            ).fetchall()
    return [_row_to_record(row) for row in rows]


def list_examinations_by_patient(patient_id: str) -> list[ExaminationRecord]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM examinations WHERE patient_id = ? ORDER BY created_at ASC",
            (patient_id,),
        ).fetchall()
    return [_row_to_record(row) for row in rows]


def set_fhir_ids(exam_id: str, *, observation_id: str, diagnostic_report_id: str) -> None:
    """Called once §23 item 5 (FHIR builders) generates resources for an
    existing examination — not used yet, kept here so item 5 has a home."""
    with get_connection() as conn:
        conn.execute(
            """UPDATE examinations
               SET fhir_observation_id = ?, fhir_diagnosticreport_id = ?
               WHERE exam_id = ?""",
            (observation_id, diagnostic_report_id, exam_id),
        )


def set_review(
    exam_id: str, *, specialist_id: str, decision: str, note: str = ""
) -> ExaminationRecord | None:
    """The Specialist Evaluation screen's only write: a human clinician's
    confirm/override decision on one AI-assisted assessment (project plan's
    "the AI classifies and explains; the clinician decides"). Returns the
    updated record, or None if exam_id doesn't exist."""
    reviewed_at = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute(
            """UPDATE examinations
               SET review_status = 'reviewed', specialist_id = ?,
                   specialist_decision = ?, specialist_note = ?, reviewed_at = ?
               WHERE exam_id = ?""",
            (specialist_id, decision, note, reviewed_at, exam_id),
        )
    return get_examination(exam_id)


def delete_all_examinations() -> int:
    """Wipes every examination record — the Settings screen's "Reset"
    button, for starting a demo session over from a clean slate. Returns
    how many rows were deleted. Deliberately a hard DELETE, not a soft
    flag: this MVP has exactly one table and no downstream system has ever
    seen these pseudonymous demo records (see docs/privacy.md), so there is
    nothing to reconcile afterwards."""
    with get_connection() as conn:
        cursor = conn.execute("DELETE FROM examinations")
        return cursor.rowcount


def _row_to_record(row) -> ExaminationRecord:
    bbox = json.loads(row["bounding_box"]) if row["bounding_box"] else None
    return ExaminationRecord(
        exam_id=row["exam_id"],
        patient_id=row["patient_id"],
        device_id=row["device_id"],
        image_id=row["image_id"],
        image_path=row["image_path"],
        created_at=row["created_at"],
        model_version=row["model_version"],
        prediction_label=row["prediction_label"],
        confidence=row["confidence"],
        threshold=row["threshold"],
        bounding_box=tuple(bbox) if bbox else None,
        gradcam_path=row["gradcam_path"],
        roi_cropped=bool(row["roi_cropped"]),
        recommendation=row["recommendation"],
        fhir_observation_id=row["fhir_observation_id"],
        fhir_diagnosticreport_id=row["fhir_diagnosticreport_id"],
        review_status=row["review_status"] if row["review_status"] is not None else "pending",
        specialist_id=row["specialist_id"],
        specialist_decision=row["specialist_decision"],
        specialist_note=row["specialist_note"],
        reviewed_at=row["reviewed_at"],
    )
