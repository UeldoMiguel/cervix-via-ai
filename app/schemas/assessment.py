"""Pydantic request/response models for the prediction endpoint.

Kept separate from app.inference.service.AssessmentResult (a plain dataclass)
so the inference layer has no dependency on the web framework — only app/api
imports pydantic/FastAPI.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

DISCLAIMER = (
    "AI-assisted assessment — not a diagnosis. Requires clinical correlation."
)


class PredictRequest(BaseModel):
    image_id: str = Field(
        ...,
        description=(
            "One of the frozen demo image ids (see GET /demo-images). "
            "Arbitrary uploads are not supported in this MVP — only the "
            "registered demo set (each image with its curated ROI mask)."
        ),
        examples=["AABY1"],
    )
    device_id: str | None = Field(
        default=None,
        description=(
            "Id of the acquisition device that captured this image (see "
            "device_simulator/simulator.py). Omit to fall back to the fixed "
            "'demo-image-library' placeholder — see app/api/main.py."
        ),
        examples=["cervicam-sim-01"],
    )


class AssessmentResponse(BaseModel):
    examination: str = "VIA"
    disclaimer: str = DISCLAIMER
    exam_id: str
    image_id: str
    image_path: str
    ai_classification: str  # human-facing, e.g. "High-risk pattern"
    label: str  # raw model label: negative_or_low_grade | high_grade_or_cancer
    model_confidence: float
    threshold: float
    risk_category: str
    region: tuple[int, int, int, int] | None
    explainability: str = "Grad-CAM++ available"
    gradcam_url: str
    recommendation: str
    model_version: str
    roi_cropped: bool
    inference_seconds: float


class DeviceCaptureUpload(BaseModel):
    """Body of POST /devices/captures — a device uploading the image pixels
    themselves (base64 JPEG), not just a reference to an archived image."""

    device_id: str = Field(..., examples=["cervicam-sim-01"])
    capture_id: str | None = Field(default=None, description="Device-generated capture id (UUID).")
    captured_at: str | None = Field(default=None, description="ISO 8601 UTC capture time reported by the device.")
    filename: str = Field(default="capture.jpg", examples=["capture.jpg"])
    image_base64: str = Field(..., description="The JPEG bytes, base64-encoded.")
    sha256: str | None = Field(
        default=None,
        description="SHA-256 of the raw JPEG bytes, computed on the device. "
        "If sent, the server rejects the upload when its own hash differs.",
    )


class DeviceCaptureResponse(AssessmentResponse):
    capture_id: str
    received_bytes: int
    sha256: str
    integrity_verified: bool  # True when the device sent a hash and it matched


class ResultResponse(BaseModel):
    """AI-result-focused view of a stored examination — GET /results/{id}."""

    examination: str = "VIA"
    disclaimer: str = DISCLAIMER
    exam_id: str
    ai_classification: str
    label: str
    model_confidence: float
    threshold: float
    region: tuple[int, int, int, int] | None
    explainability: str = "Grad-CAM++ available"
    gradcam_url: str
    recommendation: str
    model_version: str


class ExaminationResponse(BaseModel):
    """Full exam record (metadata + result) — GET /examinations/{id}."""

    disclaimer: str = DISCLAIMER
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
    gradcam_url: str
    roi_cropped: bool
    recommendation: str
    fhir_observation_id: str | None
    fhir_diagnosticreport_id: str | None
    review_status: str
    specialist_id: str | None
    specialist_decision: str | None
    specialist_note: str | None
    reviewed_at: str | None


class ReviewRequest(BaseModel):
    """Body of POST /examinations/{exam_id}/review — the Specialist
    Evaluation screen's confirm/override decision on one AI assessment."""

    specialist_id: str = Field(..., examples=["dr.silva"])
    decision: str = Field(
        ...,
        description="Free-text decision label, e.g. 'Confirmed AI finding' or "
        "'Overridden — reclassified as negative'. No fixed vocabulary in the "
        "MVP — see docs/model-card.md for why a coded reason list is future work.",
        examples=["Confirmed AI finding"],
    )
    note: str = ""


class DemoImageInfo(BaseModel):
    image_id: str
    case_id: str
    ground_truth_label: str
    role: str


class ExaminationSummary(BaseModel):
    """One row of GET /examinations — the dashboard's history, Data
    Acquisition, Specialist Evaluation and Results tables."""

    exam_id: str
    patient_id: str
    device_id: str
    image_id: str
    created_at: str
    prediction_label: str
    confidence: float
    review_status: str
    specialist_decision: str | None


class HealthResponse(BaseModel):
    status: str
    model_version: str
    architecture: str
    image_size: int
    device: str
    classification_threshold: float
    active_model: str = "best"  # CERVIX_MODEL (app/paths.py)
    roi_crop: bool = False      # checkpoint's own `recortar_roi`
