"""Cervix-VIA AI — REST API (MVP slice).

Endpoints implemented now: GET /health, GET /demo-images, POST /predict,
POST /devices/captures (device uploads the JPEG itself), GET /gradcam/{image_id}, GET /xai-panel/{image_id} (see app/xai_panel.py),
GET /images/{image_id}, GET /dicom/{image_id}
(+ /tags, /preview — see app/dicom_convert.py), GET /examinations
(optional ?status=pending|reviewed), GET /examinations/{exam_id},
POST /examinations/{exam_id}/review, DELETE /examinations (Settings' own
"Reset" button), GET /results/{exam_id}, GET /fhir/examinations/{exam_id},
GET /fhir/patient/{patient_id}.

Deliberately NOT implemented yet: POST /patients, /devices, /examinations,
POST /images. Those presuppose real patient/device registration and upload
flows this MVP doesn't have yet — that's item 6 (device simulator). Faking
them now would be a half-finished layer pretending to be real. `POST
/predict` itself creates the examination record — there is no separate
`POST /examinations` step because, for this MVP, an examination IS a
prediction (see app/database/repository.py).

Run with (binds a fixed, exclusive port — see run_api.py and portutil.py):
    python -m app.run_api
Or, for --reload during development:
    uvicorn app.api.main:app --reload --port 8085
Then see the interactive docs at http://127.0.0.1:8085/docs
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from PIL import Image
from fastapi.responses import FileResponse, Response

from .. import database, dicom_convert
from ..demo_registry import DEMO_IMAGES, get_demo_image
from ..fhir import build_diagnostic_report, build_examination_bundle, build_observation, build_patient_bundle
from ..inference import assess_image, warm_up
from ..schemas.assessment import (
    AssessmentResponse,
    DemoImageInfo,
    DeviceCaptureResponse,
    DeviceCaptureUpload,
    ExaminationResponse,
    ExaminationSummary,
    HealthResponse,
    PredictRequest,
    ResultResponse,
    ReviewRequest,
)

_startup_info: dict[str, Any] = {}

#: Fallback used only when a /predict request omits device_id — e.g. someone
#: calling the API directly via curl/Swagger rather than through the device
#: simulator (device_simulator/simulator.py, §23 item 6). When the simulator
#: calls /predict it passes its own device_id, which is what actually gets
#: persisted and shows up in the FHIR Device resource.
_PLACEHOLDER_DEVICE_ID = "demo-image-library"


@asynccontextmanager
async def lifespan(app: FastAPI):
    _startup_info.update(warm_up())
    database.init_db()
    yield


app = FastAPI(
    title="Cervix-VIA AI",
    description=(
        "AI-assisted decision-support prototype for VIA cervical screening. "
        "Academic prototype — not a diagnostic device. Every result is an "
        "AI-assisted assessment requiring clinical correlation, never a "
        "diagnosis."
    ),
    version="0.1.0-mvp",
    lifespan=lifespan,
)


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> FileResponse:
    """Same icon as the desktop shortcut and the dashboard window, so the
    Swagger /docs browser tab isn't the generic FastAPI one."""
    from .. import paths

    return FileResponse(paths.REPO_ROOT / "assets" / "cervix_via_ai.ico")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    info = _startup_info or warm_up()
    return HealthResponse(
        status="ok",
        model_version=info["checkpoint"],
        architecture=info["architecture"],
        image_size=info["image_size"],
        device=info["device"],
        classification_threshold=info["classification_threshold"],
        active_model=info.get("active_model", "best"),
        roi_crop=bool(info.get("roi_crop", False)),
    )


@app.get("/demo-images", response_model=list[DemoImageInfo])
def list_demo_images() -> list[DemoImageInfo]:
    return [
        DemoImageInfo(
            image_id=d.image_id,
            case_id=d.case_id,
            ground_truth_label=d.ground_truth_label,
            role=d.role,
        )
        for d in DEMO_IMAGES.values()
    ]


@app.post("/predict", response_model=AssessmentResponse)
def predict(request: PredictRequest) -> AssessmentResponse:
    demo_image = get_demo_image(request.image_id)
    if demo_image is None:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unknown image_id {request.image_id!r}. This MVP only serves "
                "the frozen demo set (see GET /demo-images) — the model "
                "requires a precomputed ROI mask that only those images have. "
                "See ai/vendor/PROVENANCE.md for why."
            ),
        )
    if not demo_image.path.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Registered demo image missing on disk: {demo_image.path}",
        )

    return AssessmentResponse(**_assess_and_record(demo_image, demo_image.path, request.device_id))


def _assess_and_record(demo_image, image_path: Path, device_id: str | None) -> dict[str, Any]:
    """Shared by /predict (image reference) and /devices/captures (uploaded
    pixels): run the AI pipeline on `image_path`, persist the exam, record
    its FHIR ids, and return the AssessmentResponse fields."""
    result = assess_image(image_path)
    record = database.create_examination(
        patient_id=demo_image.case_id,
        device_id=device_id or _PLACEHOLDER_DEVICE_ID,
        image_id=demo_image.image_id,
        result=result,
    )
    database.set_fhir_ids(
        record.exam_id,
        observation_id=build_observation(record)["id"],
        diagnostic_report_id=build_diagnostic_report(record)["id"],
    )
    return dict(
        exam_id=record.exam_id,
        image_id=demo_image.image_id,
        image_path=result.image_path,
        ai_classification=result.risk_category,
        label=result.label,
        model_confidence=result.probability_high_grade,
        threshold=result.threshold,
        risk_category=result.risk_category,
        region=result.bounding_box,
        gradcam_url=f"/gradcam/{demo_image.image_id}",
        recommendation=result.recommendation,
        model_version=result.model_version,
        roi_cropped=result.roi_cropped,
        inference_seconds=result.inference_seconds,
    )


_MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_demo_hashes: dict[str, str] = {}


def _demo_image_by_hash(digest: str):
    if not _demo_hashes:
        for d in DEMO_IMAGES.values():
            if d.path.exists():
                _demo_hashes[hashlib.sha256(d.path.read_bytes()).hexdigest()] = d.image_id
    image_id = _demo_hashes.get(digest)
    return get_demo_image(image_id) if image_id else None


@app.post("/devices/captures", response_model=DeviceCaptureResponse)
def upload_capture(upload: DeviceCaptureUpload) -> DeviceCaptureResponse:
    """A device uploads the captured JPEG itself (base64), as a real IoHT
    camera would, instead of referencing an archived image.

    The bytes are decoded, size-checked, hash-checked against the device's
    own SHA-256 and verified to be a real image. The frozen model only runs
    on-distribution with a precomputed ROI mask, so the upload is classified
    only when its pixels are byte-identical to a registered demo image (whose
    mask exists). Any other image is rejected with 422 and is NOT stored —
    the server never keeps an image it cannot account for.
    """
    try:
        data = base64.b64decode(upload.image_base64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=422, detail="image_base64 is not valid base64.")
    if not data:
        raise HTTPException(status_code=422, detail="Empty upload.")
    if len(data) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Upload larger than {_MAX_UPLOAD_BYTES} bytes.")

    digest = hashlib.sha256(data).hexdigest()
    integrity_verified = False
    if upload.sha256:
        if upload.sha256.lower() != digest:
            raise HTTPException(
                status_code=422,
                detail="Integrity check failed: the SHA-256 sent by the device does not match the received bytes.",
            )
        integrity_verified = True

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
    except Exception:
        raise HTTPException(status_code=415, detail="Upload is not a readable image.")

    demo_image = _demo_image_by_hash(digest)
    if demo_image is None:
        raise HTTPException(
            status_code=422,
            detail=(
                "Image received and verified, but not classified: the frozen model "
                "needs a precomputed ROI mask, which only the registered demo images "
                "have (live ROI segmentation is future work — see ai/vendor/PROVENANCE.md). "
                "The upload was not stored."
            ),
        )

    capture_id = upload.capture_id or str(uuid.uuid4())
    if not re.fullmatch(r"[A-Za-z0-9-]{1,64}", capture_id):
        raise HTTPException(status_code=422, detail="capture_id must be 1-64 letters, digits or hyphens.")
    from .. import paths

    # File stem must equal the image id: assess_image looks up the ROI mask by stem.
    stored = paths.REPO_ROOT / "data" / "uploads" / capture_id / f"{demo_image.image_id}.jpg"
    stored.parent.mkdir(parents=True, exist_ok=True)
    stored.write_bytes(data)

    fields = _assess_and_record(demo_image, stored, upload.device_id)
    return DeviceCaptureResponse(
        **fields,
        capture_id=capture_id,
        received_bytes=len(data),
        sha256=digest,
        integrity_verified=integrity_verified,
    )


@app.get("/examinations", response_model=list[ExaminationSummary])
def list_examinations(limit: int = 20, status: str | None = None) -> list[ExaminationSummary]:
    """History table for the dashboard — most recent first. `status`:
    omit for everything, "pending" for the Specialist Evaluation queue,
    "reviewed" for the Results screen."""
    return [
        ExaminationSummary(
            exam_id=r.exam_id,
            patient_id=r.patient_id,
            device_id=r.device_id,
            image_id=r.image_id,
            created_at=r.created_at,
            prediction_label=r.prediction_label,
            confidence=r.confidence,
            review_status=r.review_status,
            specialist_decision=r.specialist_decision,
        )
        for r in database.list_examinations(limit=limit, review_status=status)
    ]


@app.delete("/examinations")
def reset_examinations() -> dict[str, int]:
    """Settings screen's "Reset" button: wipes every examination record so
    a demo session can start over — the images captured, reviewed and
    transmitted so far, not the demo image library itself (GET
    /demo-images), which is fixed, read-only sample data (see
    app/demo_registry.py)."""
    return {"deleted": database.delete_all_examinations()}


@app.get("/examinations/{exam_id}", response_model=ExaminationResponse)
def get_examination(exam_id: str) -> ExaminationResponse:
    record = database.get_examination(exam_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"No examination with id {exam_id!r}")
    return ExaminationResponse(
        exam_id=record.exam_id,
        patient_id=record.patient_id,
        device_id=record.device_id,
        image_id=record.image_id,
        image_path=record.image_path,
        created_at=record.created_at,
        model_version=record.model_version,
        prediction_label=record.prediction_label,
        confidence=record.confidence,
        threshold=record.threshold,
        bounding_box=record.bounding_box,
        gradcam_url=f"/gradcam/{record.image_id}",
        roi_cropped=record.roi_cropped,
        recommendation=record.recommendation,
        fhir_observation_id=record.fhir_observation_id,
        fhir_diagnosticreport_id=record.fhir_diagnosticreport_id,
        review_status=record.review_status,
        specialist_id=record.specialist_id,
        specialist_decision=record.specialist_decision,
        specialist_note=record.specialist_note,
        reviewed_at=record.reviewed_at,
    )


@app.post("/examinations/{exam_id}/review", response_model=ExaminationResponse)
def review_examination(exam_id: str, request: ReviewRequest) -> ExaminationResponse:
    """The Specialist Evaluation screen's write path: a gynecologist/
    pathologist confirms or overrides one AI-assisted assessment. This is
    the only mutation on an examination after it's created — the AI result
    itself is never edited, only annotated with a clinical decision."""
    if database.get_examination(exam_id) is None:
        raise HTTPException(status_code=404, detail=f"No examination with id {exam_id!r}")
    record = database.set_review(
        exam_id, specialist_id=request.specialist_id, decision=request.decision, note=request.note
    )
    return get_examination(record.exam_id)


@app.get("/results/{exam_id}", response_model=ResultResponse)
def get_result(exam_id: str) -> ResultResponse:
    record = database.get_examination(exam_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"No examination with id {exam_id!r}")
    risk_category = (
        "High-risk pattern"
        if record.prediction_label == "high_grade_or_cancer"
        else "No high-risk pattern detected"
    )
    return ResultResponse(
        exam_id=record.exam_id,
        ai_classification=risk_category,
        label=record.prediction_label,
        model_confidence=record.confidence,
        threshold=record.threshold,
        region=record.bounding_box,
        gradcam_url=f"/gradcam/{record.image_id}",
        recommendation=record.recommendation,
        model_version=record.model_version,
    )


@app.get("/images/{image_id}")
def get_image(image_id: str) -> FileResponse:
    """Serves the raw (pre-ROI-crop) demo image — what FHIR Media.content.url
    points to. Separate from /gradcam/{image_id}, which serves the derived
    explainability overlay."""
    demo_image = get_demo_image(image_id)
    if demo_image is None or not demo_image.path.exists():
        raise HTTPException(status_code=404, detail=f"Unknown image_id {image_id!r}")
    return FileResponse(demo_image.path, media_type="image/jpeg")


@app.get("/fhir/examinations/{exam_id}")
def get_fhir_examination(exam_id: str) -> dict:
    """One exam's full FHIR picture: Patient, Device, Encounter, Observation,
    DiagnosticReport, Media, as a `collection` Bundle. See app/fhir/builders.py
    for what is and is not validated/coded against real terminology."""
    record = database.get_examination(exam_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"No examination with id {exam_id!r}")
    return build_examination_bundle(record)


@app.get("/fhir/patient/{patient_id}")
def get_fhir_patient(patient_id: str) -> dict:
    """Every exam on file for one pseudonymous patient id, as a `searchset`
    Bundle — the single-query view of a patient's VIA history the course
    brief's interoperability requirement is meant to demonstrate."""
    records = database.list_examinations_by_patient(patient_id)
    if not records:
        raise HTTPException(
            status_code=404,
            detail=f"No examinations on file for patient_id {patient_id!r}",
        )
    return build_patient_bundle(patient_id, records)


def _latest_capture_time(image_id: str) -> str | None:
    """Capture time of the most recent exam of `image_id` (None if never
    captured) — the DICOM study date, and the seed of its stable Unique Identifiers (UIDs)."""
    for record in database.list_examinations(limit=1000):
        if record.image_id == image_id:
            return record.created_at
    return None


@app.get("/dicom/{image_id}")
def get_dicom(image_id: str) -> Response:
    """A real, on-demand DICOM Secondary Capture built from the archive
    JPEG — see app/dicom_convert.py's own docstring for why this moved out
    of the dashboard process and into the API, and why FHIR's Media
    resource for this exam (app/fhir/builders.py) now links here too."""
    demo_image = get_demo_image(image_id)
    if demo_image is None or not demo_image.path.exists():
        raise HTTPException(status_code=404, detail=f"Unknown image_id {image_id!r}")
    dcm_bytes, _tags = dicom_convert.build_dicom(
        demo_image.path, image_id=image_id, case_id=demo_image.case_id, role=demo_image.role,
        captured_at=_latest_capture_time(image_id),
    )
    return Response(
        content=dcm_bytes,
        media_type="application/dicom",
        headers={"Content-Disposition": f'attachment; filename="{image_id}.dcm"'},
    )


@app.get("/dicom/{image_id}/tags")
def get_dicom_tags(image_id: str) -> dict[str, str]:
    """The tag dict the DICOM Conversion screen renders as a table — kept
    as its own endpoint (rather than parsing the .dcm bytes again in the
    dashboard) so the dashboard needs no DICOM-parsing library of its own."""
    demo_image = get_demo_image(image_id)
    if demo_image is None or not demo_image.path.exists():
        raise HTTPException(status_code=404, detail=f"Unknown image_id {image_id!r}")
    _dcm_bytes, tags = dicom_convert.build_dicom(
        demo_image.path, image_id=image_id, case_id=demo_image.case_id, role=demo_image.role,
        captured_at=_latest_capture_time(image_id),
    )
    return tags


@app.get("/dicom/{image_id}/preview")
def get_dicom_preview(image_id: str) -> Response:
    """PNG re-decoded from the DICOM PixelData via dcmread().pixel_array —
    the round-trip proof the DICOM Conversion screen displays, rendered
    server-side so the dashboard only ever requests a URL, same as
    GET /gradcam/{image_id}."""
    demo_image = get_demo_image(image_id)
    if demo_image is None or not demo_image.path.exists():
        raise HTTPException(status_code=404, detail=f"Unknown image_id {image_id!r}")
    dcm_bytes, _tags = dicom_convert.build_dicom(
        demo_image.path, image_id=image_id, case_id=demo_image.case_id, role=demo_image.role,
        captured_at=_latest_capture_time(image_id),
    )
    png_bytes = dicom_convert.render_preview_png(dcm_bytes)
    return Response(content=png_bytes, media_type="image/png")


@app.get("/gradcam/{image_id}")
def get_gradcam(image_id: str) -> FileResponse:
    demo_image = get_demo_image(image_id)
    if demo_image is None:
        raise HTTPException(status_code=404, detail=f"Unknown image_id {image_id!r}")

    from ..paths import OUTPUTS_DIR

    overlay_path = OUTPUTS_DIR / "gradcam" / f"{image_id}_gradcam.png"
    if not overlay_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No Grad-CAM overlay yet for {image_id!r} — call POST /predict first.",
        )
    return FileResponse(overlay_path, media_type="image/png")


@app.get("/xai-panel/{image_id}")
def get_xai_panel(image_id: str) -> FileResponse:
    """Multi-method (Grad-CAM++/Grad-CAM/Eigen-CAM) explainability panel —
    see app/xai_panel.py's own docstring for what it shows and why its
    displayed probability can differ slightly from GET /predict's own
    (ROI-cropped) classification. Generated on first request, then cached —
    same pattern as GET /dicom/{image_id}/preview, just cached since this
    one costs noticeably more than a DICOM round-trip."""
    demo_image = get_demo_image(image_id)
    if demo_image is None or not demo_image.path.exists():
        raise HTTPException(status_code=404, detail=f"Unknown image_id {image_id!r}")

    from ..paths import OUTPUTS_DIR

    panel_path = OUTPUTS_DIR / "xai_panel" / f"{image_id}_xai.png"
    if not panel_path.exists():
        from ..xai_panel import generate_xai_panel

        generate_xai_panel(demo_image.path, image_id)
    return FileResponse(panel_path, media_type="image/png")
