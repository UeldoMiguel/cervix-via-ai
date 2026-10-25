"""HTTP client to the Cervix-VIA AI API — the dashboard's only way of
talking to the backend, matching the sibling dashboards' `data_access.py`
split: the UI process never imports the model, the database, or the FHIR
builders directly, only this thin HTTP layer (project plan §6.2: "Dashboard
— NiceGUI, calling the API over HTTP").
"""
from __future__ import annotations

from typing import Any

import requests

from .config import api_base_url

_TIMEOUT = 30


def health() -> dict[str, Any]:
    r = requests.get(f"{api_base_url()}/health", timeout=_TIMEOUT)
    r.raise_for_status()
    return r.json()


def demo_images() -> list[dict[str, Any]]:
    r = requests.get(f"{api_base_url()}/demo-images", timeout=_TIMEOUT)
    r.raise_for_status()
    return r.json()


def fhir_examination_bundle(exam_id: str) -> dict[str, Any]:
    r = requests.get(f"{api_base_url()}/fhir/examinations/{exam_id}", timeout=_TIMEOUT)
    r.raise_for_status()
    return r.json()


def list_examinations(limit: int = 20, status: str | None = None) -> list[dict[str, Any]]:
    """`status`: None for every exam, "pending" for the Specialist
    Evaluation queue, "reviewed" for the Results screen."""
    params: dict[str, Any] = {"limit": limit}
    if status is not None:
        params["status"] = status
    r = requests.get(f"{api_base_url()}/examinations", params=params, timeout=_TIMEOUT)
    r.raise_for_status()
    return r.json()


def latest_per_image(exams: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only the most recent exam for each `image_id` — the demo's
    12-image library gets re-captured over and over across a session, so an
    unfiltered listing shows the same image's evaluation many times over.
    Relies on the API's own `ORDER BY created_at DESC` (repository.py) —
    the first occurrence of an image_id, scanning in the list's own order,
    is its newest exam — so this is a plain first-seen filter, not a sort.
    Every page that lists exams (Transmission, Specialist Evaluation,
    Results, Examination History, Overview, Data Acquisition) calls this
    on what it gets back, so "one row per image, newest first" is a single
    rule enforced in one place rather than repeated per page."""
    seen: set[str] = set()
    deduped = []
    for e in exams:
        image_id = e["image_id"]
        if image_id in seen:
            continue
        seen.add(image_id)
        deduped.append(e)
    return deduped


def latest_exam_per_image(status: str | None = None, limit: int = 1000) -> list[dict[str, Any]]:
    """Each image's single most recent exam, optionally kept only if that
    exam currently has `status`. Filtering by status BEFORE deduping (i.e.
    `latest_per_image(list_examinations(status="pending"))`) has a bug:
    if an image was captured, reviewed, then re-captured and left pending
    again, that's fine — but if an image has an older pending duplicate
    AND a newer reviewed one, filtering to "pending" first throws away the
    newer reviewed exam and dedup then surfaces the stale pending one,
    making an already-reviewed image reappear in the queue. Fetching every
    exam, deduping to each image's true overall-latest first, and filtering
    by status only after — checking what that one newest exam's own status
    actually is — is the only order that can't resurrect a stale duplicate
    this way. Used by Specialist Evaluation ("pending") and Results
    ("reviewed"); Transmission also wants "pending" for the same reason."""
    latest = latest_per_image(list_examinations(limit=limit))
    if status is not None:
        latest = [e for e in latest if e["review_status"] == status]
    return latest


def reset_examinations() -> dict[str, Any]:
    """Settings screen's "Reset" button — wipes every examination record
    server-side (DELETE /examinations), so the images captured, reviewed
    and transmitted this session stop showing up anywhere (Data
    Acquisition, Specialist Evaluation, Results, Examination History).
    Returns `{"deleted": <count>}`."""
    r = requests.delete(f"{api_base_url()}/examinations", timeout=_TIMEOUT)
    r.raise_for_status()
    return r.json()


def get_examination(exam_id: str) -> dict[str, Any]:
    r = requests.get(f"{api_base_url()}/examinations/{exam_id}", timeout=_TIMEOUT)
    r.raise_for_status()
    return r.json()


def submit_review(exam_id: str, *, specialist_id: str, decision: str, note: str = "") -> dict[str, Any]:
    r = requests.post(
        f"{api_base_url()}/examinations/{exam_id}/review",
        json={"specialist_id": specialist_id, "decision": decision, "note": note},
        timeout=_TIMEOUT,
    )
    r.raise_for_status()
    return r.json()


def image_url(image_id: str) -> str:
    return f"{api_base_url()}/images/{image_id}"


def image_bytes(image_id: str) -> bytes:
    """Raw JPEG bytes for `image_id` — used by the DICOM Conversion page to
    render the "original JPEG" side of its before/after comparison as a
    data URI (NiceGUI's `ui.image` needs bytes for that, a URL for the
    live `/images/{image_id}` display everywhere else)."""
    r = requests.get(image_url(image_id), timeout=_TIMEOUT)
    r.raise_for_status()
    return r.content


def gradcam_url(image_id: str) -> str:
    return f"{api_base_url()}/gradcam/{image_id}"


def xai_panel_url(image_id: str) -> str:
    """Multi-method (Grad-CAM++/Grad-CAM/Eigen-CAM) explainability panel —
    see app/xai_panel.py's own docstring for what it shows and why its own
    displayed probability can differ slightly from the page's main result."""
    return f"{api_base_url()}/xai-panel/{image_id}"


def dicom_url(image_id: str) -> str:
    return f"{api_base_url()}/dicom/{image_id}"


def dicom_bytes(image_id: str) -> bytes:
    """The actual .dcm bytes — for the "Download .dcm file" button. The
    conversion itself runs in the API (app/dicom_convert.py), not here."""
    r = requests.get(dicom_url(image_id), timeout=_TIMEOUT)
    r.raise_for_status()
    return r.content


def dicom_tags(image_id: str) -> dict[str, str]:
    r = requests.get(f"{dicom_url(image_id)}/tags", timeout=_TIMEOUT)
    r.raise_for_status()
    return r.json()


def dicom_preview_url(image_id: str) -> str:
    """PNG re-decoded server-side from the DICOM's own PixelData — the
    round-trip proof image, rendered by the API so the dashboard needs no
    DICOM-parsing library of its own."""
    return f"{dicom_url(image_id)}/preview"
