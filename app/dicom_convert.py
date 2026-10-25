"""JPEG -> DICOM conversion — backend, not frontend.

Moved here from `frontend/pages/dicom.py` to fix an architecture violation:
every other derived artifact (Grad-CAM++ overlays, FHIR bundles) is computed
by the API and handed to the dashboard as bytes/JSON over HTTP — the
dashboard itself never imports a model or a conversion library directly
(see `frontend/api_client.py`'s own docstring, "the UI process never
imports the model, the database, or the FHIR builders directly"). Before
this change, `pydicom` ran inside the NiceGUI process, the one exception to
that rule; now the API is the single place that builds a DICOM dataset, via
`GET /dicom/{image_id}`, `/dicom/{image_id}/tags`, and
`/dicom/{image_id}/preview` (app/api/main.py), and the dashboard is back to
being a thin HTTP client for it, same as everything else.

It also means the DICOM Secondary Capture this produces can be referenced
from a real place in the interoperability layer: `app/fhir/builders.py`
attaches it to the examination Bundle as a second `Media` resource
(`contentType: application/dicom`), alongside the existing JPEG one — DICOM
is now part of what Transmission actually sends, not only a standalone
conversion demo.

Produces a genuine, spec-valid DICOM Secondary Capture object (SOP Class
`1.2.840.10008.5.1.4.1.1.7` — NEMA PS3.3's own Information Object
Definition for "a derived or converted image", not a native modality
acquisition) built live from the source JPEG's own pixel data. It is real
DICOM, produced by a real conversion — not a claim that the imaging device
itself produced DICOM natively (see docs/architecture.md's "DICOM" section).
"""
from __future__ import annotations

import io
from datetime import datetime, timezone

import numpy as np
from PIL import Image
from pydicom import dcmread
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid


def build_dicom(jpeg_path, *, image_id: str, case_id: str, role: str) -> tuple[bytes, dict[str, str]]:
    """Reads the archive JPEG straight off disk (this runs inside the API
    process, same as `GET /images/{image_id}` and `GET /gradcam/{image_id}`
    already do) and returns (dicom_bytes, tag_dict)."""
    img = Image.open(jpeg_path).convert("RGB")
    arr = np.array(img)
    rows, cols, _samples = arr.shape

    sop_instance_uid = generate_uid()
    study_instance_uid = generate_uid()
    series_instance_uid = generate_uid()

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(None, {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False

    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = sop_instance_uid
    ds.StudyInstanceUID = study_instance_uid
    ds.SeriesInstanceUID = series_instance_uid
    ds.Modality = "SC"
    ds.ConversionType = "WSD"  # workstation-converted, i.e. not device-native
    ds.ImageType = ["DERIVED", "SECONDARY"]

    now = datetime.now(timezone.utc)
    ds.StudyDate = now.strftime("%Y%m%d")
    ds.StudyTime = now.strftime("%H%M%S")
    ds.ContentDate = ds.StudyDate
    ds.ContentTime = ds.StudyTime

    # Pseudonymous case id only — same demo dataset id shown throughout the
    # rest of this dashboard, no real patient identity anywhere in this repo.
    ds.PatientID = case_id
    ds.PatientName = case_id
    ds.PatientBirthDate = ""
    ds.PatientSex = ""

    ds.StudyDescription = "Cervix-VIA AI demo archive — JPEG to DICOM conversion"
    ds.SeriesDescription = f"{image_id} ({role})"
    ds.Manufacturer = "Cervix-VIA AI (software conversion, not a device)"

    ds.Rows = rows
    ds.Columns = cols
    ds.SamplesPerPixel = 3
    ds.PhotometricInterpretation = "RGB"
    ds.PlanarConfiguration = 0
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = arr.tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    dcm_bytes = buf.getvalue()

    tags = {
        "SOP Class UID": f"{ds.SOPClassUID} (Secondary Capture Image Storage)",
        "SOP Instance UID": str(ds.SOPInstanceUID),
        "Study Instance UID": str(ds.StudyInstanceUID),
        "Series Instance UID": str(ds.SeriesInstanceUID),
        "Modality": str(ds.Modality),
        "Conversion Type": f"{ds.ConversionType} (workstation-converted)",
        "Patient ID": str(ds.PatientID),
        "Rows x Columns": f"{ds.Rows} x {ds.Columns}",
        "Photometric Interpretation": str(ds.PhotometricInterpretation),
        "Bits Allocated": str(ds.BitsAllocated),
        "Transfer Syntax UID": str(ds.file_meta.TransferSyntaxUID),
        "File size": f"{len(dcm_bytes):,} bytes",
    }
    return dcm_bytes, tags


def render_preview_png(dcm_bytes: bytes) -> bytes:
    """Reads the just-written bytes back with dcmread() and re-decodes
    pixel_array into a PNG — the round-trip proof step, done server-side so
    the dashboard never needs pydicom itself, just an <img> URL."""
    ds = dcmread(io.BytesIO(dcm_bytes))
    arr = ds.pixel_array
    png_buf = io.BytesIO()
    Image.fromarray(arr).save(png_buf, format="PNG")
    return png_buf.getvalue()
