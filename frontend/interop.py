"""Interoperability sections rendered at the bottom of every pertinent page
— five accordions (Interoperability layers, JSON payload, XML payload, REST
example, Data transmission code example). Nothing is hand-written — every
payload/REST/code block below is generated live from whatever this
deployment's own API actually returns for a real, currently-stored exam
(`api_client`, the same thin HTTP client every other page uses), and is
honest when there isn't one yet rather than inventing a placeholder.

Pertinent pages (called from `layout.montar_layout`, see `PERTINENT_ROUTES`):
Capture & Assess, Data Acquisition, DICOM Conversion, Transmission,
Specialist Evaluation, Results — the six screens where interoperability is
actually the subject, not History/Settings/Home/Overview.
"""
from __future__ import annotations

import json
from typing import Any

from nicegui import ui

from . import api_client
from .config import api_base_url

PERTINENT_ROUTES = {
    "/capture",
    "/data-acquisition",
    "/dicom",
    "/transmission",
    "/evaluation",
    "/results",
}

# route -> (resourceType to pull out of the exam's real FHIR Bundle, an
# optional Media.content.contentType filter, and the human label shown
# above the payload). `None` resourceType means "show the whole Bundle".
_ROUTE_RESOURCE: dict[str, tuple[str | None, str | None, str]] = {
    "/capture": ("Observation", None, "Observation — the AI-assisted VIA finding"),
    "/data-acquisition": ("Patient", None, "Patient — pseudonymous archive identity"),
    "/dicom": ("Media", "application/dicom", "Media — the DICOM Secondary Capture"),
    "/transmission": (None, None, "Bundle — the full exam payload (what this page's own \"Transmit\" button sends)"),
    "/evaluation": ("DiagnosticReport", None, "DiagnosticReport — the report under review"),
    "/results": (None, None, "Bundle — the full exam payload, AI + specialist combined"),
}


# ─────────────────────────────────────────────────────────────────────────
# Pick a real exam to source every example from — never a fabricated one.
# ─────────────────────────────────────────────────────────────────────────
def _pick_record(route: str) -> tuple[dict[str, Any] | None, str | None]:
    """The real exam this route's examples are generated from, plus an
    honesty note when the page's own ideal status (pending for Specialist
    Evaluation, reviewed for Results) isn't on file yet and a fallback exam
    is shown instead. Returns `(None, None)` only when there is no exam on
    file at all — nothing to fabricate a payload from."""
    note: str | None = None
    candidates: list[dict[str, Any]] = []
    if route == "/evaluation":
        candidates = api_client.latest_exam_per_image(status="pending")
        if not candidates:
            note = "No exam is currently pending review — showing the most recent exam on file instead."
    elif route == "/results":
        candidates = api_client.latest_exam_per_image(status="reviewed")
        if not candidates:
            note = "No exam has been reviewed by a specialist yet — showing the most recent exam on file instead (run one through Specialist Evaluation to see a reviewed example)."

    if not candidates:
        candidates = api_client.list_examinations(limit=1)
        if not candidates:
            return None, None

    record = api_client.get_examination(candidates[0]["exam_id"])
    return record, note


def _bundle_resources(exam_id: str) -> list[dict[str, Any]]:
    bundle = api_client.fhir_examination_bundle(exam_id)
    return [entry["resource"] for entry in bundle.get("entry", [])]


def _find_resource(
    resources: list[dict[str, Any]], resource_type: str, content_type: str | None
) -> dict[str, Any] | None:
    for resource in resources:
        if resource.get("resourceType") != resource_type:
            continue
        if content_type is not None and resource.get("content", {}).get("contentType") != content_type:
            continue
        return resource
    return None


# ─────────────────────────────────────────────────────────────────────────
# A generic, real-data-preserving FHIR JSON -> XML conversion, following
# the spec's own element-per-field / value-attribute-on-primitives rule
# (HL7 FHIR R4, "XML Representation of Resources") — the same real data as
# the JSON panel above it, just serialized the other way FHIR defines.
# Same honesty caveat as app/fhir/builders.py's own resources: hand-written
# against the spec's shape, not run through an XML schema validator.
# ─────────────────────────────────────────────────────────────────────────
def _xml_escape(value: Any) -> str:
    text = "true" if value is True else "false" if value is False else str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _element_name(tag: str, value: Any) -> str:
    """A Bundle.entry.resource wraps the real resource type as its own
    element (e.g. `<Patient>`), never a literal `<resource>` tag — the one
    FHIR-XML rule that doesn't fall out of the generic pattern below."""
    if tag == "resource" and isinstance(value, dict) and "resourceType" in value:
        return value["resourceType"]
    return tag


def _render_node(tag: str, value: Any, indent: int) -> str:
    pad = "  " * indent
    name = _element_name(tag, value)
    if isinstance(value, dict):
        children = {k: v for k, v in value.items() if k != "resourceType"}
        inner = _render_children(children, indent + 1)
        return f"{pad}<{name}/>" if not inner else f"{pad}<{name}>\n{inner}\n{pad}</{name}>"
    if isinstance(value, list):
        return "\n".join(_render_node(tag, item, indent) for item in value)
    return f'{pad}<{name} value="{_xml_escape(value)}"/>'


def _render_children(obj: dict[str, Any], indent: int) -> str:
    return "\n".join(_render_node(k, v, indent) for k, v in obj.items())


def json_to_fhir_xml(resource: dict[str, Any]) -> str:
    resource_type = resource["resourceType"]
    children = {k: v for k, v in resource.items() if k != "resourceType"}
    inner = _render_children(children, 1)
    return f'<{resource_type} xmlns="http://hl7.org/fhir">\n{inner}\n</{resource_type}>'


# ─────────────────────────────────────────────────────────────────────────
# Interoperability layers — this project's own choices.
# ─────────────────────────────────────────────────────────────────────────
_SYNTACTIC = (
    "HL7 FHIR R4 resources as plain JSON over REST (FastAPI/Uvicorn) — "
    "Content-Type: application/json, not application/fhir+json (no content "
    "negotiation implemented, see app/api/main.py); DICOM PS3.10 files "
    "(Explicit VR Little Endian) for the converted image; UTF-8 throughout."
)
_SEMANTIC_SHARED = (
    "LOINC 29757-2 (colposcopy study) for Observation/DiagnosticReport.code; "
    "SNOMED CT 22725004 / 260385009 for the coded finding — cross-checked "
    "against public secondary sources only, not a live terminology server "
    "(see app/fhir/builders.py's own honesty note)."
)
_SEMANTIC_BY_ROUTE = {
    "/capture": "Observation.component carries AI confidence and the decision threshold as "
                "UCUM-coded Quantities (code \"1\", i.e. a dimensionless probability).",
    "/data-acquisition": "Patient.identifier is the IARC dataset's own pseudonymous case id "
                         "(e.g. iarc_case_024) — never a real identifier (see docs/privacy.md, §17).",
    "/dicom": "DICOM PS3.3 Secondary Capture Image Information Object Definition (IOD) (Service-Object Pair (SOP) Class 1.2.840.10008.5.1.4.1.1.7) — "
              "the correct DICOM class for a converted photographic image, not a native "
              "modality acquisition (see docs/architecture.md, 'DICOM').",
    "/transmission": "The Bundle carries two Media resources for the same image — image/jpeg "
                     "(the acquisition format) and application/dicom (converted on demand) — "
                     "no DICOM ImagingStudy, since there is no DICOM series here.",
    "/evaluation": "DiagnosticReport.conclusion is generated once, at capture time, from the AI "
                  "result alone — the specialist's confirm/override decision (POST "
                  "/examinations/{exam_id}/review) is stored in the exam record but not yet "
                  "folded back into a FHIR resource of its own (no ServiceRequest/Task in this "
                  "MVP's scope — see app/fhir/builders.py's own scope note).",
    "/results": "Same Bundle as Transmission — Results reads the specialist decision from the "
               "exam record directly (GET /examinations/{exam_id}), not from a FHIR resource.",
}
_ORGANIZATIONAL = (
    "No authentication or access control on this MVP's API (see docs/privacy.md, "
    "'Access control' gap) — anyone reaching the port can call every endpoint; "
    "every patient/case id is the IARC dataset's own pseudonymous id, never a "
    "real identity; academic-prototype governance only — no data-sharing "
    "agreement, ethics-committee approval, or production deployment claimed; "
    "not registered with ANVISA as software as a medical device (RDC "
    "657/2022) — an academic prototype, not a regulated product."
)


def _interop_rows(route: str) -> list[dict[str, str]]:
    return [
        {"layer": "Syntactic (structure / format)", "detail": _SYNTACTIC},
        {"layer": "Semantic (meaning — on this page)",
         "detail": _SEMANTIC_BY_ROUTE.get(route, _SEMANTIC_BY_ROUTE["/capture"])},
        {"layer": "Semantic (shared code systems)", "detail": _SEMANTIC_SHARED},
        {"layer": "Organizational (governance / trust)", "detail": _ORGANIZATIONAL},
    ]


# ─────────────────────────────────────────────────────────────────────────
# REST example — a real, copy-pasteable curl call against THIS deployment's
# own running API, using a real exam/image id currently on file.
# ─────────────────────────────────────────────────────────────────────────
def _rest_example(route: str, record: dict[str, Any] | None, image_id: str) -> str:
    base = api_base_url()
    if route == "/dicom":
        return (
            f"curl {base}/dicom/{image_id}/tags\n"
            f"curl {base}/dicom/{image_id} -o {image_id}.dcm\n"
            f"curl {base}/dicom/{image_id}/preview -o {image_id}_preview.png"
        )
    if route == "/data-acquisition":
        return f"curl {base}/demo-images\ncurl \"{base}/examinations?limit=1000\""
    if record is None:
        return (
            f"curl -X POST {base}/predict -H \"Content-Type: application/json\" "
            f"-d '{{\"image_id\": \"{image_id}\", \"device_id\": \"cervicam-sim-dashboard\"}}'"
        )
    exam_id = record["exam_id"]
    if route == "/capture":
        return (
            "# 1) Reference transport — the device names an archived image\n"
            f"curl -X POST {base}/predict -H \"Content-Type: application/json\" "
            f"-d '{{\"image_id\": \"{image_id}\", \"device_id\": \"cervicam-sim-dashboard\"}}'\n\n"
            "# 2) Upload transport — the device sends the JPEG bytes + SHA-256\n"
            f"IMG=data/demo/{image_id}.jpg\n"
            f"curl -X POST {base}/devices/captures -H \"Content-Type: application/json\" \\\n"
            "  -d \"{\\\"device_id\\\": \\\"cervicam-sim-01\\\", "
            "\\\"filename\\\": \\\"capture.jpg\\\", "
            "\\\"image_base64\\\": \\\"$(base64 -w0 $IMG)\\\", "
            "\\\"sha256\\\": \\\"$(sha256sum $IMG | cut -d' ' -f1)\\\"}\""
        )
    if route in ("/transmission", "/results"):
        return f"curl {base}/fhir/examinations/{exam_id}"
    if route == "/evaluation":
        return (
            f"curl {base}/examinations/{exam_id}\n\n"
            f"curl -X POST {base}/examinations/{exam_id}/review \\\n"
            '  -H "Content-Type: application/json" -d \'{\n'
            '    "specialist_id": "specialist-01",\n'
            '    "decision": "Confirmed AI finding",\n'
            '    "note": ""\n  }\''
        )
    return f"curl {base}/examinations/{exam_id}"


# ─────────────────────────────────────────────────────────────────────────
# Data transmission — code example: real code from this exact codebase,
# not a fabricated snippet.
# ─────────────────────────────────────────────────────────────────────────
_CODE_EXAMPLES: dict[str, tuple[str, str]] = {
    "/capture": (
        "device_simulator/simulator.py -> POST /predict (app/api/main.py)",
        'from device_simulator.simulator import CervicalImagingDeviceSimulator, DeviceProfile\n'
        'from frontend.config import api_base_url\n\n'
        'sim = CervicalImagingDeviceSimulator(\n'
        '    DeviceProfile(device_id="cervicam-sim-dashboard"), api_url=api_base_url())\n'
        'record = sim.run_one("AABY1")   # captures + POSTs a reference (POST /predict)\n'
        'record = sim.run_one("AABY1", upload=True)\n'
        '# ^ sends the JPEG bytes base64 + SHA-256 (POST /devices/captures);\n'
        '#   the server re-hashes them and rejects any mismatch\n',
    ),
    "/data-acquisition": (
        "frontend/pages/data_acquisition.py — the archive listing this page renders",
        'images = api_client.demo_images()                       # GET /demo-images\n'
        'exams = api_client.list_examinations(limit=1000)        # GET /examinations\n'
        'processed_ids = {e["image_id"] for e in exams}\n',
    ),
    "/dicom": (
        "frontend/pages/dicom.py — live JPEG -> DICOM conversion",
        'tags = api_client.dicom_tags(image_id)       # GET /dicom/{image_id}/tags\n'
        'dcm_bytes = api_client.dicom_bytes(image_id)  # GET /dicom/{image_id}\n',
    ),
    "/transmission": (
        "frontend/pages/transmission.py — the real GET this page's own button performs",
        'response = requests.get(f"{api_base_url()}/fhir/examinations/{exam_id}", timeout=30)\n'
        'response.raise_for_status()\n'
        'bundle = response.json()   # FHIR R4 Bundle, type=collection\n',
    ),
    "/evaluation": (
        "frontend/api_client.py — the specialist's write-back",
        'api_client.submit_review(\n'
        '    exam_id, specialist_id="specialist-01",\n'
        '    decision="Confirmed AI finding", note="")\n'
        '# -> POST /examinations/{exam_id}/review\n',
    ),
    "/results": (
        "frontend/pages/results.py — AI + specialist decision, combined",
        'record = api_client.get_examination(exam_id)   # GET /examinations/{exam_id}\n'
        '# record["prediction_label"] / ["confidence"] = AI\n'
        '# record["specialist_decision"] / ["specialist_note"] = human\n',
    ),
}


def render(route: str) -> None:
    """Called by `layout.montar_layout()` for every route in
    `PERTINENT_ROUTES`, right after that page's own content."""
    record, note = _pick_record(route)
    images = api_client.demo_images()
    image_id = (record["image_id"] if record else images[0]["image_id"]) if (record or images) else "AABY1"

    with ui.expansion(
        "Interoperability — syntactic · semantic · organizational", icon="account_tree"
    ).classes("w-full mt-2").props("dense"):
        ui.table(
            columns=[
                {"name": "layer", "label": "Component", "field": "layer", "align": "left"},
                {"name": "detail", "label": "What covers it", "field": "detail", "align": "left"},
            ],
            rows=_interop_rows(route), row_key="layer",
        ).props("flat bordered dense wrap-cells").classes("w-full")

    resource_type, content_type, label = _ROUTE_RESOURCE.get(
        route, (None, None, "Bundle — the full exam payload")
    )

    if record is None:
        for title, icon in [
            ("Payload example — JSON (HL7 FHIR)", "data_object"),
            ("Payload example — XML (HL7 FHIR)", "code"),
        ]:
            with ui.expansion(title, icon=icon).classes("w-full mt-2").props("dense"):
                ui.label(
                    "No examination on file yet — run one from Capture & Assess to see "
                    "this section filled with a real payload from this deployment."
                ).classes("text-sm text-grey-6 italic")
    else:
        if note:
            ui.label(note).classes("text-xs text-grey-6 italic mt-1")
        resources = _bundle_resources(record["exam_id"])
        if resource_type is None:
            payload = api_client.fhir_examination_bundle(record["exam_id"])
        else:
            payload = _find_resource(resources, resource_type, content_type) or resources[0]

        with ui.expansion("Payload example — JSON (HL7 FHIR)", icon="data_object").classes(
            "w-full mt-2"
        ).props("dense"):
            ui.label(f"{label} — exam {record['exam_id'][:8]}…, live from this deployment").classes(
                "text-sm text-grey-6 mb-1"
            )
            ui.code(json.dumps(payload, indent=2), language="json").classes("w-full")

        with ui.expansion("Payload example — XML (HL7 FHIR)", icon="code").classes(
            "w-full"
        ).props("dense"):
            ui.label(f"{label} — same real data as the JSON above, serialized as XML").classes(
                "text-sm text-grey-6 mb-1"
            )
            if resource_type is None:
                # A Bundle's own XML root is <Bundle>, not the mixed
                # resourceType-per-entry name _element_name() gives the
                # top level — render its entries as children of <Bundle>.
                ui.code(json_to_fhir_xml(payload), language="xml").classes("w-full")
            else:
                ui.code(json_to_fhir_xml(payload), language="xml").classes("w-full")

    with ui.expansion("REST example — FHIR HTTP API", icon="http").classes("w-full").props("dense"):
        ui.label("Run this against this deployment's own API, right now:").classes(
            "text-sm text-grey-6 mb-1"
        )
        ui.code(_rest_example(route, record, image_id), language="bash").classes("w-full")

    title, code = _CODE_EXAMPLES.get(route, _CODE_EXAMPLES["/capture"])
    with ui.expansion("Data transmission — code example", icon="terminal").classes(
        "w-full"
    ).props("dense"):
        ui.label(title).classes("text-sm text-grey-6 mb-1")
        ui.code(code.rstrip(), language="python").classes("w-full")
