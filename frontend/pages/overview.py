"""Overview — the home screen: one real KPI per page, live from the API.

Same role as the sibling `cachoeirinha-regulation` dashboard's own
`overview.py` (KPIs + shortcuts into the rest of the app) — that project's
own `home.py` deliberately carries "no numbers, no KPIs" on its launcher
cards, so this project's KPI summary belongs here instead, adapted to this
project: instead of a synthetic-cohort analytics page, this summarizes the
real, measured facts about the frozen model and the exams actually run in
this deployment (via the API — never the database directly, same rule as
every other page here). Each of the six pathway tiles below is `kpi_nav()`
— its number IS its own page's headline metric, and clicking it opens that
page.
"""
from __future__ import annotations

import collections

from nicegui import ui

from .. import api_client
from ..layout import montar_layout
from ..widgets import footnote_refs, kpi, kpi_grid, kpi_nav, pipeline_tag
from . import dicom as dicom_page
from . import transmission as transmission_page


_STEPS = [
    ("camera_alt", "1. Capture & Assess",
     "The nurse examines the patient during a VIA screening visit "
     "and captures a cervical image with the imaging device. The image is "
     "immediately classified by the Deep Learning model, with a "
     "Grad-CAM++ explainability overlay."),
    ("perm_media", "2. Data Acquisition",
     "The captured image and its exam metadata are stored in the health "
     "unit's own EMR archive, alongside every other image already on file."),
    ("burst_mode", "3. DICOM Conversion",
     "The archive image is converted, on demand, into a real, spec-valid "
     "DICOM Secondary Capture — attached to the exam's FHIR Bundle as a "
     "second Media resource, not just a standalone demo."),
    ("cloud_sync", "4. Transmission",
     "The exam is encoded as an HL7 FHIR Bundle (JSON) — Patient, Device, "
     "Encounter, Observation, DiagnosticReport, Media — and sent over a "
     "REST API call to the gynecologist/pathologist's system."),
    ("fact_check", "5. Specialist Evaluation",
     "A gynecologist/pathologist reviews the AI-assisted assessment "
     "against the image and either confirms or overrides it. The AI's "
     "own result is never edited, only annotated with the clinical decision."),
    ("assignment_turned_in", "6. Results",
     "The final report — the AI assessment plus the specialist's "
     "decision — is returned to the originating health unit."),
]


# (status icon, status color, topic, honest verdict — no overclaiming: a
# "not applicable" here is as deliberate as a "yes.")
_DIGITAL_HEALTH: list[tuple[str, str, str, str]] = [
    ("check_circle", "#2E7D32", "IoHT",
     "Yes — the Cervical Imaging Device Simulator (device_simulator/) is the "
     "IoHT component: timestamped, device-attributed image capture, external "
     "to the AI service, ingested over a REST endpoint. Same sensor -> "
     "transport -> ingestion -> processing shape as a wearable, just "
     "carrying an image instead of a vitals stream — real-world equivalent: "
     "a cervicography camera or smartphone-attached colposcopy adapter."),
    ("check_circle", "#2E7D32", "Real digital-health problem (low-resource regions, e.g. Sub-Saharan Africa)",
     "Yes — Visual Inspection with Acetic Acid (VIA) is the WHO-recommended "
     "cervical screening method precisely because it needs no lab/cytology "
     "infrastructure; it's the method actually used across Sub-Saharan "
     "Africa and other low-resource settings where Pap smear/HPV testing "
     "isn't available. That's this project's real target use case, not a "
     "hypothetical add-on."),
    ("info", "#EF6C00", "Remote patient monitoring",
     "Partly — worth being precise, since the literature draws a real line "
     "here. WHO's Global Observatory for eHealth [1] and the American "
     "Telemedicine Association separate telehealth into live video, "
     "store-and-forward, and RPM as three distinct modalities: RPM "
     "specifically means serial/continuous collection of a changing "
     "physiological parameter over time to detect trends [2][3]. Per "
     "exam, this system is the store-and-forward modality: one capture, "
     "sent once. The legitimate part of a remote-region argument: because "
     "Examination History keeps every exam under its own patient id, "
     "repeat visits for the same patient over time ARE tracked — closer "
     "to the call-and-recall screening registries WHO's cervical-cancer "
     "elimination strategy calls for in low-resource programs [4][5] "
     "than to RPM's vitals-monitoring sense."),
    ("check_circle", "#2E7D32", "Clinical decision support",
     "Yes — the core design, not an add-on. The AI classifies and "
     "explains (Grad-CAM++); a gynecologist/pathologist always makes the "
     "actual call (Specialist Evaluation). The disclaimer banner mandatory "
     "on every classification-showing page says exactly this."),
    ("check_circle", "#2E7D32", "Interoperability (HL7 FHIR)",
     "Yes — every exam is encoded as a real FHIR R4 Bundle (Patient, "
     "Device, Encounter, Observation, DiagnosticReport, Media), generated "
     "live and fetchable at GET /fhir/examinations/{exam_id} (see "
     "Transmission)."),
    ("check_circle", "#2E7D32", "Preventive medicine",
     "Yes — cervical cancer screening is secondary prevention by "
     "definition: catching precancerous or early lesions before they "
     "progress, exactly what VIA plus AI-assisted triage does here."),
    ("cancel", "#757575", "Personalized medicine",
     "No, and worth arguing precisely rather than conceding the label: "
     "NIH's Precision Medicine Initiative [6] and the National Academies "
     "[7] define personalized/precision medicine as tailoring care to an "
     "individual's genomic, molecular or biomarker variability. WHO's own "
     "screen-and-treat guideline [8][5] is the opposite kind of "
     "intervention on purpose: a population-based, single-visit, "
     "protocol-driven algorithm designed so management does NOT depend on "
     "individualized workup — that is exactly how it cuts "
     "loss-to-follow-up in low-resource settings. A different next step "
     "per test result is ordinary diagnostic decision-making, not "
     "personalization [9]. The accurate label for what the AI confidence "
     "threshold does here is risk stratification, not personalized "
     "medicine."),
    ("info", "#EF6C00", "mHealth",
     "Adjacent, not literal: the dashboard itself is a desktop app "
     "(NiceGUI), not a phone app. But the acquisition device it models — a "
     "smartphone-attached colposcopy adapter feeding a digital pipeline — "
     "is exactly the mHealth-equivalent device cited for low-resource "
     "settings; the simulator stands in for that device."),
]


_COURSE_REQUIREMENTS: list[tuple[str, str, str, str]] = [
    ("check_circle", "#2E7D32", "AI / data-science component",
     "Yes — an EfficientNet classification model, transfer-learned on the "
     "IARC VIA cervical image bank with patient-level stratified splits, "
     "run live behind app/inference/service.py: binary classification "
     "(negative_or_low_grade vs. high_grade_or_cancer), a re-tuned decision "
     "threshold (see ai/evaluation/*/threshold_retuning.md), and Grad-CAM++ "
     "explainability on every prediction — not a stub, the same checkpoint "
     "every screen in this app calls."),
    ("check_circle", "#2E7D32", "IoHT / wearable component",
     "Yes — the brief's own allowance (\"a documented simulator is "
     "acceptable if hardware is unavailable\") is exactly what "
     "device_simulator/simulator.py is: a separate process that produces "
     "timestamped, device-attributed capture events and POSTs them to the "
     "API over HTTP, structurally identical to a wearable's sensor -> "
     "transport -> ingestion role. See Capture & Assess and the Digital "
     "health context row below for the real-hardware equivalent."),
]


def _course_requirements() -> None:
    with ui.card().classes("cva-card w-full p-4"):
        ui.label("Course mandatory components").classes("font-semibold mb-1")
        ui.label(
            "The brief's own two hard requirements for this seminar — "
            "checked against what this codebase actually runs, not what "
            "it claims to."
        ).classes("text-xs text-grey-6 mb-2")
        with ui.column().classes("gap-3"):
            for icon, color, topic, verdict in _COURSE_REQUIREMENTS:
                with ui.row().classes("items-start gap-3 no-wrap"):
                    ui.icon(icon, size="22px").style(f"color:{color}").classes("mt-1 shrink-0")
                    with ui.column().classes("gap-0"):
                        ui.label(topic).classes("font-semibold text-sm")
                        ui.label(verdict).classes("text-sm text-grey-6")


_STANDARDS_COMPLIANCE: list[tuple[str, str, str, str]] = [
    ("check_circle", "#2E7D32", "HL7 FHIR",
     "Yes, and an academically sound fit — every exam is a real FHIR R4 "
     "Bundle (Patient/Device/Encounter/Observation/DiagnosticReport/Media), "
     "the current HL7 interoperability standard [1], chosen precisely for "
     "its lightweight, REST/API-oriented exchange model [2] — and the "
     "standard WHO's own SMART Guidelines initiative recommends for "
     "digital-health tooling in low-resource settings [3], the exact "
     "context this project targets."),
    ("cancel", "#757575", "openEHR",
     "Not used, and deliberately so — not a gap. openEHR's dual-model "
     "architecture (reference model + archetypes) [4] targets long-term, "
     "vendor-neutral EHR persistence across an entire health system; this "
     "project exchanges one exam's data, once, over REST, to one "
     "downstream reviewer — FHIR's simpler resource-and-API shape [2] "
     "is the better-fitting standard for that scope, not a shortcut "
     "around openEHR's."),
    ("check_circle", "#2E7D32", "DICOM",
     "Yes, correctly scoped — a real, standards-correct DICOM Secondary "
     "Capture object [5] is generated on demand by the API "
     "(app/dicom_convert.py) and attached to every exam's FHIR Bundle as a "
     "second Media resource (see Transmission), not only reachable from a "
     "standalone conversion page. The pipeline's acquisition format stays "
     "JPEG, correctly labeled as such — Secondary Capture is the DICOM IOD "
     "the standard itself defines for a derived/converted image, not a "
     "native modality acquisition [5], so this is DICOM applied where it "
     "fits, not claimed where it doesn't."),
    ("check_circle", "#2E7D32", "LGPD",
     "Yes, and the jurisdictionally correct framework — this is a "
     "Brazilian academic project, and cervical screening images/findings "
     "are \"dado pessoal sensível\" under LGPD Art. 5, XIII [6]. Addressed "
     "throughout: docs/privacy.md plus a privacy note on every page "
     "handling patient data (Capture & Assess, Data Acquisition, DICOM "
     "Conversion, Transmission, Specialist Evaluation, Results, Image "
     "Detail, Examination History)."),
    ("check_circle", "#2E7D32", "HIPAA",
     "Yes, referenced comparatively and correctly scoped — this system is "
     "not deployed under US jurisdiction, so HIPAA [7] is not the binding "
     "law here; citing it alongside LGPD is standard practice in digital-"
     "health work to show the privacy reasoning generalizes across major "
     "regulatory frameworks, not a claim of US regulatory compliance."),
]


def _standards_compliance() -> None:
    with ui.card().classes("cva-card w-full p-4"):
        ui.label("Interoperability & privacy standards (course brief)").classes(
            "font-semibold mb-1"
        )
        ui.label(
            "The brief's own encouraged-standards line, checked one by one "
            "— including why a standard was deliberately not used."
        ).classes("text-xs text-grey-6 mb-2")
        with ui.column().classes("gap-3"):
            for icon, color, topic, verdict in _STANDARDS_COMPLIANCE:
                with ui.row().classes("items-start gap-3 no-wrap"):
                    ui.icon(icon, size="22px").style(f"color:{color}").classes("mt-1 shrink-0")
                    with ui.column().classes("gap-0"):
                        ui.label(topic).classes("font-semibold text-sm")
                        ui.label(verdict).classes("text-sm text-grey-6")
        footnote_refs([
            "HL7 International (2019). FHIR Release 4 (R4). "
            "http://hl7.org/fhir/R4/.",
            "Bender, D., Sartipi, K. (2013). HL7 FHIR: An Agile and "
            "RESTful approach to healthcare information exchange. "
            "Proceedings of the 26th IEEE International Symposium on "
            "Computer-Based Medical Systems (CBMS), 326–331.",
            "World Health Organization (2022). SMART Guidelines: "
            "accelerating access to digital health interventions.",
            "Kalra, D., Beale, T., Heard, S. (2005). The openEHR "
            "Foundation. Studies in Health Technology and Informatics, "
            "115, 153–173.",
            "NEMA PS3.3-2023. Digital Imaging and Communications in "
            "Medicine (DICOM), Part 3: Information Object Definitions — "
            "Secondary Capture Image IOD.",
            "Brasil. Lei nº 13.709, de 14 de agosto de 2018 (Lei Geral de "
            "Proteção de Dados Pessoais — LGPD). Diário Oficial da União.",
            "U.S. Department of Health and Human Services (1996). Health "
            "Insurance Portability and Accountability Act (HIPAA), "
            "Privacy Rule, 45 C.F.R. Parts 160 and 164.",
        ])


def _digital_health_context() -> None:
    with ui.card().classes("cva-card w-full p-4"):
        ui.label("Digital health context").classes("font-semibold mb-1")
        ui.label(
            "This checklist situates Cervix-VIA AI within the digital-health "
            "taxonomy established in the literature — remote patient "
            "monitoring and mHealth as distinct telehealth modalities [1], "
            "clinical decision support, and personalized/precision medicine "
            "as tailoring care to individual genomic, molecular or "
            "biomarker variability rather than to a screening result [6][7] "
            "— rather than by informal usage of those terms. Each verdict "
            "below is checked against that category's own definition."
        ).classes("text-xs text-grey-6 mb-2")
        with ui.column().classes("gap-3"):
            for icon, color, topic, verdict in _DIGITAL_HEALTH:
                with ui.row().classes("items-start gap-3 no-wrap"):
                    ui.icon(icon, size="22px").style(f"color:{color}").classes("mt-1 shrink-0")
                    with ui.column().classes("gap-0"):
                        ui.label(topic).classes("font-semibold text-sm")
                        ui.label(verdict).classes("text-sm text-grey-6")
        # Same reference set as docs/architecture.md's own "Digital-health
        # taxonomy" section, same numbering — see footnote_refs's own
        # docstring for why that's the rule, not a coincidence.
        footnote_refs([
            "World Health Organization (2011). mHealth: New horizons for "
            "health through mobile technologies. Global Observatory for "
            "eHealth, Vol. 3.",
            "Malasinghe, L.P., Ramzan, N., Dahal, K. (2019). Remote "
            "patient monitoring: a comprehensive study. Journal of "
            "Ambient Intelligence and Humanized Computing, 10, 57–76.",
            "Vegesna, A., Tran, M., Angelaccio, M., Arcona, S. (2017). "
            "Remote Patient Monitoring via Non-Invasive Digital "
            "Technologies: A Systematic Review. Telemedicine and "
            "e-Health, 23(1), 3–17.",
            "World Health Organization (2020). Global strategy to "
            "accelerate the elimination of cervical cancer as a public "
            "health problem.",
            "World Health Organization (2021). WHO guideline for "
            "screening and treatment of cervical pre-cancer lesions for "
            "cervical cancer prevention, 2nd ed.",
            "Collins, F.S., Varmus, H. (2015). A New Initiative on "
            "Precision Medicine. New England Journal of Medicine, "
            "372(9), 793–795.",
            "National Research Council (US) (2011). Toward Precision "
            "Medicine: Building a Knowledge Network for Biomedical "
            "Research and a New Taxonomy of Disease. National Academies "
            "Press.",
            "World Health Organization (2014). WHO guidelines for "
            "screening and treatment of precancerous lesions for "
            "cervical cancer prevention.",
            "Jameson, J.L., Longo, D.L. (2015). Precision Medicine — "
            "Personalized, Problematic, and Promising. New England "
            "Journal of Medicine, 372(23), 2229–2234.",
        ])


def _step(icon: str, title: str, description: str) -> None:
    with ui.row().classes("items-start gap-3 no-wrap"):
        ui.icon(icon, size="26px").classes("text-[var(--cor-accent)] mt-1 shrink-0")
        with ui.column().classes("gap-0"):
            ui.label(title).classes("font-semibold")
            ui.label(description).classes("text-sm text-grey-6")


@ui.page("/overview")
def page() -> None:
    with montar_layout("/overview", show_pipeline_strip=False):
        ui.label("Project Overview").classes("text-2xl font-bold")
        pipeline_tag("Cross-cutting — the map of all 6 steps")
        ui.label(
            "Cervix-VIA AI is an AI-assisted decision-support prototype for "
            "Visual Inspection with Acetic Acid (VIA) cervical cancer "
            "screening. Its goal is to connect every step from image "
            "capture at the point of care to a specialist's final clinical "
            "decision, over standard REST/HL7 FHIR interoperability — the "
            "AI classifies and explains, but a gynecologist/pathologist "
            "always makes the call. Every result is decision support, "
            "never a diagnosis."
        ).classes("text-sm text-grey-6 w-full")

        try:
            health = api_client.health()
            # One row per image, its newest exam — see
            # api_client.latest_per_image's own docstring.
            exams = api_client.latest_per_image(api_client.list_examinations(limit=1000))
            api_ok = True
        except Exception:  # noqa: BLE001
            health, exams, api_ok = {}, [], False

        if not api_ok:
            with ui.card().classes("cva-card w-full p-4 items-center"):
                ui.icon("cloud_off", size="40px").classes("text-grey-6")
                ui.label("API not reachable. Start it with: python -m app.run_api").classes(
                    "text-base"
                )
        else:
            total = len(exams)
            high_risk = sum(1 for e in exams if e["prediction_label"] == "high_grade_or_cancer")
            pending = sum(1 for e in exams if e["review_status"] == "pending")
            reviewed = total - pending

            with kpi_grid():
                kpi("Examinations on file", "folder_shared", str(total))
                kpi("High-risk flagged (AI)", "warning", str(high_risk))
                kpi("Pending specialist review", "pending_actions", str(pending))
                kpi("Reviewed / results ready", "task_alt", str(reviewed))

            ui.label("Clinical pathway").classes("text-lg font-semibold mt-2")
            try:
                image_count = len(api_client.demo_images())
            except Exception:  # noqa: BLE001
                image_count = 0
            # Counts both device ids: "cervicam-sim-dashboard" (current) and
            # the retired "cervicam-sim-telemedicine" (from before that page
            # merged into this one) — old captures still count, real history.
            capture_devices = {"cervicam-sim-dashboard", "cervicam-sim-telemedicine"}
            captures = sum(1 for e in exams if e["device_id"] in capture_devices)
            transmitted_this_session = len(transmission_page._LOG)

            with kpi_grid():
                kpi_nav("Capture & Assess — captures", "camera_alt",
                        str(captures), "/capture")
                kpi_nav("Data Acquisition — EMR archive", "perm_media",
                        str(image_count), "/data-acquisition")
                kpi_nav("DICOM Conversion — converted", "burst_mode",
                        str(len(dicom_page._CONVERTED)), "/dicom")
                kpi_nav("Transmission — sent this session", "cloud_sync",
                        str(transmitted_this_session), "/transmission")
                kpi_nav("Specialist Evaluation — pending", "fact_check",
                        str(pending), "/evaluation")
                kpi_nav("Results — reports ready", "assignment_turned_in",
                        str(reviewed), "/results")

            with ui.row().classes("w-full gap-3 flex-wrap"):
                with ui.card().classes("cva-card flex-1 min-w-[320px] p-4"):
                    ui.label("Model in production").classes("font-semibold")
                    for k, v in [
                        ("Architecture", health.get("architecture")),
                        ("Checkpoint", health.get("model_version")),
                        ("Input image size", f'{health.get("image_size")} px'),
                        ("Decision threshold", health.get("classification_threshold")),
                        ("Inference device", health.get("device")),
                    ]:
                        with ui.row().classes("justify-between w-full"):
                            ui.label(k).classes("text-grey-6 text-sm")
                            ui.label(str(v)).classes("text-sm font-medium")
                    ui.label(
                        "Threshold re-tuned for sensitivity on a held-out "
                        "validation split — see "
                        "ai/evaluation/*/threshold_retuning.md."
                    ).classes("text-xs text-grey-6 mt-2")

                with ui.card().classes("cva-card flex-1 min-w-[280px] p-4"):
                    ui.label("AI classification split").classes("font-semibold")
                    _donut(exams)

        with ui.card().classes("cva-card w-full p-4"):
            ui.label("How it works").classes("font-semibold mb-1")
            with ui.column().classes("gap-3"):
                for icon, title, description in _STEPS:
                    _step(icon, title, description)

        _course_requirements()
        _standards_compliance()
        _digital_health_context()


def _donut(exams: list[dict]) -> None:
    counts = collections.Counter(e["prediction_label"] for e in exams)
    labels = ["negative_or_low_grade", "high_grade_or_cancer"]
    display = ["No high-risk pattern", "High-risk pattern"]
    colors = ["#2E7D32", "#C62828"]
    values = [counts.get(k, 0) for k in labels]
    if sum(values) == 0:
        ui.label("No examinations yet.").classes("text-sm text-grey-6")
        return
    fig = {
        "data": [{"type": "pie", "hole": 0.55, "labels": display, "values": values,
                  "marker": {"colors": colors}}],
        "layout": {"height": 220, "margin": {"l": 10, "r": 10, "t": 10, "b": 10},
                   "paper_bgcolor": "rgba(0,0,0,0)"},
    }
    ui.plotly(fig).classes("w-full")
