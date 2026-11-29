"""Overview — one real KPI per page, live from the API, plus shortcuts into
the rest of the app (the Home launcher cards carry no numbers, so the KPI
summary lives here). It summarizes the real, measured facts about the
frozen model and the exams actually run in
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
     "immediately classified by the Deep Learning model and explained by "
     "four XAI methods: Grad-CAM++, Grad-CAM, HiResCAM and Eigen-CAM "
     "(class-agnostic control), with their consensus region and MERGE."),
    ("perm_media", "2. Data Acquisition",
     "The captured image and its exam metadata are stored in the health "
     "unit's own EMR archive, alongside every other image already on file."),
    ("burst_mode", "3. DICOM Conversion",
     "The archive image is converted, on demand, into a real "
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
     "IoHT component, external to the AI service: a fixed device identity "
     "(cervicam-sim-01, model, manufacturer, firmware), a new capture id "
     "and UTC timestamp per capture, and two transports — a reference to "
     "the archived image (POST /predict) or the JPEG bytes themselves, "
     "base64-encoded with their SHA-256, which the server re-hashes and "
     "rejects on any mismatch (POST /devices/captures). A streaming mode "
     "captures at a fixed interval and reports latency. Same sensor -> "
     "transport -> ingestion -> processing shape as a wearable, carrying "
     "an image instead of a vitals stream; the device never runs the "
     "model. Real-world equivalent: a cervicography camera or "
     "smartphone-attached colposcopy adapter."),
    ("check_circle", "#2E7D32", "Real digital-health problem (low-resource regions, e.g. remote areas of the Brazilian countryside)",
     "Yes — Visual Inspection with Acetic Acid (VIA) is the WHO-recommended "
     "screening option where cytology/HPV testing is not available [4][5], "
     "because it needs no lab infrastructure. In Brazil the SUS screens "
     "with the Pap smear, with HPV-DNA testing being introduced [11]; VIA "
     "fits as an alternative in remote areas of the countryside where "
     "those tests and colposcopy are hard to reach. Caveat: the model was "
     "trained on the IARC image bank, not on a Brazilian population, so "
     "its performance there is unvalidated (see the final report's "
     "limitations)."),
    ("check_circle", "#2E7D32", "Telehealth (store-and-forward)",
     "Yes — the modality this system actually implements [1]: the image is "
     "captured at the health unit, stored, and reviewed asynchronously by a "
     "specialist at a distance (Specialist Evaluation), with the result "
     "returned to the unit (Results). This is the same model as Brazil's "
     "Telessaúde Brasil Redes program for primary care [10]."),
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
     "explains (Grad-CAM++, Grad-CAM, HiResCAM, Eigen-CAM); a "
     "gynecologist/pathologist always makes the actual call (Specialist "
     "Evaluation), as CFM Resolution 2.454/2026 requires: the physician "
     "stays responsible and AI output is advice [9]. The main human-factors "
     "risk is automation bias — a non-specialist trusting the "
     "classification or the heatmap more than the image — countered by a "
     "mandatory disclaimer banner (\"AI-assisted assessment — not a "
     "diagnosis\") on every page that shows a classification, explanations "
     "framed as interpretation aids, and the mandatory review step."),
    ("check_circle", "#2E7D32", "Interoperability (HL7 FHIR + DICOM)",
     "Yes — every exam is a live FHIR R4 Bundle at GET "
     "/fhir/examinations/{exam_id}, with the image attached both as JPEG "
     "and as a DICOM Secondary Capture (see Transmission and the "
     "Interoperability & privacy standards card above)."),
    ("check_circle", "#2E7D32", "Preventive medicine",
     "Yes — cervical cancer screening is secondary prevention by "
     "definition: catching precancerous or early lesions before they "
     "progress, the screening pillar of WHO's elimination strategy [4] and "
     "exactly what VIA plus AI-assisted triage does here."),
    ("cancel", "#757575", "Personalized medicine",
     "No, and worth arguing precisely rather than conceding the label: "
     "NIH's Precision Medicine Initiative [6] and the National Academies "
     "[7] define personalized/precision medicine as tailoring care to an "
     "individual's genomic, molecular or biomarker variability. WHO's own "
     "screen-and-treat guideline [5] is the opposite kind of "
     "intervention on purpose: a population-based, single-visit, "
     "protocol-driven algorithm designed so management does NOT depend on "
     "individualized workup — that is exactly how it cuts "
     "loss-to-follow-up in low-resource settings. A different next step "
     "per test result is ordinary diagnostic decision-making, not "
     "personalization [8]. The accurate label for what the AI confidence "
     "threshold does here is risk stratification, not personalized "
     "medicine."),
    ("info", "#EF6C00", "mHealth",
     "Adjacent, not literal: the dashboard itself is a desktop app "
     "(NiceGUI), not a phone app. But the acquisition device it models — a "
     "smartphone-attached colposcopy adapter feeding a digital pipeline — "
     "is the kind of mobile point-of-care device WHO's mHealth survey "
     "describes for low-resource settings [1]; the simulator stands in "
     "for that device."),
]


_COURSE_REQUIREMENTS: list[tuple[str, str, str, str]] = [
    ("check_circle", "#2E7D32", "AI / data-science component",
     "Yes — an EfficientNet-B4 classification model (384 px, full frame, "
     "no ROI crop), transfer-learned on the IARC VIA cervical image bank "
     "with patient-level stratified splits and run live behind "
     "app/inference/service.py: binary classification "
     "(negative_or_low_grade vs. high_grade_or_cancer) at an operating "
     "threshold of 0.40 (test AUC 0.914; switchable to the 2026-09-07 "
     "baseline via CERVIX_MODEL). Every prediction is explained by four "
     "XAI methods — Grad-CAM++, Grad-CAM, HiResCAM and Eigen-CAM "
     "(class-agnostic control) — with their consensus region, MERGE, "
     "cross-method Dice and attention outside hand-drawn cervix ROI masks "
     "(app/xai_panel.py). Not a stub: the same checkpoint every screen in "
     "this app calls."),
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
    ("check_circle", "#2E7D32", "Interoperability levels",
     "Addressed at three levels. Syntactic: the exam is exchanged as HL7 "
     "FHIR R4 JSON over REST [1] and the image as a DICOM Part 10 file "
     "(Explicit VR Little Endian), all in UTF-8. Semantic: the image uses "
     "the DICOM class for a converted photograph and the findings are "
     "coded with LOINC and SNOMED CT. Organizational: the prototype is "
     "explicit about what it does not have — no data-sharing agreement, "
     "no authentication and no ethics approval for production use."),
    ("check_circle", "#2E7D32", "HL7 FHIR",
     "Yes, and an academically sound fit — every exam is a real FHIR R4 "
     "Bundle of type collection with six resource types (Patient, Device, "
     "Encounter, Observation, DiagnosticReport, Media), the current HL7 "
     "interoperability standard [1], chosen for its lightweight, "
     "REST/API-oriented exchange model [2] and the standard WHO's SMART "
     "Guidelines initiative recommends for digital-health tooling in "
     "low-resource settings [3]. A patient query returns a searchset with "
     "every exam of one pseudonymous patient, sharing one Device resource; "
     "each Observation records the model version. Not yet run through the "
     "official HL7 validator or a terminology server."),
    ("check_circle", "#2E7D32", "LOINC, SNOMED CT, UCUM",
     "Yes — Observation and DiagnosticReport use LOINC 29757-2 "
     "(Colposcopy study) [8]; the finding is SNOMED CT 22725004 (HSIL) or "
     "260385009 (Negative) [9]; the probability and threshold use UCUM; "
     "the Encounter is v3 ActCode AMB (ambulatory). Each code was "
     "cross-checked against at least two public sources."),
    ("cancel", "#757575", "openEHR",
     "Not used, and deliberately so — not a gap. openEHR's dual-model "
     "architecture (reference model + archetypes) [4] targets long-term, "
     "vendor-neutral EHR persistence across an entire health system; this "
     "project exchanges one exam's data, once, over REST, to one "
     "downstream reviewer — FHIR's simpler resource-and-API shape [2] "
     "is the better-fitting standard for that scope, not a shortcut "
     "around openEHR's."),
    ("check_circle", "#2E7D32", "DICOM",
     "Yes, correctly scoped — a standards-correct DICOM Secondary Capture "
     "object (Service-Object Pair (SOP) Class 1.2.840.10008.5.1.4.1.1.7, modality SC, PS3.10, "
     "Explicit VR Little Endian) [5] is generated on demand by the API "
     "(app/dicom_convert.py) and attached to every exam's FHIR Bundle as a "
     "second Media resource next to the original JPEG, so a receiving "
     "system can choose the format it understands. Secondary Capture is "
     "the Information Object Definition (IOD) the standard defines for a converted image, not a native "
     "modality acquisition [5] — DICOM applied where it fits, not claimed "
     "where it doesn't."),
    ("check_circle", "#2E7D32", "LGPD (Lei 13.709/2018)",
     "Yes, the jurisdictionally correct framework — cervical images and "
     "any findings derived from them are \"dado pessoal sensível\" under "
     "LGPD Art. 5, II, and Art. 11 [6]. The project images no new patient: "
     "it reuses a de-identified public research collection, in line with "
     "the use it was published for, and stores only the dataset's "
     "pseudonymous case id (no name, birth date, document or contact). "
     "Because a pseudonymous id can still be linked back, it is treated "
     "as personal data, not anonymous data. Minimization: the exam table "
     "keeps only what the result and the FHIR export need, and inputs are "
     "limited to a fixed registry. Any real deployment would also need a "
     "legal basis under Art. 11, an impact assessment and a named "
     "controller. See docs/privacy.md and the privacy note on every page "
     "handling patient data."),
    ("check_circle", "#2E7D32", "HIPAA",
     "Referenced comparatively and correctly scoped — cervical images are "
     "protected health information when linked to an individual under the "
     "HIPAA Privacy Rule [7], but this system is not deployed under US "
     "jurisdiction, so HIPAA is not the binding law here; it is cited "
     "alongside LGPD to show the privacy reasoning generalizes, not as a "
     "claim of US compliance."),
    ("info", "#EF6C00", "ANVISA RDC 657/2022 (software as a medical device)",
     "Applies, not yet met. With the intended use of supporting a "
     "screening decision, this is software as a medical device under RDC "
     "657/2022 [10], whose registration requires training data, "
     "performance and change management to be described — the model "
     "card is meant to be the core of that technical file. Today the "
     "system is an academic prototype, not a registered device."),
    ("info", "#EF6C00", "PL 2338/2023 and EU AI Act (2024/1689)",
     "AI-specific layer. Brazil's AI bill PL 2338/2023 [11], still "
     "pending, would probably class this system as high risk, as the EU "
     "AI Act does [12] (cited comparatively)."),
    ("check_circle", "#2E7D32", "CFM Resolution 2.454/2026",
     "Professional layer: the physician stays responsible and AI output "
     "is advice only [13] — which the mandatory Specialist Evaluation "
     "step follows. Every result is labelled \"AI-assisted assessment — "
     "not a diagnosis\", the AI's output is never edited, and only the "
     "specialist's decision is clinically binding."),
    ("check_circle", "#2E7D32", "TRIPOD+AI (transparency)",
     "The model card follows TRIPOD+AI [14], lists subgroup and external "
     "validation as open items, and defines a pilot monitoring plan: a "
     "named clinical and technical owner, drift alerts per device, a "
     "monthly review of overrides and of AI-negative / biopsy-positive "
     "cases, and re-validation whenever the model, threshold or camera "
     "changes."),
    ("info", "#EF6C00", "Case analysis and current gaps",
     "A municipality having primary-care nurses use this system to refer "
     "women for colposcopy would act unlawfully today, because the device "
     "is unregistered; an ethics-approved pilot with consent, VIA as the "
     "standard of care and biopsy as reference is acceptable — "
     "non-maleficence (a tool never validated on this population) weighs "
     "against beneficence (wider expert-level triage). No authentication, "
     "audit log or encryption at rest: acceptable for a local academic "
     "demo, blocking for any use with real patients."),
]


def _standards_compliance() -> None:
    with ui.card().classes("cva-card w-full p-4"):
        ui.label("Interoperability & privacy standards (course brief)").classes(
            "font-semibold mb-1"
        )
        ui.label(
            "The brief's own encouraged-standards line plus the legal "
            "framework from the final report (sections 5 and 6), checked "
            "one by one — including why a standard was deliberately not "
            "used and what is still open."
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
            "Secondary Capture Image Information Object Definition (IOD).",
            "Brasil. Lei nº 13.709, de 14 de agosto de 2018 (Lei Geral de "
            "Proteção de Dados Pessoais — LGPD). Diário Oficial da União.",
            "U.S. Department of Health and Human Services (2002). "
            "Standards for Privacy of Individually Identifiable Health "
            "Information (HIPAA Privacy Rule), 45 C.F.R. Parts 160 and 164.",
            "Regenstrief Institute. LOINC: Logical Observation "
            "Identifiers Names and Codes. Indianapolis.",
            "SNOMED International. SNOMED CT. London.",
            "Agência Nacional de Vigilância Sanitária (2022). Resolução "
            "RDC nº 657, de 24 de março de 2022 — regularização de "
            "software como dispositivo médico. Brasília: Anvisa.",
            "Brasil. Senado Federal. Projeto de Lei nº 2.338, de 2023 — "
            "uso da inteligência artificial (em tramitação).",
            "European Union (2024). Regulation (EU) 2024/1689 "
            "(Artificial Intelligence Act). Official Journal of the "
            "European Union.",
            "Conselho Federal de Medicina (2026). Resolução CFM nº "
            "2.454/2026. Brasília: CFM.",
            "Collins, G. S. et al. (2024). TRIPOD+AI statement. BMJ, 385, "
            "e078378.",
        ])


def _digital_health_context() -> None:
    with ui.card().classes("cva-card w-full p-4"):
        ui.label("Digital health context").classes("font-semibold mb-1")
        ui.label(
            "This checklist situates Cervix-VIA AI within the digital-health "
            "taxonomy established in the literature — remote patient "
            "monitoring, store-and-forward and mHealth as distinct "
            "telehealth modalities [1], "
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
            "Jameson, J.L., Longo, D.L. (2015). Precision Medicine — "
            "Personalized, Problematic, and Promising. New England "
            "Journal of Medicine, 372(23), 2229–2234.",
            "Conselho Federal de Medicina (2026). Resolução CFM nº "
            "2.454/2026. Brasília: CFM.",
            "Brasil. Ministério da Saúde (2011). Portaria nº 2.546, de 27 "
            "de outubro de 2011 — redefine e amplia o Programa Telessaúde "
            "Brasil, que passa a ser denominado Programa Nacional "
            "Telessaúde Brasil Redes.",
            "Instituto Nacional de Câncer (INCA) (2016). Diretrizes "
            "brasileiras para o rastreamento do câncer do colo do útero, "
            "2ª ed. Rio de Janeiro: INCA.",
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
                    if health.get("active_model") == "baseline":
                        ui.label(
                            "Threshold 0.38 re-tuned for sensitivity on the "
                            "validation split only, then applied unchanged to "
                            "test — see ai/evaluation/baseline_2026-09-07_1939/"
                            "threshold_retuning.md."
                        ).classes("text-xs text-grey-6 mt-2")
                    else:
                        ui.label(
                            "Threshold 0.40 was set on the TEST split to reach "
                            "11/11 sensitivity, so this model's test "
                            "sensitivity and specificity are optimistic, not a "
                            "leakage-free estimate; the validation-only "
                            "threshold was 0.47 (see app/paths.py and the "
                            "Evidence card below)."
                        ).classes("text-xs text-amber-600 mt-2")

                with ui.card().classes("cva-card flex-1 min-w-[280px] p-4"):
                    ui.label("AI classification split").classes("font-semibold")
                    _donut(exams)

        with ui.card().classes("cva-card w-full p-4"):
            ui.label("How it works").classes("font-semibold mb-1")
            with ui.column().classes("gap-3"):
                for icon, title, description in _STEPS:
                    _step(icon, title, description)

        _evidence()
        _course_requirements()
        _standards_compliance()
        _digital_health_context()


#: Evidence for the `best` model (best_model_2026-09-27_2242, EfficientNet-B4,
#: full frame, threshold 0.40), case level (one row per patient, image
#: probabilities averaged), four-view flip TTA — produced by
#: scripts/evaluate_all_images.py on the full IARC VIA manifest (293 images,
#: 196 patients), saved to outputs/evidence_all_images.json. The test row
#: reproduces the original evaluation exactly (AUC 0.914, 11/11, 12/19).
#: Kept as constants (not read from disk) because the dashboard never reads
#: files the API owns — re-run the script and update these after retraining.
#: (split, patients, AUC, sensitivity, specificity, 95% CI text or "")
_EVIDENCE_ROWS: list[tuple[str, str, str, str, str]] = [
    ("All images (train + val + test)", "196 (74 positive)",
     "0.893 [0.847–0.935]", "73/74 = 0.986 [0.953–1.000]", "78/122 = 0.639 [0.551–0.724]"),
    ("Train", "137 (52 positive)", "0.907", "51/52 = 0.981", "58/85 = 0.682"),
    ("Validation (held out)", "29 (11 positive)", "0.843", "11/11 = 1.000", "8/18 = 0.444"),
    ("Test (held out)", "30 (11 positive)", "0.914", "11/11 = 1.000", "12/19 = 0.632"),
    ("Test at the validation-only threshold 0.47", "30 (11 positive)", "0.914",
     "6/11 = 0.545", "17/19 = 0.895"),
]


def _evidence() -> None:
    with ui.card().classes("cva-card w-full p-4"):
        ui.label("Evidence — model performance").classes("font-semibold mb-1")
        ui.label(
            "best model (EfficientNet-B4, full frame, threshold 0.40) on every "
            "image of the IARC VIA image bank used for this project: 293 "
            "images, 196 patients. Case level (one prediction per patient, "
            "image probabilities averaged), four-view flip test-time "
            "augmentation; 95% bootstrap confidence intervals (2,000 "
            "resamples) for the pooled row."
        ).classes("text-xs text-grey-6 mb-2")
        ui.table(
            columns=[
                {"name": "split", "label": "Patients evaluated", "field": "split", "align": "left"},
                {"name": "n", "label": "Patients", "field": "n", "align": "left"},
                {"name": "auc", "label": "ROC-AUC", "field": "auc", "align": "left"},
                {"name": "sens", "label": "Sensitivity", "field": "sens", "align": "left"},
                {"name": "spec", "label": "Specificity", "field": "spec", "align": "left"},
            ],
            rows=[{"split": s, "n": n, "auc": a, "sens": se, "spec": sp}
                  for s, n, a, se, sp in _EVIDENCE_ROWS],
            row_key="split",
        ).props("flat bordered dense wrap-cells").classes("w-full")
        ui.label(
            "How to read it: the pooled \"all images\" row includes the "
            "model's own training patients (137 of 196), so it is optimistic "
            "— it shows how the model behaves on this whole collection, not "
            "how it would generalize. Only the validation and test rows are "
            "held out, and they are small (11 positive patients each), hence "
            "wide uncertainty. The operating threshold 0.40 was itself chosen "
            "on the test split to reach 11/11 sensitivity; with the "
            "threshold chosen on validation only (0.47), test sensitivity "
            "drops to 6/11 — the leakage-free figure. No external, "
            "prospective or subgroup validation exists yet (no age, HPV, HIV "
            "or site fields in the collection)."
        ).classes("text-xs text-amber-600 mt-2")
        ui.label(
            "Source: scripts/evaluate_all_images.py → "
            "outputs/evidence_all_images.json; the held-out rows match the "
            "training run's own evaluation."
        ).classes("text-xs text-grey-6")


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
