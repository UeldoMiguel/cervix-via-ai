"""Transmission — exam data + images, encoded as a JSON HL7 FHIR Bundle,
made available over REST to the gynecologist/pathologist's EHR (pull model:
the receiver retrieves the Bundle with GET; nothing is pushed to another
server).

Builds a FHIR Bundle, transmits it and logs it, with a real network call:
"Transmit" below performs a real HTTP GET against this deployment's own
running API
(GET /fhir/examinations/{exam_id}), and the log table is built from what
that call actually returned, not a fabricated ack.

Imaging-format honesty note (see app/fhir/builders.py's own docstring):
the image travels as two FHIR `Media` resources — `image/jpeg` (the
acquisition format) and `application/dicom` (a DICOM Secondary Capture
converted on demand, see app/dicom_convert.py), both URLs the receiving
system fetches — not a DICOM `ImagingStudy`. Building a real DICOM series
was out of scope for the MVP (project plan §9).
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone

import requests
from nicegui import ui

from .. import api_client, pipeline_state
from ..config import api_base_url
from ..layout import montar_layout
from ..widgets import footnote_refs, kpi, kpi_grid, local_time, pipeline_strip, pipeline_tag, privacy_note

_LOG: list[dict] = []  # in-memory, this process only — no transmission-log table in the MVP

#: The last transmitted Bundle's own JSON — kept separately from `_LOG`
#: (which only stores its resource count, not the full payload) so the
#: "Bundle preview" panel can restore its last content too. Module-level
#: for the same reason `_LOG` is: NiceGUI reruns `page()` from scratch on
#: every visit, so a plain local forgets it the moment you navigate away.
_LAST_BUNDLE: dict | None = None


def clear_log() -> None:
    """Settings' own "Reset" button calls this alongside
    api_client.reset_examinations() and pipeline_state.reset(), so this
    session's transmission log doesn't keep listing exams whose underlying
    records were just deleted."""
    global _LAST_BUNDLE
    _LOG.clear()
    _LAST_BUNDLE = None


@ui.page("/transmission")
def page() -> None:
    with montar_layout("/transmission", show_pipeline_strip=False):
        @ui.refreshable
        def pipeline_flow() -> None:
            pipeline_strip()

        with ui.element("div").classes("cva-pipeline-sticky w-full"):
            pipeline_flow()

        ui.label("Transmission — REST / HL7 FHIR").classes("text-2xl font-bold")
        pipeline_tag("Step 4 of 6 — Send to specialist")
        ui.label(
            f"Endpoint: {api_base_url()}/fhir/examinations/{{exam_id}} — a real "
            "HTTP GET against this deployment's own API. Exchange model: "
            "pull — the specialist's EHR retrieves the Bundle over REST; this "
            "page performs that same GET as the receiver would, and nothing "
            "is pushed to another FHIR server (a real receiver, e.g. a HAPI "
            "FHIR server, is future work). Payload: a FHIR R4 `collection` "
            "Bundle, JSON-encoded, containing Patient / Device / Encounter / "
            "Observation / DiagnosticReport and two Media resources (the "
            "original JPEG and its DICOM Secondary Capture) for one exam; the "
            "DiagnosticReport links both images — this project's "
            "interoperability layer."
        ).classes("text-sm text-grey-6")

        # One row per image, kept only if that image's own newest exam is
        # still pending — an exam already reviewed has left the queue this
        # screen exists to move forward, so it has no reason to keep
        # offering it for transmission. See
        # api_client.latest_exam_per_image's own docstring for why
        # filtering by status first (before dedup) can wrongly resurface
        # an already-reviewed image via an older, still-pending duplicate.
        exams = api_client.latest_exam_per_image(status="pending")

        with kpi_grid():
            kpi("Exams available to transmit", "dataset", str(len(exams)))
            c_sent = kpi("Transmitted this session", "cloud_done", str(len(_LOG)))
            c_last = kpi("Last transmission", "schedule",
                         local_time(_LOG[-1]["when"]) if _LOG else "—")

        with ui.card().classes("cva-card w-full p-4 gap-2"):
            ui.label("Transmit one examination").classes("font-semibold")
            options = {
                e["exam_id"]: f'{e["image_id"]} · {e["patient_id"]} · {e["prediction_label"]}'
                for e in exams
            }
            with ui.row().classes("items-end gap-3 flex-wrap"):
                selected = ui.select(options, label="Examination").classes("w-96")
                send_btn = ui.button("Transmit FHIR Bundle (REST)", icon="send").props(
                    "color=primary"
                )
            # Restores the last transmission's own status text on a
            # revisit — see _LOG and _LAST_BUNDLE's own module docstrings
            # for why this can't just be a plain local starting at "".
            out = ui.label(
                f'Retrieved by receiver · HTTP {_LOG[-1]["http_status"]} · '
                f'{_LOG[-1]["resource_count"]} FHIR resource(s)'
                if _LOG else ""
            ).classes("text-sm")

        with ui.card().classes("cva-card w-full p-4 gap-2"):
            ui.label("Transmit all examinations").classes("font-semibold")
            ui.label(
                f"Runs the same real GET /fhir/examinations/{{exam_id}} request "
                "for every exam in the list above — the most recent exam of "
                "each image that is still pending specialist review (exams "
                "already reviewed, and older captures of the same image, are "
                "not included) — one at a time, not a single batch call, "
                "since the API has no bulk endpoint."
            ).classes("text-xs text-grey-6")
            with ui.row().classes("items-center gap-3 flex-wrap"):
                send_all_btn = ui.button(
                    "Transmit examination(s)", icon="send_and_archive"
                ).props("color=primary")
                all_progress = ui.label("").classes("text-sm text-grey-6")

        ui.label("Bundle preview").classes("text-lg font-semibold mt-2")
        preview = ui.code(
            json.dumps(_LAST_BUNDLE, indent=2) if _LAST_BUNDLE else "",
            language="json",
        ).classes("w-full").style("max-height:40vh;overflow:auto")

        ui.label("Transmission log — Bundles retrieved by the receiver (this session)").classes("text-lg font-semibold mt-2")
        table = ui.table(
            columns=[
                {"name": "when", "label": "When (local time)", "field": "when_local", "align": "left"},
                {"name": "exam_id", "label": "Exam id", "field": "exam_id", "align": "left"},
                {"name": "patient_id", "label": "Patient", "field": "patient_id", "align": "left"},
                {"name": "resource_count", "label": "Resources", "field": "resource_count"},
                {"name": "http_status", "label": "HTTP", "field": "http_status"},
            ],
            rows=list(reversed(_LOG)), row_key="exam_id",
            pagination={"rowsPerPage": 10},
        ).classes("w-full").props("flat bordered dense")

        def _transmit_one(exam_id: str) -> dict:
            """Real GET /fhir/examinations/{exam_id}; raises on failure.
            Shared by the single-exam button and "Transmit all" below, so
            both paths log and render identically."""
            global _LAST_BUNDLE
            url = f"{api_base_url()}/fhir/examinations/{exam_id}"
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            bundle = response.json()
            _LAST_BUNDLE = bundle
            entry = {
                "when": (now_utc := datetime.now(timezone.utc).isoformat()),
                "when_local": local_time(now_utc, seconds=True),
                "exam_id": exam_id,
                "patient_id": next((e["patient_id"] for e in exams if e["exam_id"] == exam_id), "?"),
                "resource_count": len(bundle.get("entry", [])),
                "http_status": response.status_code,
            }
            _LOG.append(entry)
            table.rows = list(reversed(_LOG))
            table.update()
            c_sent.set_text(str(len(_LOG)))
            c_last.set_text(local_time(entry["when"]))
            # Was truncated to 6000 chars — cut the DICOM Media entry and
            # DiagnosticReport off screen once the Bundle grew a second
            # Media resource (build_dicom_media). Bundles here top out
            # around 8-10KB, trivial for ui.code, so show the whole thing.
            preview.set_content(json.dumps(bundle, indent=2))
            return entry

        async def _flash_transmission_stage() -> None:
            # Reset first so transmitting again — even though this stage is
            # already green from an earlier transmission — visibly reloads
            # that header box (unstarted -> spinner -> green) rather than
            # it just staying green the whole time.
            pipeline_state.unmark_green(pipeline_state.TRANSMISSION_STAGE)
            pipeline_state.set_stage_spinning(
                pipeline_state.TRANSMISSION_STAGE, spinning=True
            )
            pipeline_flow.refresh()
            await asyncio.sleep(0.6)
            pipeline_state.set_stage_spinning(
                pipeline_state.TRANSMISSION_STAGE, spinning=False
            )
            pipeline_state.mark_green(pipeline_state.TRANSMISSION_STAGE)
            pipeline_flow.refresh()

        async def transmit() -> None:
            exam_id = selected.value
            if not exam_id:
                ui.notify("Select an examination first.", type="warning")
                return
            send_btn.props("loading")
            try:
                entry = _transmit_one(exam_id)
                await _flash_transmission_stage()
                out.set_text(
                    f'Retrieved by receiver · HTTP {entry["http_status"]} · '
                    f'{entry["resource_count"]} FHIR resource(s)'
                )
                ui.notify("Bundle retrieved via REST (GET).", type="positive")
            except Exception as exc:  # noqa: BLE001
                out.set_text(f"Transmission failed: {exc}")
                ui.notify(f"Transmission failed: {exc}", type="negative")
            finally:
                send_btn.props(remove="loading")

        send_btn.on_click(transmit)

        async def transmit_all() -> None:
            if not exams:
                ui.notify("No examinations to transmit.", type="warning")
                return
            send_all_btn.props("loading")
            ok = 0
            failed: list[str] = []
            try:
                for i, e in enumerate(exams, start=1):
                    all_progress.set_text(f"Transmitting {i}/{len(exams)} — {e['exam_id'][:8]}…")
                    try:
                        _transmit_one(e["exam_id"])
                        ok += 1
                    except Exception as exc:  # noqa: BLE001
                        failed.append(f"{e['exam_id'][:8]}… ({exc})")
                    await asyncio.sleep(0)  # yield so the UI updates between requests
                if ok:
                    await _flash_transmission_stage()
                if failed:
                    all_progress.set_text(f"Done: {ok} sent, {len(failed)} failed.")
                    ui.notify(
                        f"{ok} transmitted, {len(failed)} failed: {'; '.join(failed[:3])}",
                        type="warning",
                    )
                else:
                    all_progress.set_text(f"Done: all {ok} examination(s) transmitted.")
                    ui.notify(f"All {ok} examination(s) transmitted.", type="positive")
            finally:
                send_all_btn.props(remove="loading")

        send_all_btn.on_click(transmit_all)
        with ui.row().classes("cva-banner w-full items-center gap-2 px-3 py-2"):
            ui.icon("info", size="20px").classes("text-[var(--cor-accent)]")
            ui.label(
                "Imaging format note: the acquired image is referenced by "
                "its own Media resource as image/jpeg (a URL the receiving "
                "system fetches) — that acquisition format hasn't changed. "
                "What has: a second Media resource now references the same "
                "image as a real DICOM Secondary Capture, converted on "
                "demand (see DICOM Conversion). Still no DICOM "
                "ImagingStudy — there's no DICOM series, only one converted "
                "image — see app/fhir/builders.py. Limitation: the DICOM link "
                "is per image, not per exam — it always serves the DICOM of "
                "that image's most recent capture, so for an older exam of the "
                "same image it points to the newer capture's DICOM."
            ).classes("text-sm")
        with ui.column().classes("cva-banner w-full gap-1 px-3 py-2"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("verified", size="20px").classes("text-[var(--cor-accent)]")
                ui.label(
                    "Standards note: HL7 FHIR R4 [1] was chosen over "
                    "openEHR for this project's own shape — exchanging one "
                    "exam's data, once, over REST, to a single downstream "
                    "reviewer favors FHIR's lightweight resource/API model "
                    "[2], the same standard WHO's SMART Guidelines "
                    "initiative recommends for digital-health tooling in "
                    "low-resource settings [3]. openEHR's dual-model "
                    "architecture [4] targets long-term, vendor-neutral EHR "
                    "persistence across a whole health system — a real, "
                    "different problem this project doesn't have."
                ).classes("text-sm")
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
            ])
        with ui.column().classes("cva-banner w-full gap-1 px-3 py-2"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("schema", size="20px").classes("text-[var(--cor-accent)]")
                ui.label(
                    "Telemedicine classification: what this is — store-and-"
                    "forward telemedicine and, via Examination History, a "
                    "call-and-recall screening registry [3][4]. What this "
                    "is not, by definition — remote patient monitoring "
                    "(RPM). RPM means serial/continuous collection of a "
                    "changing physiological parameter over time to detect "
                    "trends [1][2]; here, one image is captured and "
                    "transmitted once per visit. \"Remote\" in RPM names "
                    "the monitoring modality, not the patient's geography "
                    "— a capture sent from a remote region is still "
                    "store-and-forward, not RPM, however far it travels."
                ).classes("text-sm")
            footnote_refs([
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
                "cervical cancer prevention, 2nd ed. — see also docs/"
                "architecture.md, 'Digital-health taxonomy'.",
            ])
        privacy_note(
            "Privacy (LGPD/HIPAA): this Bundle includes a Patient resource "
            "for a real patient from the public IARC dataset — transmitting "
            "it in production would require Transport Layer Security (TLS) and authenticated endpoints "
            "(LGPD Art. 46 [1]; HIPAA Security Rule [2]). This MVP's API has "
            "neither (see docs/privacy.md, 'Access control'). No directly "
            "identifying information (name, birth date, contact) is transmitted — "
            "only IARC's own pseudonymous case id."
        )
        footnote_refs([
            "Brasil. Lei nº 13.709, de 14 de agosto de 2018 (Lei Geral de "
            "Proteção de Dados Pessoais — LGPD), Art. 46. Diário Oficial da "
            "União.",
            "U.S. Department of Health and Human Services (2003). Security "
            "Standards for the Protection of Electronic Protected Health "
            "Information (HIPAA Security Rule), 45 C.F.R. Part 164, "
            "Subpart C.",
        ])
