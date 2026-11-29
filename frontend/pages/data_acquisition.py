"""Data Acquisition — images already acquired by the health unit's EMR.

A landing zone for external sources feeding the interoperability layer:
this project has one real image
source — the frozen demo library (app/demo_registry.py) standing in for a
health unit's EMR/PACS-style software, which is where a real deployment's
images would already live before ever reaching this system. This screen is
deliberately read-only (no upload control): the API only classifies
images in its fixed registry (app/demo_registry.py) — by id (POST /predict)
or by the SHA-256 of uploaded bytes (POST /devices/captures) — so there is
no path from the API to arbitrary files, and every image has its curated
ROI mask for the XAI panel's out-of-ROI figures. The active `best` model
classifies the full frame (no ROI crop); only the `baseline` model needs
the precomputed ROI mask to classify at all (see ai/vendor/PROVENANCE.md).
"""
from __future__ import annotations

import asyncio

from nicegui import ui

from .. import api_client, pipeline_state
from ..layout import montar_layout
from ..widgets import footnote_refs, kpi, kpi_grid, pipeline_strip, pipeline_tag, privacy_note


@ui.page("/data-acquisition")
def page() -> None:
    with montar_layout("/data-acquisition", show_pipeline_strip=False):
        @ui.refreshable
        def pipeline_flow() -> None:
            pipeline_strip()

        with ui.element("div").classes("cva-pipeline-sticky w-full"):
            pipeline_flow()

        ui.label("Data Acquisition — EMR Image Archive").classes("text-2xl font-bold")
        pipeline_tag("Step 2 of 6 — Archive")
        ui.label(
            "Images already acquired and stored by the health unit's own "
            "software (EMR/PACS). This MVP's stand-in is a frozen demo "
            "library of real clinical images: twelve cases drawn from the "
            "IARC (International Agency for Research on Cancer) Cervical "
            "Cancer Image Bank — the public VIA (\"after acetic acid\") "
            "subset the underlying model was trained and validated on "
            "(293 images, 196 patients; see data/demo/README.md for exactly "
            "which twelve and why). Not an arbitrary-upload path: the API "
            "only accepts images from this fixed registry — by id (POST "
            "/predict) or, when the device uploads the JPEG bytes (POST "
            "/devices/captures), by matching their SHA-256 to a registered "
            "image; anything else is rejected (422) and not stored. Each "
            "registered image also has its curated cervix ROI mask, used by "
            "the XAI panel to measure attention outside the cervix."
        ).classes("text-sm text-grey-6")

        with ui.row().classes("items-center gap-3"):
            acquire_button = ui.button(
                "Acquire", icon="download_done"
            ).props("color=primary")
            # If this stage is already green (pipeline_state persists across
            # navigation — see its own docstring), show the confirmed text
            # right away instead of the generic description, so leaving
            # this page and coming back doesn't look like "Acquire" was
            # never clicked.
            _acquired_already = pipeline_state.DATA_ACQUISITION_STAGE in pipeline_state.state["green"]
            acquire_label = ui.label(
                "Acquired — Data Acquisition stage confirmed."
                if _acquired_already else
                "Marks this archive's Data Acquisition pipeline stage "
                "done — the health unit's EMR/PACS confirming these images "
                "are on hand and ready for the AI pipeline."
            ).classes("text-xs text-grey-6")

        async def _on_acquire() -> None:
            # Reset first so clicking "Acquire" again — even though this
            # stage is already green from an earlier click — visibly
            # reloads that header box (unstarted -> spinner -> green)
            # rather than it just staying green the whole time.
            pipeline_state.unmark_green(pipeline_state.DATA_ACQUISITION_STAGE)
            pipeline_state.set_stage_spinning(
                pipeline_state.DATA_ACQUISITION_STAGE, spinning=True
            )
            pipeline_flow.refresh()
            await asyncio.sleep(0.6)
            pipeline_state.set_stage_spinning(
                pipeline_state.DATA_ACQUISITION_STAGE, spinning=False
            )
            pipeline_state.mark_green(pipeline_state.DATA_ACQUISITION_STAGE)
            pipeline_flow.refresh()
            acquire_label.set_text("Acquired — Data Acquisition stage confirmed.")
            ui.notify("Data Acquisition stage marked done.", type="positive")

        acquire_button.on_click(_on_acquire)
        privacy_note(
            "Privacy (LGPD/HIPAA): this archive holds real, de-identified "
            "patient images from the public IARC dataset — sensitive "
            "personal health data (LGPD Art. 5, II [1]; HIPAA PHI [2]) "
            "and would need access control and audit logging in production "
            "— this MVP has neither (see docs/privacy.md). No directly "
            "identifying information (name, birth date, contact) is stored, only "
            "IARC's own pseudonymous case id."
        )
        footnote_refs([
            "Brasil. Lei nº 13.709, de 14 de agosto de 2018 (Lei Geral de "
            "Proteção de Dados Pessoais — LGPD). Diário Oficial da União.",
            "U.S. Department of Health and Human Services (2002). "
            "Standards for Privacy of Individually Identifiable Health "
            "Information (HIPAA Privacy Rule), 45 C.F.R. Parts 160 and 164.",
        ])

        images = api_client.demo_images()
        exams = api_client.list_examinations(limit=1000)
        # Only images in THIS archive count: Examination History keeps
        # exams of the other model's demo set after a CERVIX_MODEL switch,
        # which must not inflate "processed" or push "awaiting" below zero.
        archive_ids = {img["image_id"] for img in images}
        processed_ids = {e["image_id"] for e in exams} & archive_ids

        with kpi_grid():
            kpi("Images in EMR archive", "perm_media", str(len(images)))
            kpi("Already processed by AI", "check_circle", str(len(processed_ids)))
            kpi("Awaiting acquisition", "hourglass_empty", str(len(images) - len(processed_ids)))

        ui.label("Archive").classes("text-lg font-semibold mt-2")
        with ui.element("div").classes("grid gap-4 w-full").style(
            "grid-template-columns:repeat(auto-fill,minmax(220px,1fr))"
        ):
            for img in images:
                _image_card(img, processed=img["image_id"] in processed_ids)


def _image_card(img: dict, *, processed: bool) -> None:
    image_id = img["image_id"]
    # h-full + mt-auto on the button: every card in a grid row has the same
    # height and the button sits on the same baseline, whatever the length
    # of the role text. aspect-[4/3] + cover: every thumbnail has the same
    # size and fills the card width (the archive images are 800x600).
    with ui.card().classes("cva-card p-3 gap-2 h-full"):
        ui.image(api_client.image_url(image_id)).classes(
            "w-full self-stretch aspect-[4/3] rounded cursor-pointer"
        ).props("fit=cover").on("click", lambda i=image_id: _open_lightbox(i)).tooltip(
            "Click to view enlarged"
        )
        ui.label(image_id).classes("font-semibold")
        ui.label(f'Case: {img["case_id"]}').classes("text-xs text-grey-6")
        ui.label(img["role"]).classes("text-xs text-grey-6 italic")
        with ui.row().classes("items-center gap-1"):
            ui.icon("check_circle" if processed else "schedule",
                     size="16px").classes(
                "text-green-600" if processed else "text-grey-5")
            ui.label("Processed by AI" if processed else "Not yet processed").classes(
                "text-xs")
        ui.button(
            "View full details", icon="info",
            on_click=lambda i=image_id: ui.navigate.to(f"/data-acquisition/{i}"),
        ).props("flat dense color=primary").classes("mt-auto self-start")


def _open_lightbox(image_id: str) -> None:
    # Shown at the archive images' own native resolution (800x600 — see
    # data/demo/README.md), not scaled to fit the viewport, so "enlarged"
    # means the real pixels, not a stretched approximation of them.
    with ui.dialog() as dialog, ui.card().classes("p-2").style("max-width:95vw"):
        ui.image(api_client.image_url(image_id)).style(
            "width:800px;height:600px;max-width:100%"
        )
        ui.button("Close", on_click=dialog.close).props("flat")
    dialog.open()
