"""Shared, process-global state for the 10-stage AI pipeline strip
(`widgets.pipeline_strip()`), so progress stays visible across pages (Home
and Overview deliberately don't show it — see their own
`montar_layout(..., show_pipeline_strip=False)` calls).

Five pages actually drive stages forward, each for the stages that are
genuinely theirs, rather than one page owning the whole strip:
- Capture & Assess runs a capture and animates stages 0-5 (Capture ->
  FHIR resource generation) live.
- Data Acquisition marks its own stage green when its "Acquire" button is
  clicked.
- DICOM Conversion marks its own stage green when a "Convert to DICOM" /
  "Convert all" button succeeds.
- Transmission marks its own stage green when "Transmit FHIR Bundle" /
  "Transmit all" succeeds.
- Specialist Evaluation marks its own stage green when "Submit evaluation"
  succeeds.
None of this auto-advances the others: converting to DICOM doesn't imply an
acquisition happened, transmitting doesn't imply either one did, and vice
versa — each stage only turns green from the action it actually represents.

`active_index`/`spinning` track the live in-progress trail Capture & Assess
animates (accent-coloured, one spinner at a time). `green` is the *set* of
stage indices confirmed done (dark green) by an explicit action on that
stage's own page — a set, not a single threshold, since a later stage (say
DICOM Conversion, converted first) can go green independently of an
earlier one (Data Acquisition) that hasn't happened yet.

Nothing here ever resets on navigation — a page revisited after its stage
already went green shows it green again, it doesn't re-grey just because
you came back to look. In-memory only, like `transmission.py`'s `_LOG` —
this process's lifetime, not persisted, not shared across workers (there's
only ever one — see app/run_api.py's docstring for the equivalent choice on
the API side). Each `@ui.page` function reruns fully on navigation
(NiceGUI's model), so this module-level dict — not per-page state — is what
lets a screen that isn't driving a given stage still show its current
status, and what makes an earlier screen's marks survive moving to a later
one.
"""
from __future__ import annotations

#: (material icon, label) for each stage — read by widgets.pipeline_strip().
STAGES: list[tuple[str, str]] = [
    ("sensors", "Capture (device simulator)"),
    ("cloud_upload", "Ingestion (API)"),
    ("tune", "Preprocessing + ROI crop"),
    ("psychology", "Deep Learning classification"),
    ("visibility", "Multi-method XAI (4 CAMs + MERGE)"),
    ("description", "FHIR resource generation"),
    ("perm_media", "Data acquisition (archive)"),
    ("burst_mode", "DICOM conversion (Secondary Capture)"),
    ("cloud_sync", "Transmission (REST/FHIR)"),
    ("fact_check", "Evaluate and transfer"),
]


def _index_of(label: str) -> int:
    return next(i for i, (_icon, l) in enumerate(STAGES) if l == label)


#: Stage indices, looked up by label rather than hardcoded so the pages that
#: drive individual stages (dashboard.py, data_acquisition.py, dicom.py,
#: transmission.py) can't silently point at the wrong one if STAGES is ever
#: reordered.
FHIR_STAGE = _index_of("FHIR resource generation")
DATA_ACQUISITION_STAGE = _index_of("Data acquisition (archive)")
DICOM_STAGE = _index_of("DICOM conversion (Secondary Capture)")
TRANSMISSION_STAGE = _index_of("Transmission (REST/FHIR)")
EVALUATION_STAGE = _index_of("Evaluate and transfer")

state: dict = {
    "active_index": -1,
    "spinning": False,
    "green": set(),
    "spinning_stages": set(),
}


def set_stage(index: int, *, spinning: bool) -> None:
    state["active_index"] = index
    state["spinning"] = spinning


def mark_green(*indices: int) -> None:
    """Confirm each of `indices` done, in dark green — called by the page
    that owns that stage's action. Independent per stage: marking DICOM
    Conversion green doesn't imply Data Acquisition (an earlier stage)
    happened, and vice versa. Never cleared automatically — once green,
    a stage stays green across every later page view."""
    state["green"].update(indices)


def unmark_green(*indices: int) -> None:
    """Undo `mark_green` for each of `indices` — called right before an
    action re-runs, so clicking an already-done stage's own button again
    visibly reloads that box (back to unstarted, then spinner, then green)
    instead of it silently staying green the whole time, indistinguishable
    from not having re-run at all."""
    state["green"].difference_update(indices)


def reset() -> None:
    """Wipes the whole pipeline strip back to its start-of-session state —
    Settings' own "Reset" button, alongside deleting the actual examination
    records (see api_client.reset_examinations) so the two never drift:
    the header strip's stage marks shouldn't say "done" once the records
    behind them are gone."""
    state["active_index"] = -1
    state["spinning"] = False
    state["green"].clear()
    state["spinning_stages"].clear()


def set_stage_spinning(*indices: int, spinning: bool) -> None:
    """Independent per-stage spinner for the four single-action stages
    (Data Acquisition, DICOM Conversion, Transmission, Specialist
    Evaluation) — unlike `set_stage`'s `active_index`/`spinning` (Capture &
    Assess's own sequential 0..FHIR_STAGE trail, where every index up to
    active_index reads as "started"), marking one stage spinning here never
    implies any other stage is in progress."""
    if spinning:
        state["spinning_stages"].update(indices)
    else:
        state["spinning_stages"].difference_update(indices)
