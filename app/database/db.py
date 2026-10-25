"""SQLite connection + schema for the MVP persistence layer.

Plain stdlib `sqlite3`, not SQLAlchemy — one table, no migrations framework
needed for a course prototype, and it keeps the code walkthrough (a graded
deliverable, per the course brief) to something a reader can take in at a
glance. See project plan §12 for why SQLite over PostgreSQL for the MVP.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Iterator

from ..paths import DATABASE_PATH

_SCHEMA = """
CREATE TABLE IF NOT EXISTS examinations (
    exam_id              TEXT PRIMARY KEY,
    patient_id           TEXT NOT NULL,  -- pseudonymous (e.g. "iarc_case_162") — never a real identifier, see §17
    device_id            TEXT NOT NULL,
    image_id             TEXT NOT NULL,
    image_path           TEXT NOT NULL,
    created_at           TEXT NOT NULL,  -- ISO 8601 UTC
    model_version        TEXT NOT NULL,
    prediction_label     TEXT NOT NULL,  -- negative_or_low_grade | high_grade_or_cancer
    confidence           REAL NOT NULL,
    threshold            REAL NOT NULL,
    bounding_box         TEXT,           -- JSON-encoded [x0,y0,x1,y1], NULL if none
    gradcam_path         TEXT NOT NULL,
    roi_cropped          INTEGER NOT NULL,  -- 0/1
    recommendation       TEXT NOT NULL,
    fhir_observation_id       TEXT,      -- set once §23 item 5 (FHIR builders) exists
    fhir_diagnosticreport_id  TEXT,
    review_status             TEXT NOT NULL DEFAULT 'pending',  -- pending | reviewed
    specialist_id             TEXT,      -- who reviewed it (free text — no real staff registry in the MVP)
    specialist_decision       TEXT,      -- e.g. "Confirmed AI finding", "Overridden — negative"
    specialist_note           TEXT,
    reviewed_at               TEXT       -- ISO 8601 UTC, set by set_review()
);
"""

#: Columns added after the table's original release. ALTER TABLE ADD COLUMN
#: has no "IF NOT EXISTS" in SQLite, so an existing app.db (from before the
#: Specialist Evaluation / Results screens existed) needs these added by
#: hand — CREATE TABLE IF NOT EXISTS alone would silently skip them.
_MIGRATIONS = [
    "ALTER TABLE examinations ADD COLUMN review_status TEXT NOT NULL DEFAULT 'pending'",
    "ALTER TABLE examinations ADD COLUMN specialist_id TEXT",
    "ALTER TABLE examinations ADD COLUMN specialist_decision TEXT",
    "ALTER TABLE examinations ADD COLUMN specialist_note TEXT",
    "ALTER TABLE examinations ADD COLUMN reviewed_at TEXT",
]


def init_db() -> None:
    """Creates the schema if it doesn't exist yet, then applies any pending
    column migrations. Safe to call on every process startup — both
    CREATE TABLE IF NOT EXISTS and the duplicate-column guard below are
    idempotent."""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with get_connection() as conn:
        conn.executescript(_SCHEMA)
        for statement in _MIGRATIONS:
            try:
                conn.execute(statement)
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc):
                    raise


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()
