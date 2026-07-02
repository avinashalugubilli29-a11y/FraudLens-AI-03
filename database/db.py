"""
database/db.py

SQLite-backed audit database for FraudLens AI.

Replaces the fragile data/history.json approach with a proper relational
database that supports:
  - Full analysis records with all module scores
  - Bank officer decisions (Approve / Escalate / Reject) with timestamps
  - Per-document rule violation storage
  - Concurrent access safety (WAL mode)
  - Forward-compatible schema migrations

The database stays backward-compatible: history.json is still written
alongside the DB so the Analytics / History pages continue to work
unchanged during the transition period.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

logger = logging.getLogger(__name__)

DB_PATH = Path("database/fraudlens.db")
HISTORY_JSON = Path("data/history.json")

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS analyses (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    sha256               TEXT    NOT NULL,
    original_filename    TEXT    NOT NULL,
    saved_filename       TEXT    NOT NULL,
    file_extension       TEXT    NOT NULL,
    file_size_bytes      INTEGER NOT NULL,
    document_type        TEXT    NOT NULL DEFAULT 'UNKNOWN',
    fraud_score          REAL    NOT NULL DEFAULT 0.0,
    risk_level           TEXT    NOT NULL DEFAULT 'UNKNOWN',

    -- OCR
    ocr_success          INTEGER NOT NULL DEFAULT 0,
    ocr_confidence       REAL    NOT NULL DEFAULT 0.0,
    ocr_word_count       INTEGER NOT NULL DEFAULT 0,

    -- Image forensics (NULL for PDFs — use pdf_* columns instead)
    ela_score            REAL,
    font_suspicious      INTEGER,
    copy_move_detected   INTEGER,
    copy_move_regions    INTEGER,
    noise_score          REAL,
    compression_score    REAL,

    -- PDF aggregate scores
    pdf_avg_ela          REAL,
    pdf_worst_ela        REAL,
    pdf_total_pages      INTEGER,

    -- Validation
    validation_score     REAL    NOT NULL DEFAULT 1.0,
    file_valid           INTEGER NOT NULL DEFAULT 1,

    -- Rule engine
    rule_violations      INTEGER NOT NULL DEFAULT 0,
    rule_high_severity   INTEGER NOT NULL DEFAULT 0,
    rule_score           REAL    NOT NULL DEFAULT 0.0,

    -- AI prediction
    ai_prediction        TEXT,
    ai_confidence        REAL,
    ai_fraud_probability REAL,

    -- Metadata
    pdf_creator          TEXT,
    pdf_producer         TEXT,
    pdf_creation_date    TEXT,

    -- Component scores JSON
    component_scores     TEXT,   -- JSON dict
    fraud_reasons        TEXT,   -- JSON list

    -- Bank officer decision
    officer_decision     TEXT,   -- APPROVE / ESCALATE / REJECT / NULL
    officer_notes        TEXT,
    officer_id           TEXT,
    decision_timestamp   TEXT,

    -- Timestamps
    upload_timestamp     TEXT    NOT NULL,
    analysis_timestamp   TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_analyses_sha256    ON analyses(sha256);
CREATE INDEX IF NOT EXISTS idx_analyses_risk      ON analyses(risk_level);
CREATE INDEX IF NOT EXISTS idx_analyses_doctype   ON analyses(document_type);
CREATE INDEX IF NOT EXISTS idx_analyses_timestamp ON analyses(analysis_timestamp);

CREATE TABLE IF NOT EXISTS rule_violations (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id  INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    rule         TEXT    NOT NULL,
    severity     TEXT    NOT NULL,
    description  TEXT    NOT NULL,
    score        REAL    NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL DEFAULT (datetime('now'))
);

INSERT OR IGNORE INTO schema_version(version) VALUES (1);
"""


@contextmanager
def _get_conn() -> Generator[sqlite3.Connection, None, None]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialise_db() -> None:
    """Create tables if they don't exist. Safe to call on every startup."""
    with _get_conn() as conn:
        conn.executescript(_SCHEMA)
    logger.info("Database initialised at %s", DB_PATH)


def save_analysis(
    upload_result,
    fraud_result,
    classifier_result=None,
    ocr_result=None,
    validation_result=None,
    metadata_result=None,
    ela_result=None,
    font_result=None,
    copy_move_result=None,
    noise_result=None,
    compression_result=None,
    pdf_result=None,
    prediction_result=None,
    rules_result=None,
) -> int:
    """
    Persist a complete analysis record to the database.
    Returns the new row ID.
    Also updates history.json for backward compatibility.
    """
    now = datetime.now(timezone.utc).isoformat()
    doc_type = (
        classifier_result.document_type
        if classifier_result and classifier_result.success
        else "UNKNOWN"
    )

    row: Dict[str, Any] = {
        "sha256":            upload_result.sha256_hash,
        "original_filename": upload_result.original_filename,
        "saved_filename":    upload_result.saved_filename,
        "file_extension":    upload_result.file_extension,
        "file_size_bytes":   upload_result.file_size_bytes,
        "document_type":     doc_type,
        "fraud_score":       fraud_result.fraud_score,
        "risk_level":        fraud_result.risk_level,
        "upload_timestamp":  upload_result.upload_timestamp,
        "analysis_timestamp": now,
        "component_scores":  json.dumps(getattr(fraud_result, "component_scores", {})),
        "fraud_reasons":     json.dumps(getattr(fraud_result, "reasons", [])),
    }

    if ocr_result:
        row["ocr_success"]    = int(ocr_result.success)
        row["ocr_confidence"] = ocr_result.confidence_score
        row["ocr_word_count"] = getattr(ocr_result, "word_count", 0)

    if validation_result:
        row["validation_score"] = validation_result.validation_score
        row["file_valid"]       = int(validation_result.is_valid)

    if metadata_result and metadata_result.success:
        row["pdf_creator"]       = metadata_result.creator
        row["pdf_producer"]      = metadata_result.producer
        row["pdf_creation_date"] = metadata_result.creation_date

    if ela_result and ela_result.success:
        row["ela_score"] = ela_result.ela_score

    if font_result and font_result.success:
        row["font_suspicious"] = font_result.suspicious_count

    if copy_move_result and copy_move_result.success:
        row["copy_move_detected"] = int(copy_move_result.copy_move_detected)
        row["copy_move_regions"]  = copy_move_result.suspicious_regions

    if noise_result and noise_result.success:
        row["noise_score"] = noise_result.noise_score

    if compression_result and compression_result.success:
        row["compression_score"] = compression_result.compression_score

    if pdf_result and pdf_result.success:
        row["pdf_avg_ela"]    = pdf_result.average_ela_score
        row["pdf_worst_ela"]  = pdf_result.worst_ela_score
        row["pdf_total_pages"] = pdf_result.total_pages

    if prediction_result and prediction_result.success:
        row["ai_prediction"]        = prediction_result.prediction
        row["ai_confidence"]        = prediction_result.confidence
        row["ai_fraud_probability"] = prediction_result.fraud_probability

    if rules_result and rules_result.success:
        row["rule_violations"]   = rules_result.violation_count
        row["rule_high_severity"] = rules_result.high_severity_count
        row["rule_score"]        = rules_result.total_rule_score

    cols   = ", ".join(row.keys())
    places = ", ".join(["?"] * len(row))

    with _get_conn() as conn:
        cur = conn.execute(
            f"INSERT INTO analyses ({cols}) VALUES ({places})",
            list(row.values()),
        )
        analysis_id = cur.lastrowid

        # Store individual rule violations
        if rules_result and rules_result.success and rules_result.violations:
            conn.executemany(
                "INSERT INTO rule_violations (analysis_id, rule, severity, description, score) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (analysis_id, v.rule, v.severity, v.description, v.score_contribution)
                    for v in rules_result.violations
                ],
            )

    logger.info(
        "Saved analysis id=%d sha256=%s… score=%.1f risk=%s",
        analysis_id, upload_result.sha256_hash[:8],
        fraud_result.fraud_score, fraud_result.risk_level,
    )

    # Backward-compat: keep history.json in sync
    _sync_history_json(upload_result, fraud_result, doc_type, now)

    return analysis_id


def save_officer_decision(
    sha256: str,
    decision: str,
    notes: str = "",
    officer_id: str = "",
) -> bool:
    """Record bank officer decision for the most recent analysis of a document."""
    ts = datetime.now(timezone.utc).isoformat()
    with _get_conn() as conn:
        cur = conn.execute(
            """UPDATE analyses
               SET officer_decision=?, officer_notes=?, officer_id=?, decision_timestamp=?
               WHERE sha256=?
               ORDER BY id DESC LIMIT 1""",
            (decision, notes, officer_id, ts, sha256),
        )
        return cur.rowcount > 0


def get_history(
    limit: int = 500,
    risk_filter: Optional[str] = None,
    doc_type_filter: Optional[str] = None,
    search: Optional[str] = None,
) -> List[Dict]:
    """Fetch analysis history records for the History / Analytics pages."""
    conditions = []
    params: List[Any] = []

    if risk_filter and risk_filter != "ALL":
        conditions.append("risk_level = ?")
        params.append(risk_filter)

    if doc_type_filter and doc_type_filter != "ALL":
        conditions.append("document_type = ?")
        params.append(doc_type_filter)

    if search:
        conditions.append("(original_filename LIKE ? OR document_type LIKE ?)")
        params += [f"%{search}%", f"%{search}%"]

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    params.append(limit)

    with _get_conn() as conn:
        rows = conn.execute(
            f"SELECT * FROM analyses {where} ORDER BY id DESC LIMIT ?",
            params,
        ).fetchall()

    return [dict(r) for r in rows]


def get_stats() -> Dict[str, Any]:
    """Return aggregate statistics for the home dashboard."""
    with _get_conn() as conn:
        row = conn.execute("""
            SELECT
                COUNT(*)                                  AS total,
                ROUND(AVG(fraud_score), 1)                AS avg_score,
                MAX(fraud_score)                          AS max_score,
                SUM(CASE WHEN risk_level='LOW'      THEN 1 ELSE 0 END) AS low,
                SUM(CASE WHEN risk_level='MEDIUM'   THEN 1 ELSE 0 END) AS medium,
                SUM(CASE WHEN risk_level='HIGH'     THEN 1 ELSE 0 END) AS high,
                SUM(CASE WHEN risk_level='CRITICAL' THEN 1 ELSE 0 END) AS critical
            FROM analyses
        """).fetchone()
    return dict(row) if row else {}


def clear_all_history() -> None:
    """Delete all analysis records and rule violations. Irreversible."""
    with _get_conn() as conn:
        conn.execute("DELETE FROM rule_violations")
        conn.execute("DELETE FROM analyses")
    logger.warning("All analysis history cleared from database.")


def document_already_analysed(sha256: str) -> Optional[Dict]:
    """Return the most recent analysis record for a document hash, or None."""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM analyses WHERE sha256=? ORDER BY id DESC LIMIT 1",
            (sha256,),
        ).fetchone()
    return dict(row) if row else None


def _sync_history_json(upload_result, fraud_result, doc_type: str, ts: str) -> None:
    """Keep data/history.json in sync for backward-compatible pages."""
    HISTORY_JSON.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "filename":      upload_result.original_filename,
        "document_type": doc_type,
        "fraud_score":   fraud_result.fraud_score,
        "risk_level":    fraud_result.risk_level,
        "sha256":        upload_result.sha256_hash[:12],
        "timestamp":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        history: list = []
        if HISTORY_JSON.exists():
            with open(HISTORY_JSON) as f:
                data = json.load(f)
            if isinstance(data, list):
                history = data
        existing = {r.get("sha256") for r in history}
        if record["sha256"] not in existing:
            history.append(record)
        with open(HISTORY_JSON, "w") as f:
            json.dump(history, f, indent=2)
    except Exception as exc:
        logger.warning("history.json sync failed: %s", exc)
