"""Local SQLite audit log for offline verification history and compliance exports."""

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

DEFAULT_AUDIT_DB = "audit_logs.db"


def get_audit_db_path(db_path: Optional[str | Path] = None) -> Path:
    """Resolve the SQLite audit log path from argument or DOCGUARD_AUDIT_DB env var."""
    if db_path is not None:
        return Path(db_path)
    return Path(os.environ.get("DOCGUARD_AUDIT_DB", DEFAULT_AUDIT_DB))


def init_audit_db(db_path: Optional[str | Path] = None) -> Path:
    """Create the verification_logs table if it does not already exist."""
    path = get_audit_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS verification_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                document_mode TEXT NOT NULL,
                document_sha256 TEXT NOT NULL,
                overall_status TEXT NOT NULL,
                mrz_format TEXT,
                summary_json TEXT NOT NULL
            )
            """
        )
        conn.commit()
    return path


def record_verification(
    *,
    document_mode: str,
    image_bytes: bytes,
    overall_status: str,
    summary: dict[str, Any],
    mrz_format: Optional[str] = None,
    db_path: Optional[str | Path] = None,
) -> int:
    """Insert a verification record into the local SQLite audit log."""
    path = init_audit_db(db_path)
    doc_hash = hashlib.sha256(image_bytes).hexdigest()
    created_at = datetime.now(timezone.utc).isoformat()
    payload = json.dumps(summary, default=str)

    with sqlite3.connect(path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO verification_logs (
                created_at, document_mode, document_sha256,
                overall_status, mrz_format, summary_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (created_at, document_mode, doc_hash, overall_status, mrz_format, payload),
        )
        conn.commit()
        return int(cursor.lastrowid or 0)


def fetch_verification_history(
    *,
    limit: int = 50,
    db_path: Optional[str | Path] = None,
) -> list[dict[str, Any]]:
    """Return recent verification audit entries ordered newest-first."""
    path = init_audit_db(db_path)
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, created_at, document_mode, document_sha256,
                   overall_status, mrz_format, summary_json
            FROM verification_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        try:
            summary = json.loads(row["summary_json"])
        except json.JSONDecodeError:
            summary = {}
        results.append(
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "document_mode": row["document_mode"],
                "document_sha256": row["document_sha256"],
                "overall_status": row["overall_status"],
                "mrz_format": row["mrz_format"],
                "summary": summary,
            }
        )
    return results
