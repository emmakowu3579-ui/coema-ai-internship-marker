"""SQLite persistence layer for COEMA-AI reports, grades, manual overrides, and settings."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from app.config import RUBRIC, settings


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(settings.db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_hash TEXT UNIQUE NOT NULL,
                file_type TEXT NOT NULL,
                page_count INTEGER DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'pending', -- pending, processing, graded, deterministic_only, error
                error_message TEXT DEFAULT '',

                student_name TEXT DEFAULT 'Unknown',
                index_number TEXT DEFAULT 'Unknown',
                reference_number TEXT DEFAULT 'Unknown',
                programme TEXT DEFAULT 'Unknown',
                company_name TEXT DEFAULT 'Unknown',
                academic_year TEXT DEFAULT 'Unknown',
                training_period TEXT DEFAULT 'Unknown',

                raw_tokens_est INTEGER DEFAULT 0,
                compressed_tokens_est INTEGER DEFAULT 0,
                token_savings_pct REAL DEFAULT 0.0,
                llm_prompt_tokens INTEGER DEFAULT 0,
                llm_completion_tokens INTEGER DEFAULT 0,
                llm_total_tokens INTEGER DEFAULT 0,
                provider_used TEXT DEFAULT '',
                model_used TEXT DEFAULT '',

                deterministic_json TEXT DEFAULT '{}',
                plagiarism_json TEXT DEFAULT '{}',
                ai_scores_json TEXT DEFAULT '{}',
                manual_scores_json TEXT DEFAULT '{}',
                justifications_json TEXT DEFAULT '{}',
                safeguard_caps_json TEXT DEFAULT '{}',
                examiner_checklist_json TEXT DEFAULT '{}',
                viva_questions_json TEXT DEFAULT '[]',
                ai_content_assessment TEXT DEFAULT '',
                overall_remarks TEXT DEFAULT '',
                lecturer_notes TEXT DEFAULT '',
                plagiarism_body TEXT DEFAULT '',

                total_score REAL DEFAULT 0.0,
                internship_mode TEXT DEFAULT 'in_person',
                attachment_gate_passed INTEGER DEFAULT 0,
                max_plagiarism_pct REAL DEFAULT 0.0,
                reviewed INTEGER DEFAULT 0,

                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT DEFAULT 'examiner',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )
        # Safe migrations for existing databases
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(reports)").fetchall()}
        if "reference_number" not in cols:
            conn.execute("ALTER TABLE reports ADD COLUMN reference_number TEXT DEFAULT 'Unknown'")
        if "training_period" not in cols:
            conn.execute("ALTER TABLE reports ADD COLUMN training_period TEXT DEFAULT 'Unknown'")
        if "safeguard_caps_json" not in cols:
            conn.execute("ALTER TABLE reports ADD COLUMN safeguard_caps_json TEXT DEFAULT '{}'")
        if "examiner_checklist_json" not in cols:
            conn.execute("ALTER TABLE reports ADD COLUMN examiner_checklist_json TEXT DEFAULT '{}'")
        if "viva_questions_json" not in cols:
            conn.execute("ALTER TABLE reports ADD COLUMN viva_questions_json TEXT DEFAULT '[]'")
        if "internship_mode" not in cols:
            conn.execute("ALTER TABLE reports ADD COLUMN internship_mode TEXT DEFAULT 'in_person'")
        # Auto-migrate deprecated Gemini 2.5 Flash setting to fast Gemini 3.5 Flash-Lite
        conn.execute(
            "UPDATE app_settings SET value = 'gemini-3.5-flash-lite' WHERE key = 'gemini_model' AND value IN ('gemini-2.5-flash', 'gemini-3.8-flash')"
        )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_runtime_settings() -> dict[str, str]:
    with _conn() as conn:
        rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
    return {r["key"]: r["value"] for r in rows}


def save_runtime_settings(data: dict[str, str]) -> None:
    with _conn() as conn:
        for k, v in data.items():
            conn.execute(
                "INSERT INTO app_settings(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (k, v.strip()),
            )


# ==================== USER ACCOUNTS & SESSIONS ====================


def count_users() -> int:
    with _conn() as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
    return int(row["cnt"]) if row else 0


def get_user_by_email(email: str) -> dict[str, Any] | None:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
    return dict(row) if row else None


def create_user(full_name: str, email: str, password_hash: str) -> dict[str, Any]:
    now = _now_iso()
    norm_email = email.strip().lower()
    with _conn() as conn:
        existing_cnt = int(conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()["cnt"])
        role = "admin" if existing_cnt == 0 else "examiner"
        cur = conn.execute(
            "INSERT INTO users (full_name, email, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
            (full_name.strip(), norm_email, password_hash, role, now),
        )
        uid = int(cur.lastrowid)
        row = conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
    return dict(row)


def create_session(user_id: int, token_hash: str, expires_at: str) -> None:
    now = _now_iso()
    with _conn() as conn:
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
            (token_hash, user_id, expires_at, now),
        )


def get_session_user(token_hash: str) -> dict[str, Any] | None:
    with _conn() as conn:
        row = conn.execute(
            """
            SELECT u.id, u.full_name, u.email, u.role, s.expires_at
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
            """,
            (token_hash,),
        ).fetchone()
    return dict(row) if row else None


def delete_session(token_hash: str) -> None:
    with _conn() as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))


def get_report_by_hash(file_hash: str) -> dict[str, Any] | None:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM reports WHERE file_hash = ?", (file_hash,)).fetchone()
    return _deserialize_report(row) if row else None


def get_report_by_id(report_id: int) -> dict[str, Any] | None:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
    return _deserialize_report(row) if row else None


def list_reports() -> list[dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM reports ORDER BY updated_at DESC, id DESC").fetchall()
    return [_deserialize_report(r) for r in rows]


def get_plagiarism_corpus() -> list[tuple[int, str, str]]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT id, filename, plagiarism_body FROM reports WHERE length(plagiarism_body) > 200"
        ).fetchall()
    return [(int(r["id"]), str(r["filename"]), str(r["plagiarism_body"])) for r in rows]


def list_reports_with_bodies() -> list[dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT id, filename, file_path, file_hash, student_name, index_number, plagiarism_body, updated_at FROM reports"
        ).fetchall()
    return [dict(r) for r in rows]


ALLOWED_REPORT_COLUMNS = frozenset(
    {
        "filename",
        "file_path",
        "file_hash",
        "file_type",
        "page_count",
        "status",
        "error_message",
        "student_name",
        "index_number",
        "reference_number",
        "programme",
        "company_name",
        "academic_year",
        "training_period",
        "raw_tokens_est",
        "compressed_tokens_est",
        "token_savings_pct",
        "llm_prompt_tokens",
        "llm_completion_tokens",
        "llm_total_tokens",
        "provider_used",
        "model_used",
        "deterministic_json",
        "plagiarism_json",
        "ai_scores_json",
        "manual_scores_json",
        "justifications_json",
        "safeguard_caps_json",
        "examiner_checklist_json",
        "viva_questions_json",
        "ai_content_assessment",
        "overall_remarks",
        "lecturer_notes",
        "plagiarism_body",
        "total_score",
        "internship_mode",
        "attachment_gate_passed",
        "max_plagiarism_pct",
        "reviewed",
        "created_at",
        "updated_at",
    }
)


def upsert_report_record(payload: dict[str, Any]) -> int:
    invalid_cols = set(payload.keys()) - ALLOWED_REPORT_COLUMNS
    if invalid_cols:
        raise ValueError(f"Disallowed report columns: {sorted(invalid_cols)}")

    now = _now_iso()
    existing = get_report_by_hash(payload["file_hash"])
    if existing:
        rid = existing["id"]
        fields = [k for k in payload.keys() if k != "file_hash"]
        set_clause = ", ".join(f"{f} = ?" for f in fields) + ", updated_at = ?"
        values = [payload[f] for f in fields] + [now, rid]
        with _conn() as conn:
            conn.execute(f"UPDATE reports SET {set_clause} WHERE id = ?", values)  # nosec B608
        return rid

    payload_copy = dict(payload)
    payload_copy["created_at"] = now
    payload_copy["updated_at"] = now
    cols = ", ".join(payload_copy.keys())
    placeholders = ", ".join("?" for _ in payload_copy)
    with _conn() as conn:
        cur = conn.execute(
            f"INSERT INTO reports ({cols}) VALUES ({placeholders})",  # nosec B608
            list(payload_copy.values()),
        )
        return int(cur.lastrowid)


def update_manual_review(
    report_id: int,
    manual_scores: dict[str, float],
    lecturer_notes: str,
    reviewed: bool,
    student_overrides: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    rep = get_report_by_id(report_id)
    if not rep:
        return None

    # Clamp manual scores to rubric maxes
    clamped: dict[str, float] = {}
    for key, meta in RUBRIC.items():
        if key in manual_scores and manual_scores[key] is not None:
            val = max(0.0, min(meta["max_marks"], float(manual_scores[key])))
            clamped[key] = round(val, 2)

    effective = compute_effective_scores(rep["ai_scores"], clamped)
    total = round(sum(effective.values()), 2)

    stu = student_overrides or {}
    student_name = stu.get("student_name", rep["student_name"])
    index_number = stu.get("index_number", rep["index_number"])
    reference_number = stu.get("reference_number", rep.get("reference_number", "Unknown"))
    programme = stu.get("programme", rep["programme"])
    company_name = stu.get("company_name", rep["company_name"])
    training_period = stu.get("training_period", rep.get("training_period", "Unknown"))

    with _conn() as conn:
        conn.execute(
            """
            UPDATE reports
            SET manual_scores_json = ?,
                lecturer_notes = ?,
                reviewed = ?,
                total_score = ?,
                student_name = ?,
                index_number = ?,
                reference_number = ?,
                programme = ?,
                company_name = ?,
                training_period = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                json.dumps(clamped),
                lecturer_notes,
                1 if reviewed else 0,
                total,
                student_name,
                index_number,
                reference_number,
                programme,
                company_name,
                training_period,
                _now_iso(),
                report_id,
            ),
        )
    return get_report_by_id(report_id)


def update_internship_mode(report_id: int, mode: str) -> dict[str, Any] | None:
    """Allow lecturer to manually switch a report between 'in_person', 'hybrid', and 'online_course'."""
    if mode not in ("in_person", "hybrid", "online_course"):
        raise ValueError("Invalid internship_mode")
    rep = get_report_by_id(report_id)
    if not rep:
        return None
    det = dict(rep.get("deterministic") or {})
    det["internship_mode"] = mode
    det["is_online_course"] = mode == "online_course"
    if mode == "online_course":
        gate_passed = True
        # Remove missing log/appraisal flags when lecturer marks as online course
        det["flags"] = [
            f for f in (det.get("flags") or [])
            if "log sheet" not in f.lower() and "log-in sheet" not in f.lower() and "appraisal form" not in f.lower()
        ]
    else:
        gate_passed = bool(det.get("has_login_sheet")) and bool(det.get("has_appraisal_form"))
    det["attachment_gate_passed"] = gate_passed

    with _conn() as conn:
        conn.execute(
            """
            UPDATE reports
            SET internship_mode = ?,
                attachment_gate_passed = ?,
                deterministic_json = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (mode, 1 if gate_passed else 0, json.dumps(det), _now_iso(), report_id),
        )
    return get_report_by_id(report_id)


def delete_report(report_id: int) -> bool:
    with _conn() as conn:
        cur = conn.execute("DELETE FROM reports WHERE id = ?", (report_id,))
    return cur.rowcount > 0


def clear_all_reports() -> int:
    """Clear all graded report records while keeping saved AI API keys intact."""
    with _conn() as conn:
        cur = conn.execute("DELETE FROM reports")
    return cur.rowcount


def compute_effective_scores(ai_scores: dict[str, float], manual_scores: dict[str, float]) -> dict[str, float]:
    effective: dict[str, float] = {}
    for key in RUBRIC.keys():
        if key in manual_scores and manual_scores[key] is not None:
            effective[key] = round(float(manual_scores[key]), 2)
        else:
            effective[key] = round(float(ai_scores.get(key, 0.0)), 2)
    return effective


def get_dashboard_stats() -> dict[str, Any]:
    reports = list_reports()
    total = len(reports)
    graded = sum(1 for r in reports if r["status"] == "graded")
    det_only = sum(1 for r in reports if r["status"] == "deterministic_only")
    reviewed = sum(1 for r in reports if r["reviewed"])
    missing_attachments = sum(1 for r in reports if not r["attachment_gate_passed"])
    plag_alerts = sum(1 for r in reports if r["max_plagiarism_pct"] >= 35.0)

    raw_tok = sum(r["raw_tokens_est"] for r in reports)
    comp_tok = sum(r["compressed_tokens_est"] for r in reports)
    actual_llm_tok = sum(r["llm_total_tokens"] for r in reports)
    avg_savings = round((1.0 - (comp_tok / raw_tok)) * 100.0, 1) if raw_tok > 0 else 0.0
    avg_score = round(sum(r["total_score"] for r in reports) / total, 1) if total > 0 else 0.0

    # Highest & lowest graded reports for calibration/moderation review (blind: Index Number, no student name)
    scored_reports = [
        r for r in reports if r["status"] in ("graded", "deterministic_only") or r["reviewed"] or r["total_score"] > 0
    ]

    def _extreme_summary(rep: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": rep["id"],
            "index_number": rep["index_number"],
            "reference_number": rep["reference_number"],
            "total_score": rep["total_score"],
            "internship_mode": rep["internship_mode"],
            "reviewed": rep["reviewed"],
            "company_name": rep["company_name"],
            "page_count": rep["page_count"],
            "status": rep["status"],
        }

    highest_report = _extreme_summary(max(scored_reports, key=lambda r: (r["total_score"], r["id"]))) if scored_reports else None
    lowest_report = _extreme_summary(min(scored_reports, key=lambda r: (r["total_score"], -r["id"]))) if scored_reports else None

    return {
        "total_reports": total,
        "graded_ai": graded,
        "deterministic_only": det_only,
        "reviewed_count": reviewed,
        "missing_attachments": missing_attachments,
        "plagiarism_alerts": plag_alerts,
        "total_raw_tokens_est": raw_tok,
        "total_compressed_tokens_est": comp_tok,
        "total_llm_tokens_used": actual_llm_tok,
        "avg_token_savings_pct": avg_savings,
        "avg_total_score": avg_score,
        "highest_report": highest_report,
        "lowest_report": lowest_report,
    }


def _deserialize_report(row: sqlite3.Row) -> dict[str, Any]:
    ai_scores = json.loads(row["ai_scores_json"] or "{}")
    manual_scores = json.loads(row["manual_scores_json"] or "{}")
    effective_scores = compute_effective_scores(ai_scores, manual_scores)
    return {
        "id": row["id"],
        "filename": row["filename"],
        "file_path": row["file_path"],
        "file_hash": row["file_hash"],
        "file_type": row["file_type"],
        "page_count": row["page_count"],
        "status": row["status"],
        "error_message": row["error_message"],
        "student_name": row["student_name"],
        "index_number": row["index_number"],
        "reference_number": row["reference_number"] if "reference_number" in row.keys() else "Unknown",
        "programme": row["programme"],
        "company_name": row["company_name"],
        "academic_year": row["academic_year"],
        "training_period": row["training_period"] if "training_period" in row.keys() else "Unknown",
        "raw_tokens_est": row["raw_tokens_est"],
        "compressed_tokens_est": row["compressed_tokens_est"],
        "token_savings_pct": row["token_savings_pct"],
        "llm_prompt_tokens": row["llm_prompt_tokens"],
        "llm_completion_tokens": row["llm_completion_tokens"],
        "llm_total_tokens": row["llm_total_tokens"],
        "provider_used": row["provider_used"],
        "model_used": row["model_used"],
        "deterministic": json.loads(row["deterministic_json"] or "{}"),
        "plagiarism": json.loads(row["plagiarism_json"] or "{}"),
        "ai_scores": ai_scores,
        "manual_scores": manual_scores,
        "effective_scores": effective_scores,
        "justifications": json.loads(row["justifications_json"] or "{}"),
        "safeguard_caps": json.loads(row["safeguard_caps_json"] or "{}") if "safeguard_caps_json" in row.keys() else {},
        "examiner_checklist": json.loads(row["examiner_checklist_json"] or "{}") if "examiner_checklist_json" in row.keys() else {},
        "viva_questions": json.loads(row["viva_questions_json"] or "[]") if "viva_questions_json" in row.keys() else [],
        "ai_content_assessment": row["ai_content_assessment"],
        "overall_remarks": row["overall_remarks"],
        "lecturer_notes": row["lecturer_notes"],
        "total_score": round(row["total_score"], 2),
        "internship_mode": (
            row["internship_mode"]
            if "internship_mode" in row.keys() and row["internship_mode"]
            else ("online_course" if json.loads(row["deterministic_json"] or "{}").get("is_online_course") else "in_person")
        ),
        "attachment_gate_passed": bool(row["attachment_gate_passed"]),
        "max_plagiarism_pct": row["max_plagiarism_pct"],
        "reviewed": bool(row["reviewed"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
