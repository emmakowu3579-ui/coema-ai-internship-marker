"""Excel (.xlsx) and CSV Marksheet Exporter aligned with KNUST C.O.E.MA Rubric.

Produces a clean, print-ready two-tab Excel workbook:
  1. KNUST COEMA Marksheet — extracted student details + all C.O.E.MA scores + Grade + audit flags
  2. Summary & Statistics  — class average, high/low, grade distribution, and attachment alerts
"""

from __future__ import annotations

import csv
import io
from datetime import datetime
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from app.config import settings

HEADERS = [
    "Index Number",
    "Reference Number",
    "Student Name",
    "Programme",
    "Host Facility / Company",
    "Training Period",
    "Academic Year",
    "A. Title & Metadata (5%)",
    "B. Intro & Context (10%)",
    "C. Internship Activities (30%)",
    "D. Results & Observations (20%)",
    "CONTENT SUBTOTAL (65%)",
    "E. Organisation & Visuals (15%)",
    "F. Expression & Integrity (10%)",
    "G. Mechanical Accuracy (5%)",
    "H. Conclusion (3%)",
    "I. References — IEEE (2%)",
    "TOTAL (100%)",
    "Grade",
    "Logbook & Appraisal Gate",
    "Anti-Summary Cap Triggered?",
    "Plagiarism Max %",
    "AI Generation %",
    "Reviewed by Examiner?",
    "Filename",
    "Flags & Safeguards",
    "Examiner Remarks / Brief",
]


def _letter_grade(score: float) -> str:
    if score >= 70.0:
        return "A"
    if score >= 60.0:
        return "B"
    if score >= 50.0:
        return "C"
    if score >= 40.0:
        return "D"
    return "F"


def _row_values(r: dict[str, Any]) -> list[Any]:
    sc = r["effective_scores"]
    det = r.get("deterministic", {})
    content_sub = round(
        sc.get("content_title", 0)
        + sc.get("content_intro", 0)
        + sc.get("content_activities", 0)
        + sc.get("content_results", 0),
        2,
    )
    total = round(float(r.get("total_score", 0.0)), 2)
    mode = r.get("internship_mode") or det.get("internship_mode") or "in_person"
    fv_status = det.get("form_verification_status") or ""
    fv_suffix = ""
    if fv_status == "Verified (Stamped & Signed)":
        fv_suffix = " [Stamped & Signed]"
    elif fv_status.startswith("Stamp Detected") or fv_status.startswith("Signature Detected"):
        fv_suffix = f" [{fv_status}]"
    elif fv_status == "Needs Visual Stamp/Signature Check":
        fv_suffix = " [Verify Stamp/Sign]"

    if mode == "online_course":
        gate = "ONLINE COURSE (CERT ✓)" if det.get("has_completion_certificate") else "ONLINE COURSE (EXEMPT)"
    elif mode == "hybrid":
        gate = (
            f"HYBRID — COMPLETE{fv_suffix}"
            if r.get("attachment_gate_passed")
            else "HYBRID — MISSING FORM"
        )
    else:
        gate = f"YES{fv_suffix}" if r.get("attachment_gate_passed") else "MISSING - CHECK"
    caps = r.get("safeguard_caps") or {}
    cap_labels = []
    auth_verdict = det.get("authenticity_verdict") or ""
    if auth_verdict and auth_verdict != "Authentic":
        cap_labels.append(auth_verdict)
    if caps.get("ai_generated_document") or det.get("ai_generated_flagged"):
        cap_labels.append("AI-Generated (Expr <=4.0)")
    if caps.get("activities_table_summary_cap"):
        cap_labels.append("Activities <=13.5")
    if caps.get("results_rehash_cap"):
        cap_labels.append("Results <=7.5")
    if caps.get("swap_test_ai_padding"):
        cap_labels.append("Swap-Test AI Filler")
    if caps.get("logbook_contradiction_found"):
        cap_labels.append("Logbook Contradiction")
    cap_str = ", ".join(cap_labels) if cap_labels else "None"

    flags = "; ".join(det.get("flags", []))
    notes = r.get("lecturer_notes") or r.get("overall_remarks") or ""

    return [
        r.get("index_number", "Unknown"),
        r.get("reference_number", "Unknown"),
        r.get("student_name", "Unknown"),
        r.get("programme", "Unknown"),
        r.get("company_name", "Unknown"),
        r.get("training_period", "Unknown"),
        r.get("academic_year", "Unknown"),
        sc.get("content_title", 0),
        sc.get("content_intro", 0),
        sc.get("content_activities", 0),
        sc.get("content_results", 0),
        content_sub,
        sc.get("organisation", 0),
        sc.get("expression", 0),
        sc.get("mechanical_accuracy", 0),
        sc.get("conclusion", 0),
        sc.get("reference", 0),
        total,
        _letter_grade(total),
        gate,
        cap_str,
        r.get("max_plagiarism_pct", 0.0),
        det.get("ai_likelihood_pct", 0),
        "Yes" if r.get("reviewed") else "No",
        r.get("filename", ""),
        flags,
        notes,
    ]


def export_excel(reports: list[dict[str, Any]]) -> Path:
    wb = Workbook()
    ws = wb.active
    ws.title = "KNUST COEMA Marksheet"

    header_fill = PatternFill(start_color="0F766E", end_color="0F766E", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    warn_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    ok_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    thin_side = Side(style="thin", color="E2E8F0")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    ws.append(HEADERS)
    for col_idx in range(1, len(HEADERS) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border
    ws.row_dimensions[1].height = 32

    # Sort students cleanly by Index Number then Student Name
    sorted_reports = sorted(
        reports,
        key=lambda x: (str(x.get("index_number", "ZZZ")), str(x.get("student_name", ""))),
    )

    for row_idx, r in enumerate(sorted_reports, start=2):
        vals = _row_values(r)
        ws.append(vals)
        is_zebra = row_idx % 2 == 1
        for col_idx in range(1, len(HEADERS) + 1):
            c = ws.cell(row=row_idx, column=col_idx)
            c.border = border
            if is_zebra:
                c.fill = zebra_fill
            if 8 <= col_idx <= 19:
                c.alignment = Alignment(horizontal="center")

        # Highlight Total, Grade, Attachment Gate, Anti-Summary Cap & Plagiarism
        ws.cell(row=row_idx, column=18).font = Font(bold=True)
        ws.cell(row=row_idx, column=19).font = Font(bold=True)
        gate_cell = ws.cell(row=row_idx, column=20)
        gate_cell.fill = ok_fill if r.get("attachment_gate_passed") else warn_fill
        gate_cell.alignment = Alignment(horizontal="center")
        cap_cell = ws.cell(row=row_idx, column=21)
        if cap_cell.value and cap_cell.value != "None":
            cap_cell.fill = warn_fill
        if r.get("max_plagiarism_pct", 0.0) >= 35.0:
            ws.cell(row=row_idx, column=22).fill = warn_fill

    widths = [
        15, 16, 24, 24, 24, 20, 14,
        13, 13, 15, 14, 15, 14, 13, 14, 12, 13, 13, 9,
        19, 24, 13, 14, 26, 36, 42,
    ]
    for idx, w in enumerate(widths, start=1):
        col_letter = ws.cell(row=1, column=idx).column_letter
        ws.column_dimensions[col_letter].width = w

    ws.freeze_panes = "D2"
    ws.auto_filter.ref = ws.dimensions

    # Second tab: Summary & Grade Distribution
    ws2 = wb.create_sheet(title="Summary & Statistics")
    scores = [float(r.get("total_score", 0.0)) for r in sorted_reports]
    grades = [_letter_grade(s) for s in scores]

    summary_rows = [
        ("KNUST C.O.E.MA Internship Marking Summary", ""),
        ("Generated At", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Total Reports", len(sorted_reports)),
        ("Reviewed / Approved by Lecturer", sum(1 for r in sorted_reports if r.get("reviewed"))),
        ("Average Score (%)", round(sum(scores) / len(scores), 2) if scores else 0.0),
        ("Highest Score (%)", round(max(scores), 2) if scores else 0.0),
        ("Lowest Score (%)", round(min(scores), 2) if scores else 0.0),
        ("Missing Log-in / Appraisal Forms", sum(1 for r in sorted_reports if not r.get("attachment_gate_passed"))),
        ("Plagiarism Alerts (>= 35%)", sum(1 for r in sorted_reports if r.get("max_plagiarism_pct", 0.0) >= 35.0)),
        ("", ""),
        ("Grade Distribution", "Count"),
        ("A (70 - 100%)", grades.count("A")),
        ("B (60 - 69%)", grades.count("B")),
        ("C (50 - 59%)", grades.count("C")),
        ("D (40 - 49%)", grades.count("D")),
        ("F (< 40%)", grades.count("F")),
    ]
    for idx, (label, val) in enumerate(summary_rows, start=1):
        ws2.append([label, val])
        if idx in (1, 11):
            ws2.cell(row=idx, column=1).font = Font(bold=True, size=11, color="FFFFFF")
            ws2.cell(row=idx, column=1).fill = header_fill
            ws2.cell(row=idx, column=2).font = Font(bold=True, size=11, color="FFFFFF")
            ws2.cell(row=idx, column=2).fill = header_fill

    ws2.column_dimensions["A"].width = 38
    ws2.column_dimensions["B"].width = 20

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = settings.exports_path / f"KNUST_Internship_Marks_{ts}.xlsx"
    wb.save(str(out_path))
    return out_path


def export_csv_string(reports: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(HEADERS)
    for r in reports:
        writer.writerow(_row_values(r))
    return buf.getvalue()
