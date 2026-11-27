"""Offline tests for DOCX edit-time/revision forensics, photo EXIF, 3-tier authenticity, and Micro-Viva."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from docx import Document as DocxDocument
from PIL import Image

from app.deterministic import (
    analyze_deterministic,
    compute_authenticity_verdict,
    generate_fallback_viva_questions,
)
from app.extractor import _extract_photo_exif, extract_document
from app.llm_router import FreeTierAIRouter
from tests.conftest import make_good_bmed_pdf


def _make_bulk_paste_docx(path: Path) -> Path:
    """Create a 1,600-word DOCX with docProps/app.xml TotalTime=3 min and revision=1."""
    doc = DocxDocument()
    doc.core_properties.revision = 1
    doc.add_paragraph("VACATION TRAINING REPORT AT KORLE BU HOSPITAL")
    doc.add_paragraph("Name: Ama Boateng\nIndex Number: 7289999\nAcademic Year: 2025/2026")
    filler = (
        "In today's rapidly evolving landscape of biomedical engineering, this internship fostered a "
        "deep understanding and served as a testament to seamless integration across clinical workflows. "
    )
    for _ in range(95):
        doc.add_paragraph(filler)
    doc.save(str(path))

    # Inject a realistic docProps/app.xml with TotalTime=3 minutes
    tmp = path.with_suffix(".tmp.docx")
    app_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
        "<Application>Microsoft Office Word</Application>"
        "<TotalTime>3</TotalTime>"
        "</Properties>"
    )
    with zipfile.ZipFile(str(path), "r") as zin, zipfile.ZipFile(str(tmp), "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename != "docProps/app.xml":
                zout.writestr(item, zin.read(item.filename))
        zout.writestr("docProps/app.xml", app_xml.encode("utf-8"))
    tmp.replace(path)
    return path


def test_docx_fast_edit_time_and_single_revision_forensics(isolated_env: Path) -> None:
    docx_path = _make_bulk_paste_docx(isolated_env / "fast_paste.docx")
    doc = extract_document(docx_path, run_ocr=False)
    assert doc.docx_edit_minutes == 3
    assert doc.docx_revision_count == 1

    det = analyze_deterministic(doc)
    assert det.docx_edit_minutes == 3
    assert det.docx_revision_count == 1
    assert any("editing time is only 3 min" in ev.lower() for ev in det.ai_forensic_evidence)
    assert any("only 1 revision" in ev.lower() for ev in det.ai_forensic_evidence)
    assert det.authenticity_verdict == "Suspected AI Fabrication — Needs Viva"


def test_camera_exif_extraction_detects_phone_metadata() -> None:
    im = Image.new("RGB", (320, 240), (120, 140, 160))
    exif = im.getexif()
    exif[271] = "Samsung"
    exif[272] = "Galaxy A54"
    exif[36867] = "2026:09:15 10:22:00"
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)

    tag = _extract_photo_exif(buf.getvalue())
    assert tag is not None
    assert "2026-09-15" in tag
    assert "Samsung" in tag


def test_three_tier_authenticity_verdicts() -> None:
    # Tier 1: Authentic
    v1, _ = compute_authenticity_verdict(
        ai_flagged=False,
        ai_suspicion_level="Low",
        internship_mode="in_person",
        has_login_sheet=True,
        has_appraisal_form=True,
        form_stamp_detected=True,
        form_signature_detected=True,
        has_completion_certificate=False,
        camera_exif_photo_count=2,
        site_specificity_score=7,
    )
    assert v1 == "Authentic"

    # Tier 2: Real Placement + AI-Assisted Draft (AI flagged, but signed/stamped forms confirm real placement)
    v2, r2 = compute_authenticity_verdict(
        ai_flagged=True,
        ai_suspicion_level="High",
        internship_mode="in_person",
        has_login_sheet=True,
        has_appraisal_form=True,
        form_stamp_detected=True,
        form_signature_detected=True,
        has_completion_certificate=False,
        camera_exif_photo_count=0,
        site_specificity_score=5,
    )
    assert v2 == "Real Placement + AI-Assisted Draft"
    assert "corroborated" in r2.lower()

    # Tier 3: Suspected AI Fabrication — Needs Viva (AI flagged + missing/unsigned forms)
    v3, _ = compute_authenticity_verdict(
        ai_flagged=True,
        ai_suspicion_level="High",
        internship_mode="in_person",
        has_login_sheet=False,
        has_appraisal_form=False,
        form_stamp_detected=False,
        form_signature_detected=False,
        has_completion_certificate=False,
        camera_exif_photo_count=0,
        site_specificity_score=1,
    )
    assert v3 == "Suspected AI Fabrication — Needs Viva"

    # Logbook contradiction always escalates to Needs Viva
    v4, _ = compute_authenticity_verdict(
        ai_flagged=False,
        ai_suspicion_level="Low",
        internship_mode="in_person",
        has_login_sheet=True,
        has_appraisal_form=True,
        form_stamp_detected=True,
        form_signature_detected=True,
        has_completion_certificate=False,
        camera_exif_photo_count=1,
        site_specificity_score=6,
        logbook_contradiction=True,
    )
    assert v4 == "Suspected AI Fabrication — Needs Viva"


def test_viva_questions_llm_and_fallback(isolated_env: Path) -> None:
    qs = FreeTierAIRouter._extract_viva_questions(
        {"viva_questions": ["Q1 about Mindray cuff leak?", "Q2 about calibration?", "Q3 about Figure 2?", "Q4 extra"]}
    )
    assert len(qs) == 3
    assert qs[0].startswith("Q1")

    pdf_path = make_good_bmed_pdf(isolated_env / "viva_test.pdf")
    doc = extract_document(pdf_path, run_ocr=False)
    det = analyze_deterministic(doc)
    fb = generate_fallback_viva_questions(doc, det)
    assert len(fb) == 3
    assert any("Figure 1" in q for q in fb)
