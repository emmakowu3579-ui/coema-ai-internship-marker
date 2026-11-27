"""Unit tests for zero-token deterministic rubric checks, Placement Track classification, and AI forensics."""

from __future__ import annotations

from pathlib import Path

import fitz

from app.deterministic import analyze_deterministic
from app.extractor import extract_document
from tests.conftest import (
    make_ai_generated_pdf,
    make_flawed_docx,
    make_good_bmed_pdf,
    make_online_course_pdf,
)


def test_good_bmed_pdf_metadata_ieee_and_attachments(isolated_env: Path) -> None:
    pdf_path = make_good_bmed_pdf(isolated_env / "good_bmed.pdf")
    doc = extract_document(pdf_path, run_ocr=False)
    det = analyze_deterministic(doc)

    assert det.index_number == "7284512"
    assert det.reference_number == "20945120"
    assert "Biomedical Engineering" in det.programme
    assert "September" in det.training_period
    assert det.has_login_sheet is True
    assert det.has_appraisal_form is True
    assert det.attachment_gate_passed is True
    assert det.internship_mode == "in_person"
    assert det.is_online_course is False
    assert det.figure_sequence_ok is True
    assert det.has_references_section is True
    assert det.reference_count == 2
    assert det.ieee_compliant_count == 2
    assert det.ieee_one_to_one_match is True
    assert det.ai_generated_flagged is False


def test_online_course_exemption_and_trailing_period_references(isolated_env: Path) -> None:
    pdf_path = make_online_course_pdf(isolated_env / "udemy_course.pdf")
    doc = extract_document(pdf_path, run_ocr=False)
    det = analyze_deterministic(doc)

    assert det.internship_mode == "online_course"
    assert det.is_online_course is True
    assert det.has_completion_certificate is True
    assert det.attachment_gate_passed is True
    assert det.suggested_mechanical_score >= 4.0
    # Verify "5.0 REFERENCES." with trailing period is detected cleanly
    assert det.has_references_section is True
    assert det.reference_count == 1
    assert det.ieee_compliant_count == 1


def test_in_person_mentioning_coursera_is_not_misclassified_online(isolated_env: Path) -> None:
    """Regression test: an in-person hospital intern mentioning an online tutorial must stay in_person."""
    pdf_path = isolated_env / "hospital_with_coursera.pdf"
    doc = fitz.open()
    doc.new_page().insert_text(
        (72, 72),
        "AN INTERNSHIP REPORT ON CLINICAL ENGINEERING ATTACHMENT AT THE BANK HOSPITAL\n"
        "Index Number: 7292723\nProgramme: BSc. Biomedical Engineering\nAcademic Year: 2025/2026\n",
    )
    doc.new_page().insert_text(
        (72, 72),
        "Week 3: In addition to repairing patient monitors, I watched a Cisco Networking Academy online course.\n",
    )
    doc.new_page().insert_text(
        (72, 72),
        "Our Ref: CoE-VACT/2026\n2025/2026 Vacation Training Log Sheet\nSupervisor Appraisal Form\n",
    )
    doc.save(str(pdf_path))
    doc.close()

    det = analyze_deterministic(extract_document(pdf_path, run_ocr=False))
    assert det.internship_mode == "in_person"
    assert det.is_online_course is False
    assert det.attachment_gate_passed is True


def test_ai_generated_forensics_flags_student_name_header_and_ghostscript(isolated_env: Path) -> None:
    pdf_path = make_ai_generated_pdf(isolated_env / "ai_gen.pdf")
    doc = extract_document(pdf_path, run_ocr=False)
    det = analyze_deterministic(doc)

    assert det.ai_generated_flagged is True
    assert det.ai_suspicion_level == "High"
    assert any("running header" in ev.lower() for ev in det.ai_forensic_evidence)
    assert any("ghostscript" in ev.lower() for ev in det.ai_forensic_evidence)
    assert any("AI-GENERATED DOCUMENT FLAGGED" in f for f in det.flags)


def test_flawed_docx_catches_out_of_order_figures_and_missing_forms(isolated_env: Path) -> None:
    docx_path = make_flawed_docx(isolated_env / "flawed.docx")
    doc = extract_document(docx_path, run_ocr=False)
    det = analyze_deterministic(doc)

    assert det.attachment_gate_passed is False
    assert det.figure_sequence_ok is False
    assert det.has_references_section is False
    assert det.ai_suspicion_level in ("Moderate", "High")


def test_aws_certified_online_course_detected(isolated_env: Path) -> None:
    """Official AWS re/Start + AWS Certified Cloud Practitioner credentials must be detected."""
    from dataclasses import replace

    import fitz

    from app.extractor import PageData

    pdf_path = isolated_env / "aws_cert_report.pdf"
    doc = fitz.open()
    doc.new_page().insert_text(
        (72, 72),
        "VACATION TRAINING REPORT: AWS CLOUD PRACTITIONER PROGRAM\n"
        "Student Name: Kwesi Boateng\nIndex Number: 7259999\n"
        "Cohort: AWS re/Start Practitioner\nAcademic Year: 2025/2026\n",
    )
    doc.new_page().insert_text(
        (72, 72),
        "1. Introduction & Objectives\n"
        "I completed the 13-week AWS re/Start cloud computing training covering EC2, IAM, S3, and VPC labs.\n",
    )
    doc.save(str(pdf_path))
    doc.close()

    extracted = extract_document(pdf_path, run_ocr=False)
    # Simulate OCR text extracted from an embedded AWS Certified Cloud Practitioner badge/certificate page
    cert_ocr = (
        "aws @certified\n"
        "Kwesi Boateng\n"
        "AWS Certified Cloud Practitioner\n"
        "VALIDATION NUMBER: a1b2c3d4e5f6\n"
        "VALIDATE AT: https://aws.amazon.com/Verification\n"
        "Issue Date: August 12, 2026\n"
        "Expiration Date: August 12, 2029\n"
    )
    extracted = replace(
        extracted,
        page_count=3,
        pages=extracted.pages + [PageData(page_number=3, text="Certification", ocr_text=cert_ocr)],
        full_text=extracted.full_text + "\n\n--- PAGE 3 ---\nCertification\n" + cert_ocr,
        raw_char_count=len(extracted.full_text) + len(cert_ocr),
        ocr_performed=True,
    )

    det = analyze_deterministic(extracted)
    assert det.internship_mode == "online_course"
    assert det.is_online_course is True
    assert det.has_completion_certificate is True
    assert det.attachment_gate_passed is True
    assert det.suggested_mechanical_score == 4.5


def test_in_person_passing_mention_of_certified_engineer_no_false_cert(isolated_env: Path) -> None:
    """Mentioning a certified supervisor in prose must NOT falsely trigger has_completion_certificate."""
    import fitz

    pdf_path = isolated_env / "in_person_aws_mention.pdf"
    doc = fitz.open()
    doc.new_page().insert_text(
        (72, 72),
        "VACATION INDUSTRIAL TRAINING REPORT AT KORLE BU TEACHING HOSPITAL\n"
        "Student Name: Ama Mensah\nIndex Number: 7260001\nAcademic Year: 2025/2026\n",
    )
    doc.new_page().insert_text(
        (72, 72),
        "During week 2, I shadowed an AWS Certified and Cisco Certified hospital network engineer.\n",
    )
    doc.new_page().insert_text(
        (72, 72),
        "Our Ref: CoE-VACT/2026\nVacation Training Log Sheet\nSupervisor Appraisal Form\n",
    )
    doc.save(str(pdf_path))
    doc.close()

    det = analyze_deterministic(extract_document(pdf_path, run_ocr=False))
    assert det.internship_mode == "in_person"
    assert det.has_completion_certificate is False


def test_student_reference_number_never_captures_word_fragment(isolated_env: Path) -> None:
    """'STUDENT REFERENCE NUMBER: 20980587' must extract '20980587', never 'ERENCE'."""
    pdf_path = isolated_env / "ref_num_cover.pdf"
    doc = fitz.open()
    doc.new_page().insert_text(
        (72, 72),
        "A REPORT ON VACATION INDUSTRIAL TRAINING\n"
        "by\n"
        "JANE SAMPLE DOE - 7291323\n"
        "STUDENT REFERENCE NUMBER: 20980587\n"
        "NOVEMBER, 2026.\n",
    )
    doc.save(str(pdf_path))
    doc.close()

    det = analyze_deterministic(extract_document(pdf_path, run_ocr=False))
    assert det.reference_number == "20980587"
    assert det.index_number == "7291323"


def test_ai_generated_forensics_flags_repeating_footer_with_student_name(isolated_env: Path) -> None:
    """Repeating AI-template student-name footers (bottom of page) must be flagged just like headers."""
    pdf_path = isolated_env / "ai_footer.pdf"
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "VACATION INDUSTRIAL TRAINING REPORT\n"
        "Student Name: Jane Sample Doe\n"
        "Index Number: 7299888\n"
        "Academic Year: 2025/2026\n",
    )
    for page_idx in range(2, 6):
        pg = doc.new_page()
        pg.insert_text((72, 140), f"Section {page_idx}.0 Technical work performed during week {page_idx}.\n")
        # Place repeating student-name template ONLY in the bottom footer (y ~ 765pt on 792pt page) with variable page num
        pg.insert_text(
            (72, pg.rect.height - 35),
            f"Vacation Industrial Training Report – Jane Sample Doe   Page {page_idx} of 5",
            fontsize=9,
        )
    doc.save(str(pdf_path))
    doc.close()

    det = analyze_deterministic(extract_document(pdf_path, run_ocr=False))
    assert det.ai_generated_flagged is True
    assert det.ai_likelihood_pct >= 65
    assert any("header/footer" in ev.lower() for ev in det.ai_forensic_evidence)
