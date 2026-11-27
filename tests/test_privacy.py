"""Offline tests for zero-token PII & clinical-identifier redaction before LLM calls."""

from __future__ import annotations

from app.deterministic import DeterministicReport
from app.llm_router import router
from app.privacy import is_redacted_placeholder, redact_pii_for_llm


def test_redact_pii_masks_student_contact_and_clinical_ids() -> None:
    raw = (
        "Student Name: Kofi Mensah-Bonsu\n"
        "Index Number: 7254321\n"
        "Reference Number: 20987654\n"
        "Email: kofi.mensah@st.knust.edu.gh | Phone: +233 24 123 4567 / 055-987-6543\n"
        "Ghana Card: GHA-123456789-0\n"
        "Patient Name: Akua Serwaa\n"
        "Folder No: KATH-998821\n"
        "NHIS Number: 88776655\n"
        "At Komfo Anokye Teaching Hospital, Kofi calibrated the ECG monitor at 120 mmHg in 2025/2026.\n"
    )
    redacted = redact_pii_for_llm(
        raw,
        student_name="Kofi Mensah-Bonsu",
        index_number="7254321",
        reference_number="20987654",
        filename="7254321 - Kofi Mensah-Bonsu.pdf",
    )

    assert "Kofi" not in redacted
    assert "Mensah" not in redacted
    assert "Bonsu" not in redacted
    assert "7254321" not in redacted
    assert "20987654" not in redacted
    assert "kofi.mensah@st.knust.edu.gh" not in redacted
    assert "055-987-6543" not in redacted
    assert "123 4567" not in redacted
    assert "GHA-123456789-0" not in redacted
    assert "Akua Serwaa" not in redacted
    assert "KATH-998821" not in redacted
    assert "88776655" not in redacted

    # Technical & institutional context MUST remain intact for fair grading
    assert "Komfo Anokye Teaching Hospital" in redacted
    assert "ECG monitor" in redacted
    assert "120 mmHg" in redacted
    assert "2025/2026" in redacted
    assert "[STUDENT_NAME]" in redacted
    assert "[INDEX_NUMBER]" in redacted
    assert "[REFERENCE_NUMBER]" in redacted
    assert "[EMAIL_REDACTED]" in redacted
    assert "[PHONE_REDACTED]" in redacted
    assert "[CLINICAL_ID_REDACTED]" in redacted


def test_llm_user_prompt_contains_zero_student_pii() -> None:
    det = DeterministicReport(
        student_name="Esi Osei-Tutu",
        index_number="7291111",
        reference_number="20991111",
        programme="BSc. Biomedical Engineering",
        company_name="Korle Bu Teaching Hospital",
        academic_year="2025/2026",
        title_checks={"student_name": True, "index_number": True, "programme": True},
        ai_generated_flagged=True,
        ai_forensic_evidence=[
            'AI-template running header with student name repeated across pages: "Vacation Industrial Training Report - Esi Osei-Tutu"'
        ],
    )
    prompt = router._build_user_prompt(
        compressed_text="Cover: Esi Osei-Tutu (7291111), email esi@example.com, repaired infusion pump.",
        det=det,
        plagiarism={"max_similarity": 0.0},
        filename="7291111 - Esi Osei-Tutu.pdf",
    )

    assert "Esi" not in prompt
    assert "Osei" not in prompt
    assert "Tutu" not in prompt
    assert "7291111" not in prompt
    assert "20991111" not in prompt
    assert "esi@example.com" not in prompt
    assert '"pii_redacted_for_privacy": true' in prompt
    assert "Korle Bu Teaching Hospital" in prompt
    assert "infusion pump" in prompt


def test_is_redacted_placeholder_detection() -> None:
    assert is_redacted_placeholder("[STUDENT_NAME]") is True
    assert is_redacted_placeholder("Name: [STUDENT_NAME]") is True
    assert is_redacted_placeholder("[INDEX_NUMBER]") is True
    assert is_redacted_placeholder("Korle Bu Teaching Hospital") is False
