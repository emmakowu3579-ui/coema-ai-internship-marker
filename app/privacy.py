"""Zero-token PII & clinical-identifier redaction before external LLM API calls.

Ensures student personal identifiers (name, index/reference numbers, emails, phone numbers,
Ghana Card IDs) and accidental clinical/patient identifiers never leave the local machine
when calling free-tier cloud LLMs, while preserving real metadata locally in SQLite.
"""

from __future__ import annotations

import re
from pathlib import Path

# Common non-name words that may appear in filenames or titles and must NOT be redacted
_NON_NAME_WORDS = {
    "internship",
    "report",
    "vacation",
    "training",
    "industrial",
    "attachment",
    "final",
    "bmed",
    "knust",
    "college",
    "engineering",
    "biomedical",
    "computer",
    "department",
    "university",
    "science",
    "technology",
    "hospital",
    "clinic",
    "medical",
    "centre",
    "center",
    "limited",
    "company",
    "ghana",
    "authority",
    "program",
    "programme",
    "cloud",
    "practitioner",
    "online",
    "course",
    "signed",
    "edited",
    "updated",
    "compressed",
    "copy",
    "document",
    "student",
    "unknown",
    "academic",
    "year",
    "pdf",
    "docx",
}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_GHANA_PHONE_RE = re.compile(r"(?<!\d)(?:\+?233[\s\-]?|0)(?:2[0345678]|5[0345679])[\s\-]?\d{3}[\s\-]?\d{4}(?!\d)")
_INTL_PHONE_RE = re.compile(r"(?<!\d)\+\d{1,3}[\s\-]?(?:\(?\d{2,4}\)?[\s\-]?){2,3}\d{3,4}(?!\d)")
_GHANA_CARD_RE = re.compile(r"\bGHA-\d{9}-\d\b", re.IGNORECASE)
_CLINICAL_ID_RE = re.compile(
    r"(\b(?:patient\s+name|patient\s+id|hospital\s+folder\s*(?:no\.?|number)?|folder\s+(?:no\.?|number)|mrn|nhis\s*(?:no\.?|number)?)\s*[:\-]\s*)([^\n,;]{2,45})",
    re.IGNORECASE,
)

REDACTED_PLACEHOLDERS = {
    "[student_name]",
    "[index_number]",
    "[reference_number]",
    "[email_redacted]",
    "[phone_redacted]",
    "[id_redacted]",
    "[clinical_id_redacted]",
}


def is_redacted_placeholder(value: str) -> bool:
    """Return True if a string contains any privacy redaction placeholder."""
    low = (value or "").strip().lower()
    if not low:
        return False
    return any(ph in low for ph in REDACTED_PLACEHOLDERS)


def _extract_name_tokens(student_name: str, filename: str = "") -> list[str]:
    """Collect full name + individual surname/given-name tokens >= 3 chars to mask."""
    tokens: list[str] = []
    clean_name = (student_name or "").strip()
    if clean_name and clean_name.lower() != "unknown":
        tokens.append(clean_name)
    for src in (clean_name, Path(filename).stem if filename else ""):
        for word in re.findall(r"[A-Za-z]{3,}", src):
            if word.lower() not in _NON_NAME_WORDS:
                tokens.append(word)
    # Longest first so full name matches before individual tokens
    seen: set[str] = set()
    ordered: list[str] = []
    for tok in sorted(tokens, key=len, reverse=True):
        key = tok.lower()
        if key not in seen:
            seen.add(key)
            ordered.append(tok)
    return ordered


def redact_pii_for_llm(
    text: str,
    *,
    student_name: str = "",
    index_number: str = "",
    reference_number: str = "",
    filename: str = "",
) -> str:
    """Mask student PII & accidental clinical identifiers before calling external LLM APIs."""
    if not text:
        return text

    out = text

    # 1. Mask exact index & reference numbers (digits >= 5 chars to avoid masking years/measurements)
    for raw_id, tag in (
        (index_number, "[INDEX_NUMBER]"),
        (reference_number, "[REFERENCE_NUMBER]"),
    ):
        clean_id = (raw_id or "").strip()
        if len(clean_id) >= 5 and clean_id.lower() != "unknown":
            out = re.sub(rf"(?<![A-Za-z0-9]){re.escape(clean_id)}(?![A-Za-z0-9])", tag, out)

    # 2. Mask emails, phone numbers, Ghana Card IDs, and labeled clinical/patient IDs
    out = _EMAIL_RE.sub("[EMAIL_REDACTED]", out)
    out = _GHANA_CARD_RE.sub("[ID_REDACTED]", out)
    out = _GHANA_PHONE_RE.sub("[PHONE_REDACTED]", out)
    out = _INTL_PHONE_RE.sub("[PHONE_REDACTED]", out)
    out = _CLINICAL_ID_RE.sub(r"\1[CLINICAL_ID_REDACTED]", out)

    # 3. Mask student full name & individual name tokens (case-insensitive whole-word)
    for tok in _extract_name_tokens(student_name, filename):
        out = re.sub(rf"\b{re.escape(tok)}\b", "[STUDENT_NAME]", out, flags=re.IGNORECASE)

    # Collapse adjacent duplicate [STUDENT_NAME] tags (e.g., "[STUDENT_NAME] [STUDENT_NAME]")
    out = re.sub(r"(?:\[STUDENT_NAME\]\s*){2,}", "[STUDENT_NAME] ", out)
    return out
