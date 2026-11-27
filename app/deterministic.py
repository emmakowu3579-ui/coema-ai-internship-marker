"""Zero-Token Deterministic Analyzer for KNUST C.O.E.MA Internship Reports.

Performs all objective, rule-based checks locally in Python (consuming 0 AI tokens):
1. Student details & Title page verification (Content A - 5%)
2. Organisation checks: Figure/Table sequential captioning, uncaptioned images,
   text alignment/justification, image sizing (Organisation - 15%)
3. Mechanical Accuracy Gate: Log-in sheet & Appraisal form attachment detection (5%)
4. References: IEEE referencing style & in-text citation consistency (2%)
5. Expression Pre-Check: Spelling error rate & AI-cliché heuristics (10%)
6. Cross-Report Batch Plagiarism Check (TF-IDF cosine similarity across all reports)
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.extractor import ExtractedDocument

try:
    from spellchecker import SpellChecker

    _SPELL = SpellChecker()
    # Add common KNUST / engineering / Ghana domain terms so they aren't flagged
    _SPELL.word_frequency.load_words(
        [
            "knust",
            "kumasi",
            "kwame",
            "nkrumah",
            "ghana",
            "accra",
            "takoradi",
            "tema",
            "biomedical",
            "mechatronics",
            "petrochemical",
            "geomatic",
            "telecommunications",
            "microcontroller",
            "arduino",
            "matlab",
            "simulink",
            "autocad",
            "solidworks",
            "multimeter",
            "oscilloscope",
            "calibration",
            "calibrations",
            "ppe",
            "hse",
            "ieee",
            "logbook",
            "vacational",
            "interns",
            "ecg",
            "gridco",
            "vra",
            "gwcl",
            "gnpc",
            "bme",
            "ct",
            "mri",
            "xray",
            "ultrasound",
            "ventilator",
            "defibrillator",
            "autoclave",
            "centrifuge",
            "plc",
            "scada",
            "hvac",
            "pcb",
            "substation",
            "switchgear",
            "transformer",
            "troubleshoot",
            "troubleshooting",
            "preventive",
            "corrective",
        ]
    )
except Exception:
    _SPELL = None


AI_CLICHE_PATTERNS = [
    r"\bdelve\s+into\b",
    r"\bin\s+today'?s\s+(rapidly\s+evolving|fast[- ]paced|modern)\b",
    r"\btestament\s+to\b",
    r"\bparamount\s+importance\b",
    r"\bseamless\s+integration\b",
    r"\bnavigat(?:e|ing)\s+the\s+complexities\b",
    r"\binvaluable\s+insights?\b",
    r"\bfoster(?:ed|ing)?\s+a\s+deep(?:er)?\s+understanding\b",
    r"\bholistic\s+understanding\b",
    r"\bnot\s+only\b.{1,50}\bbut\s+also\b",
    r"\bin\s+conclusion,\s+this\s+internship\s+has\s+been\s+an?\s+(?:invaluable|enriching|transformative)\b",
    r"\btapestry\b",
    r"\bunderscore(?:s|d)?\s+the\s+importance\b",
    r"\bpivotal\s+role\b",
    # BMED Swap-Test generic filler phrases (Rule 2)
    r"\bgained\s+valuable\s+(?:hands[- ]on\s+)?experience\b",
    r"\bapplied\s+classroom\s+(?:knowledge|theory)\s+to\s+real",
    r"\bbridg(?:e|ed|ing)\s+the\s+gap\s+between\s+theory\s+and\s+practice\b",
    r"\bexposed\s+me\s+to\s+the\s+real[- ]world\b",
    r"\binvaluable\s+learning\s+experience\b",
]


@dataclass
class DeterministicReport:
    # Extracted student metadata
    student_name: str = "Unknown"
    index_number: str = "Unknown"
    reference_number: str = "Unknown"
    programme: str = "Unknown"
    company_name: str = "Unknown"
    academic_year: str = "Unknown"
    training_period: str = "Unknown"

    # Content A (Title page - 5%)
    title_checks: dict[str, bool] = field(default_factory=dict)
    suggested_title_score: float = 0.0

    # Organisation (15%) & Anti-Summary Table Check
    figure_captions: list[tuple[int, str]] = field(default_factory=list)
    table_captions: list[tuple[int, str]] = field(default_factory=list)
    figure_sequence_ok: bool = True
    table_sequence_ok: bool = True
    sequence_issues: list[str] = field(default_factory=list)
    unreferenced_visuals: list[str] = field(default_factory=list)
    uncaptioned_images_warning: str | None = None
    corrupted_image_issues: list[str] = field(default_factory=list)
    table_to_text_ratio: float = 0.0
    table_summary_risk: bool = False
    alignment_score: float = 0.75
    image_sizing_issues: list[str] = field(default_factory=list)
    suggested_organisation_score: float = 0.0

    # Mechanical Accuracy Gate (5%) & Online-Course Exemption
    has_login_sheet: bool = False
    has_appraisal_form: bool = False
    internship_mode: str = "in_person"  # "in_person", "online_course", or "hybrid"
    is_online_course: bool = False
    has_completion_certificate: bool = False
    online_course_evidence: list[str] = field(default_factory=list)
    attachment_evidence: list[str] = field(default_factory=list)
    attachment_gate_passed: bool = False
    form_stamp_detected: bool = False
    form_signature_detected: bool = False
    form_verification_status: str = ""
    form_verification_evidence: list[str] = field(default_factory=list)
    suggested_mechanical_score: float = 0.0

    # Expression & AI-Generated Forensic Check (10%)
    word_count: int = 0
    spelling_error_rate: float = 0.0
    sample_misspellings: list[str] = field(default_factory=list)
    ai_cliche_hits: list[str] = field(default_factory=list)
    sentence_length_std: float = 0.0
    ai_suspicion_level: str = "Low"  # Low, Moderate, High
    ai_generated_flagged: bool = False
    ai_likelihood_pct: int = 0
    ai_forensic_evidence: list[str] = field(default_factory=list)
    docx_edit_minutes: int | None = None
    docx_revision_count: int | None = None
    camera_exif_photo_count: int = 0
    camera_exif_dates: list[str] = field(default_factory=list)
    site_specificity_score: int = 0
    authenticity_verdict: str = "Authentic"
    authenticity_rationale: str = ""

    # References (2%) — including 1:1 IEEE citation matching
    has_references_section: bool = False
    reference_count: int = 0
    ieee_compliant_count: int = 0
    intext_ieee_citations: int = 0
    ieee_one_to_one_match: bool = False
    uncited_ref_nums: list[int] = field(default_factory=list)
    missing_ref_nums: list[int] = field(default_factory=list)
    suggested_reference_score: float = 0.0

    # Summary flags for reviewer
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "student_name": self.student_name,
            "index_number": self.index_number,
            "reference_number": self.reference_number,
            "programme": self.programme,
            "company_name": self.company_name,
            "academic_year": self.academic_year,
            "training_period": self.training_period,
            "title_checks": self.title_checks,
            "suggested_title_score": round(self.suggested_title_score, 2),
            "figure_caption_count": len(self.figure_captions),
            "table_caption_count": len(self.table_captions),
            "figure_sequence_ok": self.figure_sequence_ok,
            "table_sequence_ok": self.table_sequence_ok,
            "sequence_issues": self.sequence_issues,
            "unreferenced_visuals": self.unreferenced_visuals,
            "uncaptioned_images_warning": self.uncaptioned_images_warning,
            "corrupted_image_issues": self.corrupted_image_issues,
            "table_to_text_ratio": round(self.table_to_text_ratio, 3),
            "table_summary_risk": self.table_summary_risk,
            "alignment_score": self.alignment_score,
            "image_sizing_issues": self.image_sizing_issues,
            "suggested_organisation_score": round(self.suggested_organisation_score, 2),
            "has_login_sheet": self.has_login_sheet,
            "has_appraisal_form": self.has_appraisal_form,
            "internship_mode": self.internship_mode,
            "is_online_course": self.is_online_course,
            "has_completion_certificate": self.has_completion_certificate,
            "online_course_evidence": self.online_course_evidence,
            "attachment_evidence": self.attachment_evidence,
            "attachment_gate_passed": self.attachment_gate_passed,
            "form_stamp_detected": self.form_stamp_detected,
            "form_signature_detected": self.form_signature_detected,
            "form_verification_status": self.form_verification_status,
            "form_verification_evidence": self.form_verification_evidence,
            "suggested_mechanical_score": round(self.suggested_mechanical_score, 2),
            "word_count": self.word_count,
            "spelling_error_rate": round(self.spelling_error_rate, 4),
            "sample_misspellings": self.sample_misspellings,
            "ai_cliche_hits": self.ai_cliche_hits,
            "sentence_length_std": round(self.sentence_length_std, 2),
            "ai_suspicion_level": self.ai_suspicion_level,
            "ai_generated_flagged": self.ai_generated_flagged,
            "ai_likelihood_pct": self.ai_likelihood_pct,
            "ai_forensic_evidence": self.ai_forensic_evidence,
            "docx_edit_minutes": self.docx_edit_minutes,
            "docx_revision_count": self.docx_revision_count,
            "camera_exif_photo_count": self.camera_exif_photo_count,
            "camera_exif_dates": self.camera_exif_dates,
            "site_specificity_score": self.site_specificity_score,
            "authenticity_verdict": self.authenticity_verdict,
            "authenticity_rationale": self.authenticity_rationale,
            "has_references_section": self.has_references_section,
            "reference_count": self.reference_count,
            "ieee_compliant_count": self.ieee_compliant_count,
            "intext_ieee_citations": self.intext_ieee_citations,
            "ieee_one_to_one_match": self.ieee_one_to_one_match,
            "uncited_ref_nums": self.uncited_ref_nums,
            "missing_ref_nums": self.missing_ref_nums,
            "suggested_reference_score": round(self.suggested_reference_score, 2),
            "flags": self.flags,
        }


def _check_sequential(items: list[tuple[int, str]], kind: str) -> tuple[bool, list[str]]:
    if not items:
        return True, []
    issues: list[str] = []
    nums = [n for n, _ in items]
    prev = 0
    for n in nums:
        if n < prev:
            issues.append(f"{kind} numbering out of order: {kind} {n} appears after {kind} {prev}.")
        elif prev > 0 and n > prev + 1:
            issues.append(f"{kind} numbering skips from {kind} {prev} to {kind} {n}.")
        prev = n
    if nums[0] != 1:
        issues.append(f"{kind} numbering starts at {kind} {nums[0]} instead of {kind} 1.")
    return len(issues) == 0, issues


def _extract_cover_info(cover_text: str, filename: str) -> dict[str, Any]:
    """Extract student details and check Content A (Title page) criteria."""
    # Reference number (e.g. "STUDENT REFERENCE NUMBER: 20980587", "Ref. No.: 20945120") — must contain >= 5 digits
    ref_match = re.search(
        r"(?:(?:student\s+)?ref(?:erence)?\.?\s*(?:no\.?|number)|student\s+ref\.?\b)\s*[:\-]?\s*\n?\s*((?=[A-Z0-9/\-]*\d{5})[A-Z0-9/\-]{6,15})",
        cover_text,
        re.IGNORECASE,
    )
    reference_number = ref_match.group(1).strip() if ref_match else "Unknown"

    # Index number: typically 7 digits (e.g. 8541220, 7291323) — must contain >= 5 digits
    idx_match = re.search(
        r"(?:index\s*(?:no\.?|number)|student\s*id|id\s*no\.?)\s*[:\-]?\s*\n?\s*((?=[A-Z0-9/\-]*\d{5})[A-Z0-9/\-]{5,15})",
        cover_text,
        re.IGNORECASE,
    )
    if not idx_match:
        # Fallback: 7-digit number that isn't the reference number
        for m in re.finditer(r"\b(\d{7,8})\b", cover_text):
            cand = m.group(1)
            if cand != reference_number:
                idx_match = m
                break
    index_number = idx_match.group(1).strip() if idx_match else "Unknown"

    # Student name (handles "Name: Kwame Mensah", "BY\nKWAME MENSAH", "Submitted by: ...")
    name_match = re.search(
        r"(?:name\s*(?:of\s*student)?|student\s*name|submitted\s*by|prepared\s*by|by)\s*[:\-]?\s*\n?\s*([A-Z][a-zA-Z\-']+(?:\s+[A-Z][a-zA-Z\-']+){1,3})",
        cover_text,
        re.IGNORECASE,
    )
    student_name = name_match.group(1).strip().title() if name_match else Path(filename).stem

    # Programme
    prog_match = re.search(
        r"(?:programme|program|b\.?sc\.?\s+(?:in\s+)?|department\s+of)\s*[:\-]?\s*\n?\s*([A-Za-z\s&]+?(?:Engineering|Science|Technology))",
        cover_text,
        re.IGNORECASE,
    )
    programme = prog_match.group(1).strip() if prog_match else "Unknown"

    # Company / Organization
    comp_match = re.search(
        r"(?:undertaken\s+at|experience\s+at|conducted\s+at|carried\s+out\s+at|attached\s+to|organization|company)\s*[:\-]?\s*([^\n]{3,80})",
        cover_text,
        re.IGNORECASE,
    )
    company_name = comp_match.group(1).strip(" .,:;\"'") if comp_match else "Unknown"

    # Academic year
    year_match = re.search(r"\b(20\d{2}\s*[/\-]\s*20\d{2}|20\d{2})\b", cover_text)
    academic_year = year_match.group(1).strip() if year_match else "Unknown"

    # Training period / dates (BMED Marking Scheme Table 2 & Section A)
    period_match = re.search(
        r"(?:training\s+period|duration|period|from)\s*[:\-]?\s*([0-9]{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+,?\s*20\d{2}\s*(?:to|[-–])\s*[0-9]{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+,?\s*20\d{2}|[A-Za-z]+\s*(?:20\d{2}\s*)?(?:to|[-–])\s*[A-Za-z]+\s*20\d{2})",
        cover_text,
        re.IGNORECASE,
    )
    training_period = re.sub(r"\s+", " ", period_match.group(1)).strip() if period_match else "Unknown"

    # Rubric A checks
    has_clear_title = bool(
        re.search(
            r"(?:internship|vacation\s+(?:industrial\s+)?training|industrial\s+(?:training|attachment|experience))\s+report|report\s+on\s+(?:vacation|industrial|internship)",
            cover_text,
            re.IGNORECASE,
        )
    )
    has_institution = bool(
        re.search(
            r"kwame\s+nkrumah|knust|college\s+of\s+engineering|university\s+of\s+science\s+and\s+technology",
            cover_text,
            re.IGNORECASE,
        )
    )
    checks = {
        "clear_title": has_clear_title,
        "index_number": index_number != "Unknown",
        "programme": programme != "Unknown",
        "institution_details": has_institution,
        "academic_year": academic_year != "Unknown",
    }
    # Score out of 5% (1 mark per element, clear_title weighted slightly higher)
    score = (
        (1.5 if checks["clear_title"] else 0.0)
        + (1.0 if checks["index_number"] else 0.0)
        + (0.85 if checks["programme"] else 0.0)
        + (0.85 if checks["institution_details"] else 0.0)
        + (0.8 if checks["academic_year"] else 0.0)
    )

    return {
        "student_name": student_name,
        "index_number": index_number,
        "reference_number": reference_number,
        "programme": programme,
        "company_name": company_name,
        "academic_year": academic_year,
        "training_period": training_period,
        "checks": checks,
        "score": min(5.0, round(score, 2)),
    }


def _detect_online_course(
    doc: ExtractedDocument,
    has_login_sheet: bool,
    has_appraisal_form: bool,
) -> tuple[str, bool, list[str]]:
    """Classify placement as 'in_person', 'hybrid', or 'online_course' using strict rules:
    1. Physical Forms Override: If a Log Sheet or Appraisal Form is attached, NEVER classify as pure 'online_course'.
    2. Cover & Opening Focus: Only classify as 'online_course' when no physical forms are attached AND the
       cover page / introduction (not a passing mention on page 15) centers on an online course rather than
       a physical host hospital/company/institution.
    """
    full_norm = re.sub(r"[\t\r]+", " ", doc.full_text.lower())
    cover_text = "\n".join(p.text for p in doc.pages[:2]).lower() if doc.pages else doc.full_text[:2500].lower()
    opening_text = "\n".join(p.text for p in doc.pages[:5]).lower() if doc.pages else doc.full_text[:6500].lower()
    ocr_text = "\n".join(p.ocr_text for p in doc.pages if p.ocr_text).lower()
    evidence: list[str] = []

    platform_patterns = [
        r"\budemy\b",
        r"\bcoursera\b",
        r"\bedx\b",
        r"\blinkedin\s+learning\b",
        r"\bdatacamp\b",
        r"\budacity\b",
        r"\bpluralsight\b",
        r"\bfreecodecamp\b",
        r"\bcodecademy\b",
        r"\bcisco\s+networking\s+academy\b",
        r"\bnetacad\b",
        r"\bgreat\s+learning\b",
        r"\bsimplilearn\b",
        r"\bgoogle\s+(?:career|it|data|project)\s+certificate\b",
        r"\bgoogle\s+cloud\s+(?:skills?\s+boost|certified|certification)\b",
        r"\baws\s+(?:skill\s+builder|academy|re/start|restart|cloud\s+practitioner|training\s+and\s+certification|certified)\b",
        r"\bmicrosoft\s+learn\b",
        r"\bibm\s+skillsbuild\b",
        r"\bmathworks\s+(?:training|academy)\b",
        r"\bmatlab\s+(?:onramp|academy)\b",
        r"\bsololearn\b",
        r"\bkaggle\s+learn\b",
        r"\balx\s+(?:africa|programme|program|software)\b",
        r"\bultralytics\s+academy\b",
    ]
    course_context_patterns = [
        r"\bonline\s+(?:course|internship|training\s+course|certification)\b",
        r"\bself[- ]paced\s+(?:online\s+)?course\b",
        r"\bvirtual\s+internship\b",
        r"\bremote\s+online\s+course\b",
    ]
    cert_patterns = [
        r"certificate\s+of\s+(?:course\s+|training\s+)?completion",
        r"certificate\s+of\s+(?:achievement|proficiency|excellence)",
        r"(?:certificate|credential|validation)\s+(?:no\.?|number|id|url|code)\s*:",
        r"(?:validate|verify)\s+at\s*:\s*https?://",
        r"aws\.amazon\.com/verification",
        r"credly\.com/badges",
        r"\b(?:aws|microsoft|google\s+cloud|cisco|oracle|comptia)\s+@?certified\b.{0,220}?(?:validation\s+number|validate\s+at|issue\s+date|expiration\s+date|credential\s+id|badge)",
        r"this\s+is\s+to\s+certify\s+that\b",
        r"awarded\s+this\s+certificate\b",
        r"successfully\s+completed\s+(?:the\s+)?(?:online\s+)?(?:course|program(?:me)?|training|specialization|track)\b",
    ]
    # Physical on-site host indicators on the cover page
    physical_host_patterns = [
        r"\bhospital\b",
        r"\bclinic\b",
        r"\bmedical\s+cent(?:re|er)\b",
        r"\blimited\b|\bltd\.?\b",
        r"\bcompany\b",
        r"\bauthority\b",
        r"\bcommission\b",
        r"\bministry\b",
        r"\bcorporation\b",
        r"\bports?\s+and\s+harbours?\b",
        r"\bsubstation\b",
        r"\bplant\b",
        r"\bindustrial\s+attachment\s+(?:at|undertaken\s+at)\b",
        r"\bclinical\s+engineering\s+attachment\b",
    ]

    opening_platforms = [
        re.sub(r"\s+", " ", m.group(0)).strip()
        for p in platform_patterns
        if (m := re.search(p, opening_text))
    ]
    ocr_platforms = [
        re.sub(r"\s+", " ", m.group(0)).strip()
        for p in platform_patterns
        if (m := re.search(p, ocr_text))
    ]
    all_platforms = sorted(set(opening_platforms + ocr_platforms))

    opening_course_hits = sum(1 for p in course_context_patterns if re.search(p, opening_text))
    has_cert = any(re.search(p, full_norm, re.DOTALL) for p in cert_patterns)
    has_physical_host_on_cover = any(re.search(p, cover_text) for p in physical_host_patterns)
    has_physical_forms = has_login_sheet or has_appraisal_form

    if all_platforms:
        evidence.append(f"Online platform in intro/certificate: {', '.join(all_platforms[:3])}")
    if has_cert:
        evidence.append("Course / Industry Certificate detected")
    if opening_course_hits:
        evidence.append("Online/self-paced course framing in opening pages")

    # RULE 1: Physical Log Sheet or Appraisal Form attached -> NEVER pure online_course!
    if has_physical_forms:
        if has_cert and (opening_platforms or opening_course_hits):
            evidence.append("Physical KNUST forms + online course detected -> classified as Hybrid")
            return "hybrid", has_cert, evidence
        return "in_person", has_cert, []

    # RULE 2: No physical forms attached — require clear cover/intro online-course framing
    # AND no physical hospital/company host dominating the cover page.
    strong_opening_online = bool(
        (opening_platforms and (opening_course_hits >= 1 or has_cert or not has_physical_host_on_cover))
        or (opening_course_hits >= 1 and has_cert and not has_physical_host_on_cover)
        or (ocr_platforms and has_cert and not has_physical_host_on_cover)
    )
    if strong_opening_online:
        return "online_course", has_cert, evidence

    return "in_person", has_cert, []


def _check_attachments(doc: ExtractedDocument) -> tuple[bool, bool, list[str]]:
    """Detect whether KNUST Vacation Training Log Sheet and Appraisal Form are attached (text or scanned OCR)."""
    full_lower = doc.full_text.lower()
    # Normalize minor OCR spacing/punctuation glitches
    normalized = re.sub(r"[\t\r]+", " ", full_lower)
    evidence: list[str] = []

    login_patterns = [
        r"vacation\s+training\s+log\s*sheet",
        r"training\s+log\s*sheet",
        r"\blog\s*sheet\b",
        r"log[\s\-]?in\s+sheet",
        r"daily\s+log\s*sheet",
        r"log\s*book",
        r"industrial\s+training\s+log",
        r"attendance\s+(?:sheet|record|log)",
        r"weekly\s+log\s*(?:sheet|form)",
        r"student'?s?\s+log\s*sheet",
        # Exact KNUST College of Engineering form fingerprints (CoE-VACT form layout)
        r"coe[\s\-]*vact\s*/?\s*20\d{2}",
        r"activities\s+undertaken",
        r"week\s+begins.{0,60}week\s+ends",
        r"training\s+period\s*:?\s*from.{0,80}week\s+no",
    ]
    appraisal_patterns = [
        r"appraisal\s+form",
        r"student\s+appraisal",
        r"vacation\s+training\s+(?:student\s+)?appraisal",
        r"supervisor'?s?\s+(?:appraisal|evaluation|assessment)\s*(?:form|report)?",
        r"industrial\s+supervisor\s+(?:report|assessment|appraisal|evaluation)",
        r"performance\s+appraisal",
        r"assessment\s+by\s+(?:industrial\s+)?supervisor",
        r"intern\s+(?:appraisal|assessment|evaluation)\s+form",
        r"confidential\s+(?:report|appraisal|assessment)",
        r"punctuality.{0,120}(?:attitude|initiative|conduct|competence)",
    ]

    has_login = False
    for pat in login_patterns:
        if re.search(pat, normalized, re.DOTALL):
            has_login = True
            evidence.append(f"Matched Vacation Training Log Sheet indicator: '{pat}'")
            break

    # Secondary composite match for noisy OCR on KNUST Log Sheet (Provost letterhead + Supervisor + Date/Signature)
    if not has_login:
        ocr_pages_text = "\n".join(p.ocr_text.lower() for p in doc.pages if p.ocr_text)
        if ocr_pages_text:
            hits = sum(
                1
                for kw in (
                    "office of the provost",
                    "provost.coe@knust",
                    "training period",
                    "week begins",
                    "week ends",
                    "week no",
                    "name of supervisor",
                    "activities undertaken",
                    "log sheet",
                    "coe-vact",
                )
                if kw in ocr_pages_text
            )
            if hits >= 2:
                has_login = True
                evidence.append(f"Matched KNUST Vacation Training Log Sheet layout ({hits} printed form fields via OCR)")

    has_appraisal = False
    for pat in appraisal_patterns:
        if re.search(pat, normalized, re.DOTALL):
            has_appraisal = True
            evidence.append(f"Matched Appraisal Form indicator: '{pat}'")
            break

    # If OCR wasn't available but there are scanned pages in the PDF, note it clearly
    if doc.scanned_page_numbers and not doc.ocr_performed:
        evidence.append(
            f"Detected scanned/image-only pages {doc.scanned_page_numbers} (OCR disabled or unavailable — verify manually)."
        )

    return has_login, has_appraisal, evidence


def _expand_citation_nums(body_text: str) -> set[int]:
    """Extract all cited reference numbers from IEEE bracket citations like [1], [2, 3], [1]-[4], [1–3]."""
    nums: set[int] = set()
    for grp in re.findall(r"\[(\d+(?:\s*(?:[-–,]|\]\s*[-–]\s*\[)\s*\d+)*)\]", body_text):
        # Expand ranges like 1-3 or 1–3
        for part in re.split(r"\s*,\s*", grp):
            rng = re.split(r"\s*(?:[-–]|\]\s*[-–]\s*\[)\s*", part)
            if len(rng) == 2 and rng[0].isdigit() and rng[1].isdigit():
                a, b = int(rng[0]), int(rng[1])
                if 1 <= a <= b <= 200 and (b - a) <= 30:
                    nums.update(range(a, b + 1))
            elif part.strip().isdigit():
                val = int(part.strip())
                if 1 <= val <= 200:
                    nums.add(val)
    return nums


def _check_references(full_text: str) -> dict[str, Any]:
    """Verify References section, IEEE syntax, and 1:1 citation-to-list matching (BMED Section I - 2%)."""
    # Strip Table of Contents dot-leader lines first so "6.0 REFERENCES ....... 25" doesn't match
    no_toc = "\n".join(
        line
        for line in full_text.splitlines()
        if not re.search(r"\.{4,}\s*\d+\s*$", line.strip())
    )

    heading_pat = re.compile(
        r"(?:^|\n)[ \t]*(?:(?:CHAPTER\s+(?:\d+|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN)\s*[:.\-–]?\s*)|(?:\d+(?:\.\d+)*\.?\s+))?(?:REFERENCES?|BIBLIOGRAPHY|WORKS\s+CITED)[ \t]*[:.\-–]?(?:[ \t]*\n|$)",
        re.IGNORECASE,
    )
    matches = list(heading_pat.finditer(no_toc))
    if not matches:
        return {
            "has_references": False,
            "ref_count": 0,
            "ieee_compliant": 0,
            "intext_citations": 0,
            "one_to_one": False,
            "uncited_refs": [],
            "missing_refs": [],
            "score": 0.0,
        }

    chosen_match = matches[-1]
    for m in reversed(matches):
        tail = no_toc[m.end() :].strip()
        if len(tail) > 30:
            chosen_match = m
            break

    ref_body = no_toc[chosen_match.end() :]
    app_split = re.split(
        r"\n[ \t]*(?:(?:\d+(?:\.\d+)*\.?\s+)?(?:APPENDIX|APPENDICES)|LOG[\s\-]?IN|VACATION\s+TRAINING\s+LOG|APPRAISAL\s+FORM|\[OCR_)",
        ref_body,
        flags=re.IGNORECASE,
    )
    ref_body = re.sub(r"--- PAGE \d+ ---", "\n", app_split[0]).strip()

    ieee_chunks = [
        re.sub(r"\s+", " ", chunk).strip()
        for chunk in re.split(r"(?=(?:^|\n)[ \t]*\[\d+\](?:\s|$))", ref_body)
        if re.match(r"^\[\d+\]", chunk.strip())
    ]
    ref_nums: set[int] = set()
    for ch in ieee_chunks:
        m_num = re.match(r"^\[(\d+)\]", ch)
        if m_num:
            ref_nums.add(int(m_num.group(1)))

    other_entries = [
        line.strip()
        for line in ref_body.splitlines()
        if len(line.strip()) > 30 and not re.fullmatch(r"\d{1,3}", line.strip())
    ]
    ref_count = len(ieee_chunks) if ieee_chunks else min(len(other_entries), 40)

    ieee_compliant = 0
    for entry in ieee_chunks:
        has_ieee_markers = bool(
            re.search(
                r'["“].+?["”]|https?://|\[Online\]|Available:|doi:|vol\.|no\.|pp?\.|Accessed:',
                entry,
                re.IGNORECASE,
            )
        )
        if has_ieee_markers:
            ieee_compliant += 1

    body_before_refs = no_toc[: chosen_match.start()]
    intext_matches = re.findall(r"\[\d+(?:\s*[-–,]\s*\d+)*\]", body_before_refs)
    intext_citations = len(intext_matches)
    cited_nums = _expand_citation_nums(body_before_refs)

    uncited_refs = sorted(ref_nums - cited_nums) if ref_nums else []
    missing_refs = sorted(cited_nums - ref_nums) if ref_nums else []
    one_to_one = bool(ref_nums) and not uncited_refs and not missing_refs

    # Score out of 2.0 (gentle penalty for 1-2 minor uncited references if IEEE format is solid)
    score = 0.0
    if ref_count > 0:
        if ieee_chunks:
            compliance_ratio = ieee_compliant / max(1, len(ieee_chunks))
            score = 0.8 + 0.7 * compliance_ratio
            if one_to_one:
                score += 0.5
            elif intext_citations > 0:
                # Minor polish deduction (-0.25) when only 1-2 citations don't match 1:1
                mismatch_count = len(uncited_refs) + len(missing_refs)
                score += 0.35 if mismatch_count <= 2 else 0.2
        else:
            score = 0.5
    return {
        "has_references": True,
        "ref_count": ref_count,
        "ieee_compliant": ieee_compliant,
        "intext_citations": intext_citations,
        "one_to_one": one_to_one,
        "uncited_refs": uncited_refs[:15],
        "missing_refs": missing_refs[:15],
        "score": min(2.0, round(score, 2)),
    }


def _detect_ai_document_forensics(
    doc: ExtractedDocument,
    student_name: str,
    cliche_count: int,
    word_count: int,
) -> tuple[bool, str, list[str]]:
    """Forensic zero-token detection of AI-generated / scripted PDF & DOCX reports.

    Catches classic telltale fingerprints:
    1. Repeated AI-template running headers embedding the report title + student's name
       (e.g., 'Vacation Industrial Training Report – Jane Doe').
    2. Programmatic / AI code-interpreter PDF generators (Ghostscript, ReportLab, WeasyPrint,
       Pandoc, python-docx, HeadlessChrome) combined with stylistic AI indicators.
    3. Heavy em-dash ('—') overuse, zero-width space copy-paste artifacts ('\\u200b'),
       or leaked raw Markdown syntax ('**bold**', '### Heading').
    """
    from collections import Counter

    evidence: list[str] = []
    score = 0
    has_student_name_header = False

    # 1. Check repeating running headers containing student name / AI template format
    name_tokens = [
        tok.lower()
        for tok in re.findall(r"[A-Za-z]{3,}", f"{student_name} {Path(doc.filename).stem}")
        if tok.lower()
        not in {
            "internship",
            "report",
            "vacation",
            "training",
            "industrial",
            "attachment",
            "final",
            "bmed",
            "knust",
            "pdf",
            "docx",
        }
    ]
    unique_name_tokens = list(dict.fromkeys(name_tokens))

    if doc.running_headers:
        counts = Counter(doc.running_headers)
        min_repeats = 1 if doc.file_type == "docx" else 3
        for top_hdr, top_cnt in counts.most_common(6):
            if top_cnt < min_repeats:
                continue
            hdr_low = top_hdr.lower()
            has_report_word = any(w in hdr_low for w in ("report", "training", "internship", "attachment"))
            matched_name_toks = [t for t in unique_name_tokens if re.search(rf"\b{re.escape(t)}\b", hdr_low)]
            matches_template_dash = bool(
                re.search(
                    r"(?:vacation|industrial|internship|training)\s+.*report\s*[–—\-|:]\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+",
                    top_hdr,
                )
            )
            if matches_template_dash or (has_report_word and len(matched_name_toks) >= 2):
                has_student_name_header = True
                score += 4
                evidence.append(
                    f"AI-template running header/footer with student name repeated across pages: \"{top_hdr}\""
                )
                break

    # 2. Check programmatic / scripted PDF/DOCX producer metadata
    meta_str = f"{doc.pdf_creator} {doc.pdf_producer}".lower()
    scripted_generators = (
        "reportlab",
        "weasyprint",
        "ghostscript",
        "pandoc",
        "wkhtmltopdf",
        "fpdf",
        "python-docx",
        "headlesschrome",
        "puppeteer",
        "pypdf",
    )
    matched_gen = [g for g in scripted_generators if g in meta_str]
    if matched_gen:
        score += 2
        evidence.append(
            f"Scripted/non-Word document generator metadata: '{doc.pdf_producer or doc.pdf_creator}'"
        )

    # 3. Stylistic & copy-paste AI fingerprints (em-dash spam, zero-width spaces, leaked markdown)
    em_dashes = doc.full_text.count("—")
    em_per_1k = (em_dashes / max(1, word_count)) * 1000.0
    if em_dashes >= 10 and em_per_1k >= 1.5:
        score += 2
        evidence.append(f"Heavy em-dash ('—') usage typical of LLM output ({em_dashes} occurrences)")

    zwsp_count = doc.full_text.count("\u200b")
    if zwsp_count >= 5:
        score += 2
        evidence.append(f"Copy-paste web AI formatting artifacts detected ({zwsp_count} zero-width spaces)")

    raw_md_hits = len(re.findall(r"\*\*[^*\n]{3,60}\*\*|^#{2,4}\s+\w+", doc.full_text, flags=re.MULTILINE))
    if raw_md_hits >= 3:
        score += 3
        evidence.append(f"Unconverted Markdown syntax found in report body ({raw_md_hits} occurrences)")

    if cliche_count >= 4:
        score += 2
        evidence.append(f"High density of AI cliché/Swap-Test phrases ({cliche_count} matches)")
    elif cliche_count >= 2:
        score += 1

    # 4. DOCX authoring provenance forensics (edit duration & single-revision bulk paste)
    if doc.file_type == "docx":
        if doc.docx_edit_minutes is not None and doc.docx_edit_minutes <= 10 and word_count >= 1200:
            score += 2
            evidence.append(
                f"DOCX editing time is only {doc.docx_edit_minutes} min for ~{word_count:,} words (possible bulk AI paste or scripted export)"
            )
        if doc.docx_revision_count is not None and doc.docx_revision_count <= 1 and word_count >= 1500:
            score += 1
            evidence.append(
                f"DOCX saved with only {doc.docx_revision_count} revision for ~{word_count:,} words"
            )

    flagged = has_student_name_header or score >= 4
    if flagged:
        level = "High"
    elif score >= 2:
        level = "Moderate"
    else:
        level = "Low"

    return flagged, level, evidence


def compute_ai_likelihood_pct(
    *,
    doc: ExtractedDocument | None = None,
    ai_forensic_evidence: list[str] | None = None,
    cliche_count: int = 0,
    sentence_length_std: float = 0.0,
    word_count: int = 0,
    ai_flagged: bool = False,
    llm_ai_generated: bool = False,
    llm_swap_padding: bool = False,
    llm_assessment: str = "",
) -> int:
    """Compute a calibrated 0-100% composite AI-generation indicator from forensic + stylistic signals."""
    pct = 0.0
    ev_lower = " | ".join(ai_forensic_evidence or []).lower()

    if "running header" in ev_lower:
        pct += 42.0
    if "scripted/non-word" in ev_lower:
        pct += 18.0
    if "unconverted markdown" in ev_lower:
        pct += 22.0
    if "zero-width spaces" in ev_lower:
        pct += 14.0
    elif doc is not None and doc.full_text.count("\u200b") >= 1:
        pct += 6.0

    # Smooth em-dash density contribution
    if doc is not None:
        em_dashes = doc.full_text.count("—")
        em_per_1k = (em_dashes / max(1, word_count)) * 1000.0
        if em_dashes >= 10 and em_per_1k >= 1.5:
            pct += 14.0
        elif em_dashes >= 4 and em_per_1k >= 0.7:
            pct += 7.0
    elif "em-dash" in ev_lower:
        pct += 14.0

    # DOCX edit-time & revision signals
    if "editing time is only" in ev_lower:
        pct += 18.0
    if "only 1 revision" in ev_lower or "only 0 revision" in ev_lower:
        pct += 8.0

    # AI cliché / Swap-Test phrase density (up to +18%)
    pct += min(18.0, cliche_count * 4.5)

    # Low sentence-length burstiness (unnaturally uniform pacing)
    if 0.0 < sentence_length_std < 5.5:
        pct += 10.0
    elif 0.0 < sentence_length_std < 6.5:
        pct += 5.0

    # Reconcile with LLM qualitative assessment when available
    if llm_ai_generated:
        pct = max(pct + 15.0, 74.0)
    elif llm_swap_padding:
        pct += 14.0
    elif llm_assessment.lower().startswith("moderate"):
        pct = max(pct, 38.0)
    elif llm_assessment.lower().startswith("high"):
        pct = max(pct, 68.0)

    if ai_flagged:
        pct = max(pct, 65.0)

    return int(round(max(0.0, min(99.0, pct))))


def _compute_site_specificity(doc: ExtractedDocument) -> tuple[int, list[str]]:
    """Measure concrete site/equipment/measurement grounding that pure AI fabrications usually lack."""
    txt = doc.full_text
    low = txt.lower()
    hits: list[str] = []

    brand_models = (
        "mindray",
        "philips",
        "siemens",
        "drager",
        "dräger",
        "fluke",
        "baxter",
        "nihon kohden",
        "fresenius",
        "olympus",
        "shimadzu",
        "arduino",
        "stm32",
        "esp32",
        "raspberry pi",
        "solidworks",
        "autocad",
        "matlab",
        "proteus",
        "kicad",
        "ec2",
        "vpc",
        "iam",
        "ubuntu",
        "cisco",
        "plc",
        "scada",
    )
    matched_brands = [b for b in brand_models if re.search(rf"\b{re.escape(b)}\b", low)]
    if matched_brands:
        hits.append(f"Named equipment/tools ({', '.join(matched_brands[:4])})")

    # Technical measurements with engineering units
    unit_matches = re.findall(
        r"\b\d+(?:\.\d+)?\s*(?:mmHg|mV|kV|mA|Hz|kHz|MHz|Ohm|°C|psi|bar|L/min|BPM|SpO2|dB|kW|ms|mm|cm)\b",
        txt,
    )
    if len(unit_matches) >= 3:
        hits.append(f"Quantitative measurements ({len(unit_matches)} values with units)")

    # Concrete operational friction / hands-on clinical/workshop markers
    ops_terms = (
        "fuse",
        "power supply",
        "cuff",
        "probe",
        "sensor",
        "error code",
        "spare part",
        "fault",
        "calibrat",
        "autoclave",
        "steriliz",
        "preventive maintenance",
        "troubleshoot",
        "icu",
        "nicu",
        "theatre",
        "ward",
    )
    matched_ops = [t for t in ops_terms if t in low]
    if len(matched_ops) >= 3:
        hits.append(f"Hands-on operational details ({len(matched_ops)} markers)")

    score = min(4, len(matched_brands)) + (2 if len(unit_matches) >= 3 else (1 if unit_matches else 0)) + min(4, len(matched_ops) // 2)
    return score, hits


def compute_authenticity_verdict(
    *,
    ai_flagged: bool,
    ai_suspicion_level: str,
    internship_mode: str,
    has_login_sheet: bool,
    has_appraisal_form: bool,
    form_stamp_detected: bool,
    form_signature_detected: bool,
    has_completion_certificate: bool,
    camera_exif_photo_count: int,
    site_specificity_score: int,
    logbook_contradiction: bool = False,
) -> tuple[str, str]:
    """Classify report into 3 actionable tiers separating Placement Authenticity from AI Drafting.

    Returns (verdict, concise_rationale):
      - 'Authentic'
      - 'Real Placement + AI-Assisted Draft'
      - 'Suspected AI Fabrication — Needs Viva'
    """
    if logbook_contradiction:
        return (
            "Suspected AI Fabrication — Needs Viva",
            "Contradiction detected between report claims and attached logbook; conduct 60-second Micro-Viva.",
        )

    is_ai_suspect = ai_flagged or ai_suspicion_level == "High"
    if not is_ai_suspect:
        proof_parts: list[str] = []
        if internship_mode == "online_course":
            if has_completion_certificate:
                proof_parts.append("certificate detected")
        else:
            if has_login_sheet and has_appraisal_form:
                if form_stamp_detected or form_signature_detected:
                    proof_parts.append("signed/stamped KNUST forms")
                else:
                    proof_parts.append("KNUST forms attached")
        if camera_exif_photo_count > 0:
            proof_parts.append(f"{camera_exif_photo_count} original camera EXIF photo(s)")
        if site_specificity_score >= 4:
            proof_parts.append(f"strong technical specificity ({site_specificity_score}/10)")
        rationale = (
            "No strong AI-generation fingerprints"
            + (f"; grounded by {', '.join(proof_parts)}." if proof_parts else ".")
        )
        return "Authentic", rationale

    # AI writing or document forensics WERE triggered — now check independent proof of real placement!
    placement_proofs: list[str] = []
    if internship_mode == "online_course":
        if has_completion_certificate:
            placement_proofs.append("verified course/industry certificate")
        if site_specificity_score >= 3:
            placement_proofs.append(f"concrete technical lab details ({site_specificity_score}/10)")
        real_placement_confirmed = has_completion_certificate and site_specificity_score >= 3
    else:
        if has_login_sheet and has_appraisal_form and (form_stamp_detected or form_signature_detected):
            placement_proofs.append("signed/stamped KNUST Log Sheet & Appraisal Form")
        elif has_login_sheet and has_appraisal_form:
            placement_proofs.append("KNUST Log Sheet & Appraisal Form attached")
        if camera_exif_photo_count > 0:
            placement_proofs.append(f"{camera_exif_photo_count} camera EXIF site photo(s)")
        if site_specificity_score >= 4:
            placement_proofs.append(f"site-specific technical grounding ({site_specificity_score}/10)")
        real_placement_confirmed = bool(
            (has_login_sheet and has_appraisal_form and (form_stamp_detected or form_signature_detected))
            or (has_login_sheet and camera_exif_photo_count >= 1)
            or (has_login_sheet and has_appraisal_form and site_specificity_score >= 4)
        )

    if real_placement_confirmed:
        return (
            "Real Placement + AI-Assisted Draft",
            f"AI drafting/template signals detected, but real placement is corroborated by {', '.join(placement_proofs)}. Apply Expression deduction rather than failing the placement.",
        )

    return (
        "Suspected AI Fabrication — Needs Viva",
        "Strong AI-generation signals combined with weak or missing independent placement proof (unsigned/missing forms, missing certificate, or low technical specificity). Conduct 60-second Micro-Viva.",
    )


def generate_fallback_viva_questions(doc: ExtractedDocument, det: DeterministicReport) -> list[str]:
    """Zero-token fallback generating 3 tailored 60-second Micro-Viva spot-check questions."""
    host = det.company_name if det.company_name and det.company_name != "Unknown" else "your host facility/programme"
    q_list: list[str] = []

    if det.figure_captions:
        fnum, fcap = det.figure_captions[0]
        q_list.append(
            f"Without looking at your report, walk through Figure {fnum} ('{fcap[:70]}') — what exact problem or step were you performing when you captured it?"
        )
    else:
        q_list.append(
            f"Name two specific pieces of equipment, systems, or lab exercises you personally handled at {host}, and describe one fault or challenge you encountered."
        )

    if det.internship_mode == "online_course":
        q_list.append(
            "Explain one hands-on lab, project, or assessment from your online course in your own words — what input did you configure and how did you verify the output?"
        )
        q_list.append(
            "Show or state how your completion/industry certificate can be independently verified (platform account or validation URL)."
        )
    else:
        q_list.append(
            f"Who was your direct unit supervisor at {host}, which specific room/ward/workshop did you report to daily, and what tools did you use most frequently?"
        )
        q_list.append(
            "Pick one week from your Vacation Training Log Sheet and explain step-by-step how you tested or verified that your repair/maintenance task succeeded safely."
        )

    return q_list[:3]


def _check_expression_heuristics(full_text: str) -> dict[str, Any]:
    """Local zero-token spelling, readability, and AI-cliché heuristics."""
    # Remove page markers & OCR tags
    clean = re.sub(r"--- PAGE \d+ ---|\[OCR_[^\]]+\]|\[TABLE \d+\]", " ", full_text)
    words = re.findall(r"\b[a-zA-Z]{3,}\b", clean)
    word_count = len(words)

    # Spelling check on a representative sample (up to 1500 unique lowercase words for speed)
    misspelled_sample: list[str] = []
    err_rate = 0.0
    if _SPELL and word_count > 50:
        # Filter out ALL-CAPS acronyms and capitalized proper nouns
        lowercase_words = [w for w in words if w.islower()]
        if lowercase_words:
            sample = lowercase_words[:2000]
            unknown = _SPELL.unknown(sample)
            err_rate = len(unknown) / len(sample)
            misspelled_sample = sorted(list(unknown))[:15]

    # AI cliché hits
    cliche_hits: list[str] = []
    for pat in AI_CLICHE_PATTERNS:
        matches = re.findall(pat, clean, re.IGNORECASE)
        if matches:
            sample_m = matches[0] if isinstance(matches[0], str) else str(matches[0])
            cliche_hits.append(sample_m.strip())

    # Sentence length burstiness (human technical writing has varied sentence lengths; raw LLM output is often uniform)
    sentences = [s.strip() for s in re.split(r"[.!?]+", clean) if len(s.strip().split()) >= 5]
    sent_lengths = [len(s.split()) for s in sentences[:200]]
    sent_std = statistics.pstdev(sent_lengths) if len(sent_lengths) >= 10 else 0.0

    if len(cliche_hits) >= 4 or (len(cliche_hits) >= 2 and 0 < sent_std < 5.5):
        ai_level = "High"
    elif len(cliche_hits) >= 2:
        ai_level = "Moderate"
    else:
        ai_level = "Low"

    return {
        "word_count": word_count,
        "spelling_error_rate": err_rate,
        "sample_misspellings": misspelled_sample,
        "ai_cliche_hits": cliche_hits[:10],
        "sentence_length_std": sent_std,
        "ai_suspicion_level": ai_level,
    }


def analyze_deterministic(doc: ExtractedDocument) -> DeterministicReport:
    """Run all zero-token deterministic checks on an extracted report."""
    report = DeterministicReport()
    flags: list[str] = []

    # 1. Cover page / Title page (first 2 pages or first 2500 chars)
    cover_text = "\n".join(p.text for p in doc.pages[:2]) if doc.pages else doc.full_text[:2500]
    cover = _extract_cover_info(cover_text, doc.filename)
    report.student_name = cover["student_name"]
    report.index_number = cover["index_number"]
    report.reference_number = cover["reference_number"]
    report.programme = cover["programme"]
    report.company_name = cover["company_name"]
    report.academic_year = cover["academic_year"]
    report.training_period = cover["training_period"]
    report.title_checks = cover["checks"]
    report.suggested_title_score = cover["score"]

    missing_title_items = [k.replace("_", " ") for k, v in cover["checks"].items() if not v]
    if missing_title_items:
        flags.append(f"Title page missing/unclear: {', '.join(missing_title_items)}")

    # 2. Organisation: Figures, Tables, Sequential Captions, Alignment, Image Sizing
    # Ignore Table of Contents / List of Figures lines (which end with dot leaders + page numbers)
    body_lines = [
        line
        for line in doc.full_text.splitlines()
        if not re.search(r"\.{4,}\s*\d+\s*$", line.strip())
    ]
    body_no_toc = "\n".join(body_lines)

    fig_matches = re.findall(
        r"(?:^|\n)\s*(?:Figure|Fig\.?)\s+(\d+)(?:\.\d+)?\s*[:.\-–]?\s*([^\n]{3,100})",
        body_no_toc,
        re.IGNORECASE,
    )
    tbl_matches = re.findall(
        r"(?:^|\n)\s*Table\s+(\d+)(?:\.\d+)?\s*[:.\-–]?\s*([^\n]{3,100})",
        body_no_toc,
        re.IGNORECASE,
    )

    report.figure_captions = [(int(n), cap.strip()) for n, cap in fig_matches]
    report.table_captions = [(int(n), cap.strip()) for n, cap in tbl_matches]

    fig_ok, fig_issues = _check_sequential(report.figure_captions, "Figure")
    tbl_ok, tbl_issues = _check_sequential(report.table_captions, "Table")
    report.figure_sequence_ok = fig_ok
    report.table_sequence_ok = tbl_ok
    report.sequence_issues = (fig_issues + tbl_issues)[:4]
    if report.sequence_issues:
        flags.append(
            f"Minor visual numbering note ({len(fig_issues) + len(tbl_issues)} slip(s), e.g. {report.sequence_issues[0]} — may be side-by-side layout)."
        )

    # Check whether captioned Figures & Tables are explicitly referenced in prose (light polish note only)
    unreferenced: list[str] = []
    for fnum, _ in report.figure_captions[:30]:
        mentions = re.findall(rf"\b(?:Figure|Fig\.?)\s+{fnum}\b", body_no_toc, re.IGNORECASE)
        if len(mentions) < 2:
            unreferenced.append(f"Figure {fnum}")
    for tnum, _ in report.table_captions[:20]:
        mentions = re.findall(rf"\bTable\s+{tnum}\b", body_no_toc, re.IGNORECASE)
        if len(mentions) < 2:
            unreferenced.append(f"Table {tnum}")
    report.unreferenced_visuals = unreferenced[:12]
    if unreferenced:
        flags.append(
            f"Minor polish note: {len(unreferenced)} visual(s) not explicitly named in text ({', '.join(unreferenced[:4])}) — student may refer informally (e.g. 'shown below')."
        )

    # Table-to-Prose Anti-Summary Ratio (BMED Rule 1: only flag truly table-heavy summaries >=55%)
    total_text_chars = max(1, len(body_no_toc))
    report.table_to_text_ratio = min(1.0, doc.table_char_count / total_text_chars)
    report.table_summary_risk = report.table_to_text_ratio >= 0.55 and doc.total_tables >= 2
    if report.table_summary_risk:
        flags.append(
            f"Table-heavy layout (~{int(report.table_to_text_ratio * 100)}% text in tables) — verify narrative depth before applying Table-Summary Ceiling."
        )

    # Corrupted / blacked-out image blocks (BMED Section E)
    report.corrupted_image_issues = doc.corrupted_image_issues
    flags.extend(doc.corrupted_image_issues)

    # Compare embedded images (excluding cover/scanned form pages) against figure captions
    non_scanned_images = max(0, doc.total_images - len(doc.scanned_page_numbers) - 1)
    if non_scanned_images > len(report.figure_captions) + 2:
        report.uncaptioned_images_warning = (
            f"Found ~{non_scanned_images} body images vs {len(report.figure_captions)} Figure captions."
        )
        flags.append(report.uncaptioned_images_warning)

    report.alignment_score = doc.alignment_score
    report.image_sizing_issues = doc.image_sizing_issues
    if doc.alignment_score < 0.40:
        flags.append(
            f"Text formatting/alignment note: ~{int(doc.alignment_score * 100)}% of body paragraphs appear justified."
        )
    if doc.image_sizing_issues:
        flags.append(f"{len(doc.image_sizing_issues)} image sizing/aspect ratio note(s).")

    # Compute balanced deterministic Organisation baseline (out of 15% — light penalties for minor slips)
    org_score = 15.0
    if not fig_ok:
        org_score -= 1.0
    if not tbl_ok:
        org_score -= 0.75
    if report.unreferenced_visuals:
        org_score -= min(1.0, 0.25 * len(report.unreferenced_visuals))
    if report.corrupted_image_issues:
        org_score -= 2.0
    if report.table_summary_risk:
        org_score -= 1.5
    if report.uncaptioned_images_warning:
        org_score -= 1.0
    if doc.alignment_score < 0.40:
        org_score -= 1.5
    elif doc.alignment_score < 0.65:
        org_score -= 0.5
    if doc.image_sizing_issues:
        org_score -= min(1.5, 0.5 * len(doc.image_sizing_issues))
    report.suggested_organisation_score = max(5.0, round(org_score, 2))

    # 3. Mechanical Accuracy Gate: Log-in sheet & Appraisal form (EXEMPT only for pure Online Course reports!)
    has_login, has_appraisal, evidence = _check_attachments(doc)
    mode, has_cert, online_ev = _detect_online_course(doc, has_login, has_appraisal)
    is_online = mode == "online_course"
    report.has_login_sheet = has_login
    report.has_appraisal_form = has_appraisal
    report.internship_mode = mode
    report.is_online_course = is_online
    report.has_completion_certificate = has_cert
    report.online_course_evidence = online_ev
    report.attachment_evidence = evidence + online_ev

    if is_online:
        # Pure online-course reports are exempt from physical log sheets & appraisal forms — no penalty!
        report.attachment_gate_passed = True
        report.form_verification_status = "Exempt (Online Course)"
        report.suggested_mechanical_score = 4.5 if has_cert else 4.0
    else:
        report.attachment_gate_passed = has_login and has_appraisal
        report.form_stamp_detected = doc.form_stamp_detected
        report.form_signature_detected = doc.form_signature_detected
        report.form_verification_evidence = list(doc.form_verification_evidence)
        if not has_login:
            flags.append("CRITICAL: Vacation Training Log Sheet not detected in report.")
        if not has_appraisal:
            flags.append("CRITICAL: Supervisor appraisal form not detected in report.")

        if has_login or has_appraisal:
            if doc.form_stamp_detected and doc.form_signature_detected:
                report.form_verification_status = "Verified (Stamped & Signed)"
            elif doc.form_stamp_detected:
                report.form_verification_status = "Stamp Detected (Verify Signature)"
            elif doc.form_signature_detected:
                report.form_verification_status = "Signature Detected (Verify Stamp)"
            else:
                report.form_verification_status = "Needs Visual Stamp/Signature Check"
                flags.append(
                    "ADVISORY: Attached Log Sheet / Appraisal Form did not show a detectable colored stamp or ink signature — please verify visually."
                )
        else:
            report.form_verification_status = "Missing Forms"

        mech_score = 2.0
        if has_login:
            mech_score += 1.5
        if has_appraisal:
            mech_score += 1.5
        report.suggested_mechanical_score = round(mech_score, 2)

    # 4. Expression & Forensic AI-Generated Document Check
    expr = _check_expression_heuristics(doc.full_text)
    report.word_count = expr["word_count"]
    report.spelling_error_rate = expr["spelling_error_rate"]
    report.sample_misspellings = expr["sample_misspellings"]
    report.ai_cliche_hits = expr["ai_cliche_hits"]
    report.sentence_length_std = expr["sentence_length_std"]

    ai_flagged, forensic_level, forensic_ev = _detect_ai_document_forensics(
        doc=doc,
        student_name=report.student_name,
        cliche_count=len(report.ai_cliche_hits),
        word_count=report.word_count,
    )
    report.ai_generated_flagged = ai_flagged
    report.ai_forensic_evidence = forensic_ev
    report.docx_edit_minutes = doc.docx_edit_minutes
    report.docx_revision_count = doc.docx_revision_count
    report.camera_exif_photo_count = doc.camera_exif_photo_count
    report.camera_exif_dates = list(doc.camera_exif_dates)
    spec_score, _ = _compute_site_specificity(doc)
    report.site_specificity_score = spec_score

    # Escalate suspicion level if forensics detected stronger signals than prose heuristics alone
    rank = {"Low": 0, "Moderate": 1, "High": 2}
    report.ai_suspicion_level = (
        forensic_level if rank[forensic_level] >= rank[expr["ai_suspicion_level"]] else expr["ai_suspicion_level"]
    )
    report.ai_likelihood_pct = compute_ai_likelihood_pct(
        doc=doc,
        ai_forensic_evidence=forensic_ev,
        cliche_count=len(report.ai_cliche_hits),
        sentence_length_std=report.sentence_length_std,
        word_count=report.word_count,
        ai_flagged=ai_flagged,
    )

    verdict, rationale = compute_authenticity_verdict(
        ai_flagged=ai_flagged,
        ai_suspicion_level=report.ai_suspicion_level,
        internship_mode=report.internship_mode,
        has_login_sheet=report.has_login_sheet,
        has_appraisal_form=report.has_appraisal_form,
        form_stamp_detected=report.form_stamp_detected,
        form_signature_detected=report.form_signature_detected,
        has_completion_certificate=report.has_completion_certificate,
        camera_exif_photo_count=report.camera_exif_photo_count,
        site_specificity_score=report.site_specificity_score,
    )
    report.authenticity_verdict = verdict
    report.authenticity_rationale = rationale

    if ai_flagged:
        flags.append(
            "AI-GENERATED DOCUMENT FLAGGED (Penalty Applied): " + "; ".join(forensic_ev[:3])
        )
    elif report.ai_suspicion_level in ("Moderate", "High"):
        flags.append(
            f"AI-generated writing signal: {report.ai_suspicion_level} ({len(report.ai_cliche_hits)} cliché matches)."
        )
    if report.spelling_error_rate > 0.04:
        flags.append(
            f"Elevated spelling error rate ({report.spelling_error_rate * 100:.1f}%)."
        )

    # 5. References (IEEE style + 1:1 matching - 2%)
    ref_info = _check_references(doc.full_text)
    report.has_references_section = ref_info["has_references"]
    report.reference_count = ref_info["ref_count"]
    report.ieee_compliant_count = ref_info["ieee_compliant"]
    report.intext_ieee_citations = ref_info["intext_citations"]
    report.ieee_one_to_one_match = ref_info["one_to_one"]
    report.uncited_ref_nums = ref_info["uncited_refs"]
    report.missing_ref_nums = ref_info["missing_refs"]
    report.suggested_reference_score = ref_info["score"]

    if not report.has_references_section:
        flags.append("References section not found.")
    elif report.reference_count > 0 and report.ieee_compliant_count == 0:
        flags.append("References do not follow IEEE [#] style (Section I requires strict IEEE).")
    elif report.uncited_ref_nums or report.missing_ref_nums:
        parts = []
        if report.uncited_ref_nums:
            parts.append(f"uncited list entry {report.uncited_ref_nums}")
        if report.missing_ref_nums:
            parts.append(f"in-text citation not in list {report.missing_ref_nums}")
        flags.append("Minor IEEE citation slip: " + "; ".join(parts))

    report.flags = flags
    return report


def compute_batch_plagiarism(
    target_id: int,
    target_text: str,
    corpus: list[tuple[int, str, str]],
) -> dict[str, Any]:
    """Compute TF-IDF cosine similarity between target report and all other reports (0 tokens).

    corpus: list of (report_id, filename, compressed_or_clean_text)
    """
    others = [(rid, fname, txt) for rid, fname, txt in corpus if rid != target_id and len(txt.strip()) > 200]
    if not others or len(target_text.strip()) < 200:
        return {"max_similarity": 0.0, "matches": []}

    docs = [target_text] + [txt for _, _, txt in others]
    try:
        vec = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=8000,
            sublinear_tf=True,
        )
        matrix = vec.fit_transform(docs)
        sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    except Exception:
        return {"max_similarity": 0.0, "matches": []}

    matches = []
    for (rid, fname, _), score in zip(others, sims, strict=False):
        pct = round(float(score) * 100.0, 1)
        if pct >= 25.0:
            matches.append({"report_id": rid, "filename": fname, "similarity_pct": pct})

    matches.sort(key=lambda x: x["similarity_pct"], reverse=True)
    max_sim = round(float(max(sims)) * 100.0, 1) if len(sims) else 0.0
    return {"max_similarity": max_sim, "matches": matches[:5]}
