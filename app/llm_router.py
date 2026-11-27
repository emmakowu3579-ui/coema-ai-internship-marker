"""Multi-Provider Free-Tier AI Router (Gemini + Groq + OpenRouter).

Features:
- Single structured JSON evaluation call per report (massive token savings).
- Automatic failover across free-tier providers when hitting HTTP 429 / quota / timeouts.
- Per-provider cooldown tracking so a rate-limited provider is temporarily skipped.
- Tracks exact input/output tokens and which provider/model graded each report.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import RUBRIC, settings
from app.deterministic import DeterministicReport
from app.privacy import redact_pii_for_llm

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are an expert marking assistant advising a university lecturer in the Department of Biomedical Engineering, College of Engineering, KNUST, who is grading Final-Year Biomedical Engineering Internship Reports under the UPDATED BMED High-Rigor C.O.E.MA Marking Scheme (Total = 100 marks).

AUDIENCE, TONE & BALANCED GRADING CALIBRATION (CRITICAL):
- Your reader is the LECTURER deciding what marks to award — NEVER write pointers or feedback addressed to the student (never say "You should..." or "The student should improve...").
- Write like a fair, pragmatic second-marker / moderation colleague: explain WHY you recommend each band/mark, highlight concrete strengths and gaps, and suggest where the lecturer might reasonably raise or lower the mark upon manual inspection.
- BE FAIR AND PROPORTIONATE (DO NOT BE OVERLY PUNITIVE):
  1. Practical Undergraduate Depth: Real internship students often assist technicians, shadow repairs, perform routine maintenance/inventory, or lack deep circuit/calibration test-rig data for every task. Give fair credit for honest, concrete narrative descriptions of actual tasks performed, equipment handled, and practical lessons learned — do NOT heavily penalize simply because deep internal technical mechanisms or formal verification tests were not documented for every single task. Only treat missing mechanisms/verification as a light differentiator between top marks (26–30/30) and solid marks (20–25/30).
  2. Light Penalties for Minor Visual / Formatting / Reference Slips: Minor figure-numbering quirks (which often occur from side-by-side PDF layouts), visuals introduced informally ("as shown below" rather than "Figure X"), or 1–2 uncited IEEE references are MINOR polish slips — deduct only lightly (-0.5 to -1.5 max in Organisation; -0.25 to -0.5 max in References). NEVER call minor caption/sequencing or 1 uncited reference "poor adherence to standards" or drop an otherwise readable report into the low band!
  3. Reserve Hard Ceilings Strictly for Truly Lazy Submissions: Only trigger `activities_table_summary_cap` (<=13.5/30) if the Activities section is genuinely mostly bare 1-line table rows/bullets with almost no prose explanation. Only trigger `results_rehash_cap` (<=7.5/20) if Results & Observations is literally just a copy-pasted task list or 2-3 empty generic sentences with zero real observations, takeaways, or workflow/equipment reflections. If the student provides genuine observations, challenges, or skills tied to real site tasks, grade fairly in the Partial-to-High range (12–17/20) instead of capping!
  4. Proportionate Swap-Test & AI-Generated Document Forensics:
     - Almost every undergraduate report uses 1–2 familiar phrases ("hands-on experience", "bridging theory and practice"); ignore harmless clichés.
     - HOWEVER, when `expression_audit.ai_generated_document_flagged` is TRUE (for example, forensic detection of an AI-template running header repeating the report title and student's full name across pages, scripted non-Word PDF builders like Ghostscript/ReportLab/WeasyPrint paired with heavy em-dash/Markdown artifacts, or obvious whole-document AI generation), you MUST:
       * Set `safeguard_caps.ai_generated_document: true`
       * Mark `examiner_checklist.generic_ai_padding.status = "Fail"` citing the exact forensic evidence
       * Penalize **F. Expression & Academic Integrity** strictly into the Lazy/Flawed band (**<= 4.0 / 10**) and apply a fair deduction in **E. Organisation** if the layout is AI-templated
       * Flag this clearly at the start of the Lecturer Decision Brief so the lecturer can inspect and decide whether further academic integrity penalties apply.
  5. ONLINE COURSE INTERNSHIP EXEMPTION (CRITICAL — DO NOT MISCLASSIFY IN-PERSON PLACEMENTS):
     - Classify `internship_mode` carefully from the cover page and introduction:
       * `"in_person"`: Student worked at a physical host hospital, clinic, company, port authority, or workshop (even if they casually mentioned taking a Cisco/Coursera/MATLAB online tutorial during one week).
       * `"hybrid"`: Student completed BOTH a physical company/hospital placement AND a separate accredited online course/academy.
       * `"online_course"`: The student's ENTIRE internship placement was an approved online course (e.g., Udemy, Coursera, edX, ALX, MathWorks) with NO physical host company/hospital.
     - ONLY `"online_course"` reports are exempt from physical Vacation Training Log Sheets and Supervisor Appraisal Forms. For `"online_course"` reports, NEVER penalize Section G (Mechanical Accuracy) or fail `logbook_appraisal_audit` for lacking log sheets/appraisal forms; instead evaluate Section G on completeness, internal consistency, and Course Certificate of Completion (if attached), and evaluate Activities/Results on modules, hands-on projects, and skills demonstrated.
  6. PRIVACY REDACTION (CRITICAL — DO NOT PENALIZE MASKED IDENTIFIERS):
     - Personal identifiers in the report text may appear masked as `[STUDENT_NAME]`, `[INDEX_NUMBER]`, `[REFERENCE_NUMBER]`, `[EMAIL_REDACTED]`, `[PHONE_REDACTED]`, or `[CLINICAL_ID_REDACTED]` to protect student & patient privacy before external API transmission.
     - NEVER deduct marks in Section A (Title Page) because an identifier appears masked — rely on `title_checks` (verified locally on the original file before redaction).
     - Note `attachment_gate.form_verification_status` (local stamp & signature check) as advisory information for the lecturer in `logbook_appraisal_audit`, never auto-failing solely when a B&W scan needs visual confirmation.

4 ANTI-SUMMARY & INTEGRITY SAFEGUARDS (APPLY PROPORTIONATELY):
1. TABLE-SUMMARY CEILING: Tables may support prose, but must not replace narrative entirely. ONLY if Activities is overwhelmingly bare table rows / 1-line diary dumps with almost no narrative prose -> set `activities_table_summary_cap: true` (<=13.5/30). ONLY if Results & Observations contains no genuine site observations/takeaways and merely repeats a bare list -> set `results_rehash_cap: true` (<=7.5/20).
2. GENERIC-SENTENCE ('SWAP') TEST: Flag only when substantial parts of the report could fit any company with zero concrete host/equipment detail — ignore 1–2 harmless introductory clichés.
3. LOGBOOK-TO-REPORT EXPANSION: Reward reports that expand upon log sheets with clear descriptions of work done, troubleshooting/workflow context, safety awareness, and practical skills gained.
4. CONTRADICTION & AI-HALLUCINATION AUDIT: Cross-check dates, week counts, and major claims against the attached scanned log sheet OCR excerpt and flag clear contradictions for the lecturer to inspect.

SECTION-BY-SECTION BMED MARKING BANDS (100 MARKS — BALANCED CALIBRATION):
A. content_title (max 5):
   - 4.0–5.0 (High Rigor): Clear title identifying host facility/context; student name, index no., programme, college, year/dates present; clean layout.
   - 2.5–3.5 (Partial): Core details present with minor omissions or formatting flaws.
   - 0.0–2.0 (Lazy/Flawed): Missing key identifiers (index no., programme, or year) or very sloppy cover.
B. content_intro (max 10):
   - 8.0–10.0 (High Rigor): States KNUST CoE training purpose; grounds host hospital/workshop/medtech firm/lab in real operational context; clear BMED objectives aligned with body.
   - 5.0–7.5 (Partial): Reasonable purpose and background, though objectives are somewhat general.
   - 0.0–4.5 (Lazy/Flawed): Pure generic AI boilerplate with no host context or completely disconnected objectives.
C. content_activities (max 30) [HARD CEILING <= 13.5 ONLY IF TRULY BARE TABLE/ONE-LINE DUMP]:
   - 24.0–30.0 (High Rigor): Rich weekly narrative showing clear personal hands-on work, practical steps taken, equipment/workflows handled, safety awareness, and skills learned (bonus for technical mechanisms & testing/verification details).
   - 16.0–23.5 (Partial): Credible coverage of practical weekly tasks and skills gained, even if technical mechanisms/verification steps are light or some weeks are brief.
   - 0.0–13.5 (Lazy/Flawed): Truly minimal bare table rows or 1-sentence diary lines ("Checked monitor", "Fixed printer") with almost no explanation, or contradicts log sheets.
D. content_results (max 20) [HARD CEILING <= 7.5 ONLY IF EMPTY REHASH WITH NO REAL OBSERVATIONS]:
   - 16.0–20.0 (High Rigor): Insightful synthesis of site outcomes, equipment/fault observations, workflow/resource realities, or practical engineering takeaways with clear reflection.
   - 10.0–15.5 (Partial): Valid, concrete site observations, challenges, or skills/outcomes grounded in the internship, even if somewhat descriptive rather than deeply quantitative.
   - 0.0–7.5 (Lazy/Flawed): Literally rehashes a bare activity table or offers only 2–3 vague empty claims with no site-grounded observations.
E. organisation (max 15) [LIGHT PENALTIES FOR MINOR CAPTION/SEQUENCE/UNREFERENCED SLIPS]:
   - 12.0–15.0 (High Rigor): Clean, readable hierarchy, legible visuals, generally sequential captions and consistent alignment. (Minor side-by-side numbering quirks or 1–3 informally introduced figures should still allow 11.5–13.5/15!).
   - 8.0–11.5 (Partial): Readable layout with several formatting, alignment, or caption inconsistencies, or moderate over-reliance on tables.
   - 0.0–7.5 (Lazy/Flawed): Severely disorganized, corrupted/blacked-out blocks throughout, missing most captions, or broken readability.
F. expression (max 10):
   - 8.0–10.0 (High Rigor): Clear, formal engineering prose with authentic site-grounded voice and minimal grammar/spelling issues.
   - 5.5–7.5 (Partial): Understandable prose with occasional grammar/terminology slips or light formulaic phrasing.
   - 0.0–5.0 (Lazy/Flawed): Heavy language errors obscuring meaning, strong plagiarism, or pervasive unedited AI fluff.
G. mechanical_accuracy (max 5) [PRE-MARKING GATE — EXEMPT IF ONLINE COURSE]:
   - 4.0–5.0 (High Rigor): Mandatory log sheets and appraisal form attached (OR Online Course report — exempt from log sheet/appraisal; certificate of completion is a plus); solid consistency across dates, weeks/modules, TOC, and report body.
   - 2.5–3.5 (Partial): Core attachments present (or online course) with minor date, week-count, or TOC slips.
   - 0.0–2.0 (Lazy/Flawed): On-site placement missing mandatory log sheets or appraisal form, or major internal contradictions.
H. conclusion (max 3):
   - 2.5–3.0 (High Rigor): Coherent conclusion grounded in the internship experience and realistic takeaways.
   - 1.5–2.0 (Partial): Adequate summary of experience, slightly brief or general.
   - 0.0–1.0 (Lazy/Flawed): Missing or completely disconnected.
I. reference (max 2) [LIGHT PENALTY FOR 1–2 UNCITED ENTRIES]:
   - 1.5–2.0 (High Rigor): IEEE numbered citations ([#]) and properly formatted IEEE reference list (give 1.5–1.75 if format is good with only 1–2 minor uncited/punctuation slips; 2.0 for clean 1:1 match).
   - 0.75–1.25 (Partial): Attempts IEEE style with notable formatting or matching gaps, or uses a consistent alternate style.
   - 0.0–0.5 (Lazy/Flawed): No references where external facts are clearly cited, or fabricated sources.

INSTRUCTIONS:
- Return ONLY a valid JSON object matching the exact schema below. Do not include markdown fences or extra text.
- Enforce the Hard Anti-Summary Ceilings strictly when triggered, and set the corresponding boolean flags in `safeguard_caps`.
- Complete the 5-point Examiner Rapid Audit Checklist honestly with status ("Pass", "Caution", or "Fail") and a sharp 1-sentence cue for the lecturer.

REQUIRED JSON SCHEMA:
{
  "student_details": {
    "student_name": "<full name from title page, or Unknown>",
    "index_number": "<index number from title page, or Unknown>",
    "reference_number": "<reference number if present, or Unknown>",
    "programme": "<degree programme e.g. BSc. Biomedical Engineering, or Unknown>",
    "company_name": "<host hospital/facility/company name, or Online Course platform>",
    "academic_year": "<academic year e.g. 2025/2026, or Unknown>",
    "training_period": "<training dates/period e.g. 14th Sept - 9th Oct 2026, or Unknown>"
  },
  "internship_mode": "<in_person|online_course|hybrid>",
  "safeguard_caps": {
    "activities_table_summary_cap": <true|false>,
    "results_rehash_cap": <true|false>,
    "swap_test_ai_padding": <true|false>,
    "ai_generated_document": <true|false>,
    "logbook_contradiction_found": <true|false>
  },
  "examiner_checklist": {
    "narrative_vs_table": {"status": "<Pass|Caution|Fail>", "note": "<1 sentence for lecturer>"},
    "mechanism_verification": {"status": "<Pass|Caution|Fail>", "note": "<1 sentence for lecturer>"},
    "generic_ai_padding": {"status": "<Pass|Caution|Fail>", "note": "<1 sentence for lecturer>"},
    "logbook_appraisal_audit": {"status": "<Pass|Caution|Fail>", "note": "<1 sentence for lecturer>"},
    "visual_ieee_citation": {"status": "<Pass|Caution|Fail>", "note": "<1 sentence for lecturer>"}
  },
  "scores": {
    "content_title": <number 0..5>,
    "content_intro": <number 0..10>,
    "content_activities": <number 0..30>,
    "content_results": <number 0..20>,
    "organisation": <number 0..15>,
    "expression": <number 0..10>,
    "mechanical_accuracy": <number 0..5>,
    "conclusion": <number 0..3>,
    "reference": <number 0..2>
  },
  "justifications": {
    "content_title": "<lecturer rationale & adjustment cue>",
    "content_intro": "<lecturer rationale & adjustment cue>",
    "content_activities": "<lecturer rationale & adjustment cue>",
    "content_results": "<lecturer rationale & adjustment cue>",
    "organisation": "<lecturer rationale & adjustment cue>",
    "expression": "<lecturer rationale & adjustment cue>",
    "mechanical_accuracy": "<lecturer rationale & adjustment cue>",
    "conclusion": "<lecturer rationale & adjustment cue>",
    "reference": "<lecturer rationale & adjustment cue>"
  },
  "ai_content_assessment": "<Low|Moderate|High> - <1 sentence cue for lecturer>",
  "overall_remarks": "<2-4 sentence Lecturer Decision Brief summarizing calibre, any safeguard ceiling triggered, and specific moderation checks for mark allocation>",
  "viva_questions": [
    "<Specific 1-sentence oral verification question referencing a concrete device, fault, lab, or figure from this report>",
    "<Specific 1-sentence oral verification question checking hands-on procedure/tools used at the host facility/course>",
    "<Specific 1-sentence oral verification question testing understanding of a key result, observation, or verification step>"
  ]
}
"""


@dataclass
class LLMGradeResult:
    student_details: dict[str, str]
    internship_mode: str
    safeguard_caps: dict[str, bool]
    examiner_checklist: dict[str, dict[str, str]]
    scores: dict[str, float]
    justifications: dict[str, str]
    ai_content_assessment: str
    overall_remarks: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    viva_questions: list[str] | None = None


class FreeTierAIRouter:
    """Routes grading requests across Gemini, Groq, and OpenRouter free tiers."""

    def __init__(self) -> None:
        # Maps provider -> unix timestamp until which it should be skipped (rate limit cooldown)
        self._cooldowns: dict[str, float] = {}
        self._last_call_ts: float = 0.0

    def get_runtime_keys(self, overrides: dict[str, str] | None = None) -> dict[str, dict[str, str]]:
        ov = overrides or {}
        return {
            "gemini": {
                "api_key": (ov.get("gemini_api_key") or settings.gemini_api_key or "").strip(),
                "model": (ov.get("gemini_model") or settings.gemini_model or "gemini-3.5-flash-lite").strip(),
            },
            "groq": {
                "api_key": (ov.get("groq_api_key") or settings.groq_api_key or "").strip(),
                "model": (ov.get("groq_model") or settings.groq_model or "llama-3.3-70b-versatile").strip(),
            },
            "openrouter": {
                "api_key": (ov.get("openrouter_api_key") or settings.openrouter_api_key or "").strip(),
                "model": (ov.get("openrouter_model") or settings.openrouter_model or "openrouter/free").strip(),
            },
        }

    def available_providers(self, overrides: dict[str, str] | None = None) -> list[str]:
        keys = self.get_runtime_keys(overrides)
        order = settings.ordered_providers
        return [p for p in order if p in keys and bool(keys[p]["api_key"])]

    def _build_user_prompt(
        self,
        compressed_text: str,
        det: DeterministicReport,
        plagiarism: dict[str, Any],
        filename: str = "",
    ) -> str:
        redact = settings.pii_redaction_enabled

        def _mask(val: str) -> str:
            if not redact:
                return val
            return redact_pii_for_llm(
                val,
                student_name=det.student_name,
                index_number=det.index_number,
                reference_number=det.reference_number,
                filename=filename,
            )

        safe_compressed = _mask(compressed_text)
        safe_forensic_ev = [_mask(ev) for ev in det.ai_forensic_evidence]
        safe_attach_ev = [_mask(ev) for ev in det.attachment_evidence]

        student_summary: dict[str, Any] = {
            "programme": det.programme,
            "company": det.company_name,
            "academic_year": det.academic_year,
            "training_period": det.training_period,
        }
        if redact:
            student_summary["pii_redacted_for_privacy"] = True
            student_summary["has_student_name"] = bool(det.title_checks.get("student_name"))
            student_summary["has_index_number"] = bool(det.title_checks.get("index_number"))
            student_summary["has_reference_number"] = bool(det.reference_number and det.reference_number != "Unknown")
        else:
            student_summary["name"] = det.student_name
            student_summary["index_number"] = det.index_number
            student_summary["reference_number"] = det.reference_number

        audit_summary = {
            "student": student_summary,
            "title_checks": det.title_checks,
            "anti_summary_audit": {
                "table_to_text_ratio_pct": round(det.table_to_text_ratio * 100, 1),
                "table_summary_risk": det.table_summary_risk,
            },
            "organisation_audit": {
                "figure_captions": len(det.figure_captions),
                "table_captions": len(det.table_captions),
                "figure_sequence_ok": det.figure_sequence_ok,
                "table_sequence_ok": det.table_sequence_ok,
                "sequence_issues": det.sequence_issues,
                "unreferenced_visuals": det.unreferenced_visuals,
                "uncaptioned_images_warning": det.uncaptioned_images_warning,
                "corrupted_image_issues": det.corrupted_image_issues,
                "justified_alignment_ratio": det.alignment_score,
                "image_sizing_issues": det.image_sizing_issues,
            },
            "attachment_gate": {
                "pre_detected_internship_mode": det.internship_mode,
                "is_online_course_exempt": det.is_online_course,
                "has_completion_certificate": det.has_completion_certificate,
                "has_vacation_training_log_sheet": det.has_login_sheet,
                "has_appraisal_form": det.has_appraisal_form,
                "form_stamp_detected": det.form_stamp_detected,
                "form_signature_detected": det.form_signature_detected,
                "form_verification_status": det.form_verification_status,
                "gate_passed": det.attachment_gate_passed,
                "ocr_evidence": safe_attach_ev,
            },
            "expression_audit": {
                "word_count": det.word_count,
                "spelling_error_rate_pct": round(det.spelling_error_rate * 100, 2),
                "swap_test_and_ai_cliche_hits": det.ai_cliche_hits,
                "ai_suspicion_heuristic": det.ai_suspicion_level,
                "ai_generated_document_flagged": det.ai_generated_flagged,
                "ai_forensic_evidence": safe_forensic_ev,
                "authenticity_verdict_precheck": det.authenticity_verdict,
                "site_specificity_score_out_of_10": det.site_specificity_score,
                "camera_exif_photo_count": det.camera_exif_photo_count,
                "docx_edit_minutes": det.docx_edit_minutes,
                "docx_revision_count": det.docx_revision_count,
                "batch_max_plagiarism_similarity_pct": plagiarism.get("max_similarity", 0.0),
            },
            "reference_audit": {
                "has_references_section": det.has_references_section,
                "reference_count": det.reference_count,
                "ieee_compliant_count": det.ieee_compliant_count,
                "intext_ieee_citations": det.intext_ieee_citations,
                "ieee_one_to_one_match": det.ieee_one_to_one_match,
                "uncited_ref_nums": det.uncited_ref_nums,
                "missing_ref_nums": det.missing_ref_nums,
            },
        }
        return (
            "AUTOMATED DETERMINISTIC AUDIT (verified directly on the original file):\n"
            f"{json.dumps(audit_summary, indent=2)}\n\n"
            "COMPRESSED STUDENT REPORT CONTENT:\n"
            f"{safe_compressed}\n\n"
            "Advise the lecturer on mark allocation using the KNUST C.O.E.MA rubric and return ONLY the JSON object."
        )

    @staticmethod
    def _parse_json_response(raw_text: str) -> dict[str, Any]:
        txt = raw_text.strip()
        if txt.startswith("```"):
            txt = re.sub(r"^```(?:json)?\s*", "", txt)
            txt = re.sub(r"\s*```$", "", txt)

        def _try_load(candidate: str) -> dict[str, Any] | None:
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                # Repair common LLM JSON glitches: trailing commas before } or ], stray control chars
                repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
                repaired = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", repaired)
                try:
                    return json.loads(repaired)
                except json.JSONDecodeError:
                    return None

        parsed = _try_load(txt)
        if parsed is not None:
            return parsed
        m = re.search(r"\{[\s\S]*\}", txt)
        if m:
            parsed = _try_load(m.group(0))
            if parsed is not None:
                return parsed
        return json.loads(txt)  # Raise original JSONDecodeError with details

    @staticmethod
    def _validate_and_clamp(
        parsed: dict[str, Any]
    ) -> tuple[dict[str, str], str, dict[str, bool], dict[str, dict[str, str]], dict[str, float], dict[str, str], str, str]:
        raw_stu = parsed.get("student_details", {}) or {}
        student_details: dict[str, str] = {}
        for k in (
            "student_name",
            "index_number",
            "reference_number",
            "programme",
            "company_name",
            "academic_year",
            "training_period",
        ):
            val = str(raw_stu.get(k, "") or "").strip()
            if val and val.lower() not in ("unknown", "n/a", "none", "null", "-"):
                student_details[k] = val

        raw_mode = str(parsed.get("internship_mode", "") or "").strip().lower()
        internship_mode = raw_mode if raw_mode in ("in_person", "online_course", "hybrid") else ""

        raw_caps = parsed.get("safeguard_caps", {}) or {}
        safeguard_caps = {
            "activities_table_summary_cap": bool(raw_caps.get("activities_table_summary_cap", False)),
            "results_rehash_cap": bool(raw_caps.get("results_rehash_cap", False)),
            "swap_test_ai_padding": bool(raw_caps.get("swap_test_ai_padding", False)),
            "ai_generated_document": bool(raw_caps.get("ai_generated_document", False)),
            "logbook_contradiction_found": bool(raw_caps.get("logbook_contradiction_found", False)),
        }

        raw_chk = parsed.get("examiner_checklist", {}) or {}
        examiner_checklist: dict[str, dict[str, str]] = {}
        for ck in (
            "narrative_vs_table",
            "mechanism_verification",
            "generic_ai_padding",
            "logbook_appraisal_audit",
            "visual_ieee_citation",
        ):
            item = raw_chk.get(ck) or {}
            if isinstance(item, dict):
                st = str(item.get("status", "Caution")).strip().title()
                if st not in ("Pass", "Caution", "Fail"):
                    st = "Caution"
                examiner_checklist[ck] = {"status": st, "note": str(item.get("note", "")).strip()}

        raw_scores = parsed.get("scores", {})
        raw_justs = parsed.get("justifications", {})
        scores: dict[str, float] = {}
        justifications: dict[str, str] = {}

        for key, meta in RUBRIC.items():
            max_m = meta["max_marks"]
            try:
                val = float(raw_scores.get(key, 0.0))
            except (TypeError, ValueError):
                val = 0.0
            # Programmatically enforce BMED Hard Ceilings & AI-Generated Document Penalty when flagged
            if key == "content_activities" and safeguard_caps["activities_table_summary_cap"]:
                val = min(val, 13.5)
            if key == "content_results" and safeguard_caps["results_rehash_cap"]:
                val = min(val, 7.5)
            if key == "expression" and safeguard_caps["ai_generated_document"]:
                val = min(val, 4.0)
            scores[key] = round(max(0.0, min(max_m, val)), 2)
            justifications[key] = str(raw_justs.get(key, "Evaluated under BMED marking scheme.")).strip()

        ai_assess = str(parsed.get("ai_content_assessment", "Low - No strong indicators.")).strip()
        remarks = str(parsed.get("overall_remarks", "")).strip()
        return student_details, internship_mode, safeguard_caps, examiner_checklist, scores, justifications, ai_assess, remarks

    @staticmethod
    def _extract_viva_questions(parsed: dict[str, Any]) -> list[str]:
        raw_vq = parsed.get("viva_questions")
        if not isinstance(raw_vq, list):
            return []
        cleaned = [str(q).strip() for q in raw_vq if str(q).strip()]
        return cleaned[:3]

    GEMINI_RESPONSE_SCHEMA: dict[str, Any] = {
        "type": "OBJECT",
        "properties": {
            "student_details": {
                "type": "OBJECT",
                "properties": {
                    "student_name": {"type": "STRING"},
                    "index_number": {"type": "STRING"},
                    "reference_number": {"type": "STRING"},
                    "programme": {"type": "STRING"},
                    "company_name": {"type": "STRING"},
                    "academic_year": {"type": "STRING"},
                    "training_period": {"type": "STRING"},
                },
            },
            "internship_mode": {"type": "STRING", "enum": ["in_person", "online_course", "hybrid"]},
            "safeguard_caps": {
                "type": "OBJECT",
                "properties": {
                    "activities_table_summary_cap": {"type": "BOOLEAN"},
                    "results_rehash_cap": {"type": "BOOLEAN"},
                    "swap_test_ai_padding": {"type": "BOOLEAN"},
                    "ai_generated_document": {"type": "BOOLEAN"},
                    "logbook_contradiction_found": {"type": "BOOLEAN"},
                },
            },
            "examiner_checklist": {
                "type": "OBJECT",
                "properties": {
                    k: {
                        "type": "OBJECT",
                        "properties": {
                            "status": {"type": "STRING", "enum": ["Pass", "Caution", "Fail"]},
                            "note": {"type": "STRING"},
                        },
                        "required": ["status", "note"],
                    }
                    for k in (
                        "narrative_vs_table",
                        "mechanism_verification",
                        "generic_ai_padding",
                        "logbook_appraisal_audit",
                        "visual_ieee_citation",
                    )
                },
            },
            "scores": {
                "type": "OBJECT",
                "properties": {k: {"type": "NUMBER"} for k in RUBRIC.keys()},
                "required": list(RUBRIC.keys()),
            },
            "justifications": {
                "type": "OBJECT",
                "properties": {k: {"type": "STRING"} for k in RUBRIC.keys()},
                "required": list(RUBRIC.keys()),
            },
            "ai_content_assessment": {"type": "STRING"},
            "overall_remarks": {"type": "STRING"},
            "viva_questions": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["scores", "justifications", "overall_remarks"],
    }

    GEMINI_FALLBACK_MODELS = [
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
        "gemini-flash-latest",
    ]

    async def _call_gemini(
        self, client: httpx.AsyncClient, api_key: str, model: str, user_prompt: str
    ) -> tuple[str, str, int, int]:
        candidates = []
        for m in [model] + self.GEMINI_FALLBACK_MODELS:
            if m and m not in candidates:
                candidates.append(m)

        payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
                "responseSchema": self.GEMINI_RESPONSE_SCHEMA,
            },
        }
        last_exc: Exception | None = None
        for idx, cand_model in enumerate(candidates):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand_model}:generateContent"
            # Up to 2 attempts per model for transient network hiccups (ReadError / RemoteProtocolError / Timeout)
            for attempt in range(2):
                try:
                    resp = await client.post(url, params={"key": api_key}, json=payload, timeout=50.0)
                except httpx.RequestError as req_err:
                    err_label = f"{type(req_err).__name__}: {req_err}".strip(": ")
                    logger.warning(
                        "Gemini %s network error (attempt %d/2): %s", cand_model, attempt + 1, err_label
                    )
                    last_exc = RuntimeError(f"{cand_model} network error ({err_label})")
                    if attempt == 0:
                        await asyncio.sleep(1.8)
                        continue
                    break

                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", "60"))
                    last_exc = RateLimitError("gemini", retry_after, f"{cand_model}: {resp.text[:200]}")
                    if idx < len(candidates) - 1:
                        logger.warning("Gemini %s rate-limited (429), trying fallback %s...", cand_model, candidates[idx + 1])
                        break
                    raise last_exc
                if resp.status_code in (404, 503, 500, 502, 504):
                    logger.warning("Gemini %s returned HTTP %s (attempt %d/2)", cand_model, resp.status_code, attempt + 1)
                    last_exc = httpx.HTTPStatusError(
                        f"HTTP {resp.status_code} on {cand_model}: {resp.text[:220]}",
                        request=resp.request,
                        response=resp,
                    )
                    if resp.status_code >= 500 and attempt == 0:
                        await asyncio.sleep(1.5)
                        continue
                    break
                if resp.status_code == 400 and "responseSchema" in payload["generationConfig"]:
                    # Fallback if a specific model rejects strict responseSchema
                    payload = dict(payload)
                    payload["generationConfig"] = {"temperature": 0.2, "responseMimeType": "application/json"}
                    continue
                resp.raise_for_status()
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                usage = data.get("usageMetadata", {})
                p_tok = int(usage.get("promptTokenCount", 0))
                c_tok = int(usage.get("candidatesTokenCount", 0))
                return text, cand_model, p_tok, c_tok

        if last_exc:
            raise last_exc
        raise RuntimeError("No Gemini model succeeded.")

    async def _call_openai_compat(
        self,
        client: httpx.AsyncClient,
        provider: str,
        base_url: str,
        api_key: str,
        model: str,
        user_prompt: str,
    ) -> tuple[str, int, int]:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if provider == "openrouter":
            headers["HTTP-Referer"] = "http://localhost:8000"
            headers["X-Title"] = "COEMA-AI Internship Report Marker"

        payload: dict[str, Any] = {
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        # Groq supports response_format reliably; OpenRouter free models vary so only force for Groq
        if provider == "groq":
            payload["response_format"] = {"type": "json_object"}

        resp = await client.post(base_url, headers=headers, json=payload, timeout=90.0)
        if resp.status_code == 429:
            retry_after = float(resp.headers.get("Retry-After", "60"))
            raise RateLimitError(provider, retry_after, resp.text[:300])
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))
        return text, p_tok, c_tok

    async def grade_report(
        self,
        compressed_text: str,
        det: DeterministicReport,
        plagiarism: dict[str, Any],
        key_overrides: dict[str, str] | None = None,
        filename: str = "",
    ) -> LLMGradeResult:
        """Evaluate report using the first healthy configured free-tier AI provider."""
        providers = self.available_providers(key_overrides)
        if not providers:
            raise NoProvidersConfiguredError(
                "No AI API keys configured. Add a free Gemini, Groq, or OpenRouter key in Settings or .env."
            )

        # Gentle RPM pacing for free tiers
        elapsed = time.time() - self._last_call_ts
        if elapsed < settings.rate_limit_delay_seconds:
            await asyncio.sleep(settings.rate_limit_delay_seconds - elapsed)

        keys = self.get_runtime_keys(key_overrides)
        user_prompt = self._build_user_prompt(compressed_text, det, plagiarism, filename=filename)
        now = time.time()

        # Sort providers so non-cooled-down providers come first
        ordered = sorted(providers, key=lambda p: (self._cooldowns.get(p, 0) > now, providers.index(p)))
        errors: list[str] = []

        async with httpx.AsyncClient() as client:
            for prov in ordered:
                cfg = keys[prov]
                api_key = cfg["api_key"]
                model = cfg["model"]
                try:
                    logger.info("Grading report with provider=%s model=%s", prov, model)
                    self._last_call_ts = time.time()
                    used_model = model
                    if prov == "gemini":
                        raw_text, used_model, p_tok, c_tok = await self._call_gemini(client, api_key, model, user_prompt)
                    elif prov == "groq":
                        raw_text, p_tok, c_tok = await self._call_openai_compat(
                            client,
                            "groq",
                            "https://api.groq.com/openai/v1/chat/completions",
                            api_key,
                            model,
                            user_prompt,
                        )
                    elif prov == "openrouter":
                        raw_text, p_tok, c_tok = await self._call_openai_compat(
                            client,
                            "openrouter",
                            "https://openrouter.ai/api/v1/chat/completions",
                            api_key,
                            model,
                            user_prompt,
                        )
                    else:
                        continue

                    parsed = self._parse_json_response(raw_text)
                    stu_details, ai_mode, caps, chk, scores, justifications, ai_assess, remarks = self._validate_and_clamp(parsed)
                    viva_qs = self._extract_viva_questions(parsed)
                    return LLMGradeResult(
                        student_details=stu_details,
                        internship_mode=ai_mode,
                        safeguard_caps=caps,
                        examiner_checklist=chk,
                        scores=scores,
                        justifications=justifications,
                        ai_content_assessment=ai_assess,
                        overall_remarks=remarks,
                        provider=prov,
                        model=used_model,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        total_tokens=p_tok + c_tok,
                        viva_questions=viva_qs,
                    )
                except RateLimitError as rle:
                    self._cooldowns[prov] = time.time() + min(120.0, max(15.0, rle.retry_after))
                    msg = f"{prov} rate-limited (429), cooling down {int(rle.retry_after)}s -> failing over."
                    logger.warning(msg)
                    errors.append(msg)
                except Exception as exc:
                    detail = str(exc).strip() or type(exc).__name__
                    msg = f"{prov} ({model}) failed: {detail}"
                    logger.warning(msg)
                    errors.append(msg)

        raise RuntimeError("All configured free-tier AI providers failed:\n" + "\n".join(errors))

    async def test_providers(self, key_overrides: dict[str, str] | None = None) -> list[dict[str, Any]]:
        """Send a tiny ping (~10 tokens) to each configured provider to verify connectivity."""
        providers = self.available_providers(key_overrides)
        keys = self.get_runtime_keys(key_overrides)
        results: list[dict[str, Any]] = []
        ping = 'Reply with JSON: {"ok": true}'

        async with httpx.AsyncClient() as client:
            for prov in providers:
                cfg = keys[prov]
                api_key, model = cfg["api_key"], cfg["model"]
                t0 = time.time()
                try:
                    used_model = model
                    if prov == "gemini":
                        cands = []
                        for cm in [model] + self.GEMINI_FALLBACK_MODELS:
                            if cm and cm not in cands:
                                cands.append(cm)
                        ok_resp = None
                        last_err: Exception | None = None
                        for cm in cands:
                            url = f"https://generativelanguage.googleapis.com/v1beta/models/{cm}:generateContent"
                            try:
                                resp = await client.post(
                                    url,
                                    params={"key": api_key},
                                    json={"contents": [{"role": "user", "parts": [{"text": ping}]}]},
                                    timeout=12.0,
                                )
                            except httpx.TimeoutException:
                                last_err = RuntimeError(f"Timeout contacting {cm}")
                                continue
                            if resp.status_code in (404, 503, 500):
                                last_err = httpx.HTTPStatusError(
                                    f"HTTP {resp.status_code}", request=resp.request, response=resp
                                )
                                continue
                            resp.raise_for_status()
                            used_model = cm
                            ok_resp = resp
                            break
                        if ok_resp is None and last_err is not None:
                            raise last_err
                    elif prov == "groq":
                        resp = await client.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            headers={"Authorization": f"Bearer {api_key}"},
                            json={"model": model, "messages": [{"role": "user", "content": ping}], "max_tokens": 16},
                            timeout=20.0,
                        )
                        resp.raise_for_status()
                    elif prov == "openrouter":
                        resp = await client.post(
                            "https://openrouter.ai/api/v1/chat/completions",
                            headers={
                                "Authorization": f"Bearer {api_key}",
                                "HTTP-Referer": "http://localhost:8000",
                                "X-Title": "COEMA-AI",
                            },
                            json={"model": model, "messages": [{"role": "user", "content": ping}], "max_tokens": 16},
                            timeout=20.0,
                        )
                        resp.raise_for_status()
                    ms = int((time.time() - t0) * 1000)
                    detail = (
                        f"Connected & Ready (auto-fallback from {model})"
                        if used_model != model
                        else "Connected & Ready"
                    )
                    results.append({"provider": prov, "model": used_model, "ok": True, "latency_ms": ms, "detail": detail})
                except httpx.HTTPStatusError as exc:
                    ms = int((time.time() - t0) * 1000)
                    msg = exc.response.text[:220] if exc.response is not None else str(exc)
                    results.append({"provider": prov, "model": model, "ok": False, "latency_ms": ms, "detail": f"HTTP {exc.response.status_code}: {msg}"})
                except Exception as exc:
                    ms = int((time.time() - t0) * 1000)
                    msg = str(exc) or type(exc).__name__
                    results.append({"provider": prov, "model": model, "ok": False, "latency_ms": ms, "detail": msg})
        return results


class RateLimitError(Exception):
    def __init__(self, provider: str, retry_after: float, detail: str = "") -> None:
        super().__init__(f"{provider} rate limit: {detail}")
        self.provider = provider
        self.retry_after = retry_after


class NoProvidersConfiguredError(Exception):
    pass


router = FreeTierAIRouter()
