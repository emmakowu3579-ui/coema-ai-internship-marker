"""End-to-end Hybrid Grading Pipeline (Zero-Token Pre-Analysis + Compressed Free-Tier AI)."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from app import database as db
from app.compressor import compress_report
from app.deterministic import (
    DeterministicReport,
    analyze_deterministic,
    compute_ai_likelihood_pct,
    compute_authenticity_verdict,
    compute_batch_plagiarism,
    generate_fallback_viva_questions,
)
from app.extractor import compute_file_hash, extract_document
from app.llm_router import NoProvidersConfiguredError, router
from app.privacy import is_redacted_placeholder

logger = logging.getLogger(__name__)


def _deterministic_only_scores(det: DeterministicReport) -> tuple[dict[str, float], dict[str, str]]:
    """Produce baseline scores when running in 0-token Deterministic-Only mode."""
    expr_det = max(4.0, round(10.0 - det.spelling_error_rate * 80.0 - len(det.ai_cliche_hits) * 0.6, 2))
    if det.ai_generated_flagged:
        expr_det = min(expr_det, 3.5)
    scores = {
        "content_title": det.suggested_title_score,
        "content_intro": 0.0,
        "content_activities": 0.0,
        "content_results": 0.0,
        "organisation": det.suggested_organisation_score,
        "expression": expr_det,
        "mechanical_accuracy": det.suggested_mechanical_score,
        "conclusion": 0.0,
        "reference": det.suggested_reference_score,
    }
    justs = {
        "content_title": "Deterministic check of title phrasing, index no., programme, KNUST, and academic year.",
        "content_intro": "Requires AI evaluation or manual marking (0-token mode).",
        "content_activities": "Requires AI evaluation or manual marking (0-token mode).",
        "content_results": "Requires AI evaluation or manual marking (0-token mode).",
        "organisation": (
            f"Figures: {len(det.figure_captions)} (seq OK={det.figure_sequence_ok}), "
            f"Tables: {len(det.table_captions)} (seq OK={det.table_sequence_ok}), "
            f"Alignment: {int(det.alignment_score * 100)}%."
        ),
        "expression": (
            f"Spelling error rate: {det.spelling_error_rate * 100:.1f}%, "
            f"AI heuristic: {det.ai_suspicion_level}."
        ),
        "mechanical_accuracy": (
            f"Log-in sheet: {'Yes' if det.has_login_sheet else 'MISSING'}, "
            f"Appraisal form: {'Yes' if det.has_appraisal_form else 'MISSING'}."
        ),
        "conclusion": "Requires AI evaluation or manual marking (0-token mode).",
        "reference": (
            f"References: {det.reference_count}, IEEE-compliant: {det.ieee_compliant_count}, "
            f"In-text citations: {det.intext_ieee_citations}."
        ),
    }
    return scores, justs


async def process_single_report(
    file_path: Path,
    use_ai: bool = True,
    force_regrade: bool = False,
) -> dict[str, Any]:
    """Extract, audit deterministically, check batch plagiarism, and optionally grade with free-tier AI."""
    file_hash = compute_file_hash(file_path)
    existing = db.get_report_by_hash(file_hash)

    # Smart SQLite cache: never spend tokens twice on the same unchanged file!
    if existing and not force_regrade:
        if existing["status"] == "graded" or (not use_ai and existing["status"] == "deterministic_only"):
            logger.info("Cache hit for %s (0 tokens spent)", file_path.name)
            return existing

    # Step 1-3: Offload CPU-heavy extraction, OCR, forensics & compression off the async event loop
    doc = await asyncio.to_thread(extract_document, file_path)
    det = await asyncio.to_thread(analyze_deterministic, doc)
    comp = await asyncio.to_thread(compress_report, doc)

    # Save/update preliminary record so we get a report_id for plagiarism comparison
    prelim_payload = {
        "filename": doc.filename,
        "file_path": doc.file_path,
        "file_hash": doc.file_hash,
        "file_type": doc.file_type,
        "page_count": doc.page_count,
        "status": "processing",
        "error_message": "",
        "student_name": det.student_name,
        "index_number": det.index_number,
        "reference_number": det.reference_number,
        "programme": det.programme,
        "company_name": det.company_name,
        "academic_year": det.academic_year,
        "training_period": det.training_period,
        "raw_tokens_est": comp.raw_tokens_est,
        "compressed_tokens_est": comp.compressed_tokens_est,
        "token_savings_pct": comp.token_savings_pct,
        "deterministic_json": json.dumps(det.to_dict()),
        "plagiarism_body": comp.clean_body_for_plagiarism,
        "internship_mode": det.internship_mode,
        "attachment_gate_passed": 1 if det.attachment_gate_passed else 0,
    }
    report_id = db.upsert_report_record(prelim_payload)

    # Step 4: Batch cross-report plagiarism check (0 tokens, offloaded off event loop)
    corpus = db.get_plagiarism_corpus()
    plagiarism = await asyncio.to_thread(compute_batch_plagiarism, report_id, comp.clean_body_for_plagiarism, corpus)
    if plagiarism["max_similarity"] >= 35.0:
        top = plagiarism["matches"][0]
        det.flags.append(
            f"PLAGIARISM ALERT: {top['similarity_pct']}% text similarity with '{top['filename']}'."
        )

    # Step 5: Grade via Free-Tier AI Router OR Deterministic-Only
    runtime_keys = db.get_runtime_settings()
    status = "deterministic_only"
    error_message = ""
    provider_used = "none (0-token)"
    model_used = "deterministic"
    p_tok = c_tok = t_tok = 0
    ai_assess = f"{det.ai_suspicion_level} - Local heuristic pre-check."
    remarks = "Pre-screened with 0 AI tokens. Check the automated audit flags above or run AI grading for mark-allocation guidance."

    scores, justifications = _deterministic_only_scores(det)
    safeguard_caps: dict[str, bool] = {
        "activities_table_summary_cap": det.table_summary_risk,
        "results_rehash_cap": False,
        "swap_test_ai_padding": det.ai_suspicion_level == "High",
        "ai_generated_document": det.ai_generated_flagged,
        "logbook_contradiction_found": False,
    }
    examiner_checklist: dict[str, dict[str, str]] = {}
    viva_questions: list[str] = generate_fallback_viva_questions(doc, det)
    verified_stu = {
        "student_name": det.student_name,
        "index_number": det.index_number,
        "reference_number": det.reference_number,
        "programme": det.programme,
        "company_name": det.company_name,
        "academic_year": det.academic_year,
        "training_period": det.training_period,
    }

    if use_ai:
        try:
            llm_res = await router.grade_report(
                compressed_text=comp.compressed_text,
                det=det,
                plagiarism=plagiarism,
                key_overrides=runtime_keys,
                filename=doc.filename,
            )
            scores = llm_res.scores
            justifications = llm_res.justifications
            safeguard_caps = llm_res.safeguard_caps
            # Guarantee deterministic forensic AI-document flag & Expression penalty are never dropped by LLM
            if det.ai_generated_flagged:
                safeguard_caps["ai_generated_document"] = True
                scores["expression"] = min(scores.get("expression", 4.0), 4.0)
            examiner_checklist = llm_res.examiner_checklist
            if llm_res.viva_questions:
                viva_questions = llm_res.viva_questions
            ai_assess = llm_res.ai_content_assessment
            remarks = llm_res.overall_remarks
            provider_used = llm_res.provider
            model_used = llm_res.model
            p_tok = llm_res.prompt_tokens
            c_tok = llm_res.completion_tokens
            t_tok = llm_res.total_tokens
            status = "graded"
            # Reconcile internship_mode using AI reading comprehension (while respecting detected physical forms)
            if llm_res.internship_mode in ("in_person", "online_course", "hybrid"):
                if llm_res.internship_mode == "online_course" and (det.has_login_sheet or det.has_appraisal_form):
                    det.internship_mode = "hybrid"
                else:
                    det.internship_mode = llm_res.internship_mode
                det.is_online_course = det.internship_mode == "online_course"
                if det.is_online_course:
                    det.attachment_gate_passed = True
                    det.flags = [
                        f for f in det.flags
                        if "log sheet" not in f.lower() and "log-in sheet" not in f.lower() and "appraisal form" not in f.lower()
                    ]
                else:
                    det.attachment_gate_passed = det.has_login_sheet and det.has_appraisal_form

            # Reconcile AI-generation likelihood (%) and 3-tier Authenticity Verdict with LLM signals
            det.ai_likelihood_pct = compute_ai_likelihood_pct(
                doc=doc,
                ai_forensic_evidence=det.ai_forensic_evidence,
                cliche_count=len(det.ai_cliche_hits),
                sentence_length_std=det.sentence_length_std,
                word_count=det.word_count,
                ai_flagged=bool(det.ai_generated_flagged or safeguard_caps.get("ai_generated_document")),
                llm_ai_generated=bool(safeguard_caps.get("ai_generated_document")),
                llm_swap_padding=bool(safeguard_caps.get("swap_test_ai_padding")),
                llm_assessment=ai_assess,
            )
            det.authenticity_verdict, det.authenticity_rationale = compute_authenticity_verdict(
                ai_flagged=bool(det.ai_generated_flagged or safeguard_caps.get("ai_generated_document")),
                ai_suspicion_level=det.ai_suspicion_level,
                internship_mode=det.internship_mode,
                has_login_sheet=det.has_login_sheet,
                has_appraisal_form=det.has_appraisal_form,
                form_stamp_detected=det.form_stamp_detected,
                form_signature_detected=det.form_signature_detected,
                has_completion_certificate=det.has_completion_certificate,
                camera_exif_photo_count=det.camera_exif_photo_count,
                site_specificity_score=det.site_specificity_score,
                logbook_contradiction=bool(safeguard_caps.get("logbook_contradiction_found")),
            )

            # Enrich/verify non-PII details using AI reading while protecting locally extracted student PII
            for k, v in llm_res.student_details.items():
                if not v or is_redacted_placeholder(v):
                    continue
                if k in ("student_name", "index_number", "reference_number"):
                    if verified_stu.get(k) in ("Unknown", "", Path(doc.filename).stem):
                        verified_stu[k] = v
                elif (
                    verified_stu.get(k) in ("Unknown", "", Path(doc.filename).stem)
                    or k in ("company_name", "programme", "training_period")
                ):
                    verified_stu[k] = v
        except NoProvidersConfiguredError as exc:
            error_message = str(exc)
            status = "deterministic_only"
        except Exception as exc:
            logger.exception("AI grading failed for %s", doc.filename)
            error_message = str(exc)
            status = "error"

    # Preserve any existing manual overrides if regrading
    manual_scores = existing["manual_scores"] if existing else {}
    effective = db.compute_effective_scores(scores, manual_scores)
    total_score = round(sum(effective.values()), 2)

    final_payload = {
        "file_hash": doc.file_hash,
        "status": status,
        "error_message": error_message,
        "student_name": verified_stu["student_name"],
        "index_number": verified_stu["index_number"],
        "reference_number": verified_stu["reference_number"],
        "programme": verified_stu["programme"],
        "company_name": verified_stu["company_name"],
        "academic_year": verified_stu["academic_year"],
        "training_period": verified_stu["training_period"],
        "internship_mode": det.internship_mode,
        "attachment_gate_passed": 1 if det.attachment_gate_passed else 0,
        "deterministic_json": json.dumps(det.to_dict()),
        "plagiarism_json": json.dumps(plagiarism),
        "ai_scores_json": json.dumps(scores),
        "justifications_json": json.dumps(justifications),
        "safeguard_caps_json": json.dumps(safeguard_caps),
        "examiner_checklist_json": json.dumps(examiner_checklist),
        "viva_questions_json": json.dumps(viva_questions),
        "ai_content_assessment": ai_assess,
        "overall_remarks": remarks,
        "provider_used": provider_used,
        "model_used": model_used,
        "llm_prompt_tokens": p_tok,
        "llm_completion_tokens": c_tok,
        "llm_total_tokens": t_tok,
        "total_score": total_score,
        "max_plagiarism_pct": plagiarism.get("max_similarity", 0.0),
    }
    db.upsert_report_record(final_payload)
    return db.get_report_by_id(report_id) or {}
