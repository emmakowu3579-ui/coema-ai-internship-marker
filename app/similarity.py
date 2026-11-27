"""Turnitin-Style Passage Similarity Detector (Zero AI Tokens).

Compares a target report page-by-page against all other reports in the database to locate
exact and near-exact overlapping sentences/passages, filters out standard KNUST boilerplate,
and assigns color-coded source labels for visual highlighting on PDFs and Clean Text view.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import fitz

from app.extractor import ExtractedDocument, PageData, extract_document

# Distinct, aesthetic Turnitin-style highlight colors (hex + normalized RGB for PyMuPDF)
SOURCE_PALETTE: list[dict[str, Any]] = [
    {"hex": "#F43F5E", "bg": "rgba(244, 63, 94, 0.24)", "border": "rgba(244, 63, 94, 0.65)", "rgb": (0.957, 0.247, 0.369)},  # Rose
    {"hex": "#F59E0B", "bg": "rgba(245, 158, 11, 0.26)", "border": "rgba(245, 158, 11, 0.70)", "rgb": (0.961, 0.620, 0.043)},  # Amber
    {"hex": "#8B5CF6", "bg": "rgba(139, 92, 246, 0.23)", "border": "rgba(139, 92, 246, 0.65)", "rgb": (0.545, 0.361, 0.965)},  # Violet
    {"hex": "#0EA5E9", "bg": "rgba(14, 165, 233, 0.23)", "border": "rgba(14, 165, 233, 0.65)", "rgb": (0.055, 0.647, 0.914)},  # Sky
    {"hex": "#EC4899", "bg": "rgba(236, 72, 153, 0.23)", "border": "rgba(236, 72, 153, 0.65)", "rgb": (0.925, 0.282, 0.600)},  # Pink
]

# Standard KNUST institutional/form phrases that should NEVER be flagged as plagiarism
BOILERPLATE_PHRASES = (
    "kwame nkrumah university of science and technology",
    "college of engineering",
    "office of the provost",
    "university post office",
    "vacation industrial training",
    "vacation training log sheet",
    "vacation training report",
    "table of contents",
    "list of figures",
    "list of tables",
    "partial fulfillment of the requirements",
    "partial fulfilment of the requirements",
    "award of bachelor of science",
    "department of biomedical engineering",
    "department of computer engineering",
    "department of electrical",
    "department of mechanical",
    "department of civil",
    "provost.coe@knust.edu.gh",
    "activities undertaken",
    "name of supervisor",
    "academic year",
    "kumasi ghana",
    "all rights reserved",
)

# Lightweight in-memory cache keyed by (target_id, corpus_hash)
_SIM_CACHE: dict[tuple[int, str], dict[str, Any]] = {}


def _normalize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _is_boilerplate(sentence: str) -> bool:
    low = re.sub(r"\s+", " ", sentence.lower()).strip()
    if len(low) < 28:
        return True
    # Skip dot-leader TOC lines
    if "...." in low:
        return True
    for bp in BOILERPLATE_PHRASES:
        if bp in low:
            # Only treat as boilerplate if the sentence is mostly just that institutional phrase
            if len(low) <= len(bp) + 45:
                return True
    return False


def _shingles(words: list[str], k: int = 6) -> set[tuple[str, ...]]:
    if len(words) < k:
        return set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _split_candidate_segments(page_text: str) -> list[str]:
    """Split a page into clean sentence/clause segments suitable for highlighting."""
    # Remove standalone KNUST institutional header lines first so boilerplate never merges into body sentences
    kept_lines = [
        ln for ln in page_text.splitlines() if not any(bp in ln.lower() for bp in BOILERPLATE_PHRASES if len(ln.strip()) <= len(bp) + 35)
    ]
    cleaned = "\n".join(kept_lines)
    # Collapse line-wrap hyphens and extra spaces
    cleaned = re.sub(r"-\n(?=[a-z])", "", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    raw_parts = re.split(r"(?<=[.!?])\s+|\n{2,}", cleaned)
    segments: list[str] = []
    for part in raw_parts:
        s = re.sub(r"\s+", " ", part).strip()
        if len(s) >= 28 and not _is_boilerplate(s):
            segments.append(s)
    return segments


def _extract_peer_shingle_index(
    peer_reports: list[dict[str, Any]], k: int = 6
) -> tuple[dict[tuple[str, ...], list[int]], dict[int, dict[str, Any]]]:
    """Build an inverted index: 6-word shingle -> list of peer report IDs."""
    shingle_to_peers: dict[tuple[str, ...], list[int]] = defaultdict(list)
    peer_meta: dict[int, dict[str, Any]] = {}

    for peer in peer_reports:
        pid = int(peer["id"])
        peer_meta[pid] = {
            "report_id": pid,
            "filename": peer.get("filename", ""),
            "student_name": peer.get("student_name", "Unknown"),
            "index_number": peer.get("index_number", "Unknown"),
        }
        # Prefer full body text from peer file if available for complete coverage, else DB plagiarism_body
        body = peer.get("plagiarism_body") or ""
        if len(body) < 1000 and peer.get("file_path") and Path(peer["file_path"]).exists():
            try:
                pdoc = extract_document(peer["file_path"], run_ocr=False)
                body = pdoc.full_text
            except Exception:
                pass
        words = _normalize_words(body)
        for sh in _shingles(words, k=k):
            shingle_to_peers[sh].append(pid)

    return shingle_to_peers, peer_meta


def analyze_report_similarities(
    target_report: dict[str, Any],
    all_reports_with_bodies: list[dict[str, Any]],
    target_doc: ExtractedDocument | None = None,
    shingle_size: int = 6,
) -> dict[str, Any]:
    """Find Turnitin-style matching passages on every page of target_report."""
    target_id = int(target_report["id"])
    peers = [r for r in all_reports_with_bodies if int(r["id"]) != target_id]

    # Cache fingerprint changes whenever any report is added/updated/deleted
    fp_src = "|".join(
        f"{r['id']}:{r.get('file_hash', '')}:{r.get('updated_at', '')}"
        for r in sorted(all_reports_with_bodies, key=lambda x: x["id"])
    )
    corpus_hash = hashlib.sha256(fp_src.encode("utf-8")).hexdigest()
    cache_key = (target_id, corpus_hash)
    if cache_key in _SIM_CACHE:
        return _SIM_CACHE[cache_key]

    if not peers:
        empty = {
            "report_id": target_id,
            "overall_similarity_pct": 0.0,
            "total_matched_passages": 0,
            "pages_with_matches": [],
            "sources": [],
            "matches_by_page": {},
        }
        _SIM_CACHE[cache_key] = empty
        return empty

    if target_doc is not None:
        pages_to_scan = target_doc.pages
    else:
        tpath = Path(str(target_report["file_path"]))
        if tpath.suffix.lower() == ".pdf" and tpath.exists():
            pdf = fitz.open(str(tpath))
            try:
                pages_to_scan = [
                    PageData(page_number=idx, text=(pg.get_text("text") or "").strip())
                    for idx, pg in enumerate(pdf, start=1)
                ]
            finally:
                pdf.close()
        else:
            pages_to_scan = extract_document(tpath, run_ocr=False).pages

    shingle_index, peer_meta = _extract_peer_shingle_index(peers, k=shingle_size)

    raw_matches: list[dict[str, Any]] = []
    total_words_checked = 0
    matched_words_total = 0
    peer_word_hits: dict[int, int] = defaultdict(int)
    peer_passage_hits: dict[int, int] = defaultdict(int)

    for page in pages_to_scan:
        if page.is_scanned:
            continue  # Skip scanned logbook/appraisal form pages
        segments = _split_candidate_segments(page.text)
        for seg in segments:
            words = _normalize_words(seg)
            if len(words) < shingle_size:
                continue
            total_words_checked += len(words)
            seg_shingles = _shingles(words, k=shingle_size)
            if not seg_shingles:
                continue

            # Count shingle overlap with each peer
            peer_overlap: dict[int, int] = defaultdict(int)
            matched_shingle_set: set[tuple[str, ...]] = set()
            for sh in seg_shingles:
                hit_peers = shingle_index.get(sh)
                if hit_peers:
                    matched_shingle_set.add(sh)
                    for pid in hit_peers:
                        peer_overlap[pid] += 1

            if not peer_overlap:
                continue

            # Pick the strongest matching peer for this segment
            best_pid, best_hits = max(peer_overlap.items(), key=lambda kv: kv[1])
            coverage = best_hits / len(seg_shingles)

            # Match criterion: at least 2 consecutive/overlapping 6-word shingles (>=7 words) OR >=45% of a short sentence
            if best_hits >= 2 or (len(seg_shingles) <= 3 and coverage >= 0.45):
                # Extract the exact matching sub-phrase if only part of a very long sentence matched
                highlight_text = seg
                if coverage < 0.55 and len(words) > 20:
                    highlight_text = _extract_tight_matching_phrase(seg, shingle_index, best_pid, shingle_size)

                w_cnt = len(_normalize_words(highlight_text))
                matched_words_total += w_cnt
                peer_word_hits[best_pid] += w_cnt
                peer_passage_hits[best_pid] += 1

                raw_matches.append(
                    {
                        "page_number": page.page_number,
                        "text": highlight_text,
                        "peer_id": best_pid,
                        "coverage_pct": round(min(100.0, coverage * 100.0), 1),
                    }
                )

    # Rank matching peer sources by matched word volume and assign Turnitin source numbers & colors
    ranked_pids = sorted(peer_word_hits.keys(), key=lambda pid: peer_word_hits[pid], reverse=True)
    pid_to_source: dict[int, dict[str, Any]] = {}
    sources_list: list[dict[str, Any]] = []

    for idx, pid in enumerate(ranked_pids):
        pal = SOURCE_PALETTE[idx % len(SOURCE_PALETTE)]
        src_num = idx + 1
        src_pct = (
            round(min(100.0, (peer_word_hits[pid] / max(1, total_words_checked)) * 100.0), 1)
            if total_words_checked > 0
            else 0.0
        )
        src_obj = {
            "source_num": src_num,
            "report_id": pid,
            "student_name": peer_meta[pid]["student_name"],
            "index_number": peer_meta[pid]["index_number"],
            "filename": peer_meta[pid]["filename"],
            "color_hex": pal["hex"],
            "color_bg": pal["bg"],
            "color_border": pal["border"],
            "color_rgb": pal["rgb"],
            "match_count": peer_passage_hits[pid],
            "similarity_pct": src_pct,
        }
        pid_to_source[pid] = src_obj
        sources_list.append(src_obj)

    matches_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for m in raw_matches:
        src = pid_to_source[m["peer_id"]]
        matches_by_page[m["page_number"]].append(
            {
                "page_number": m["page_number"],
                "text": m["text"],
                "source_num": src["source_num"],
                "color_hex": src["color_hex"],
                "color_bg": src["color_bg"],
                "color_border": src["color_border"],
                "color_rgb": src["color_rgb"],
                "matched_student_name": src["student_name"],
                "matched_index_number": src["index_number"],
                "matched_filename": src["filename"],
                "coverage_pct": m["coverage_pct"],
            }
        )

    overall_pct = (
        round(min(100.0, (matched_words_total / max(1, total_words_checked)) * 100.0), 1)
        if total_words_checked > 0
        else 0.0
    )

    result = {
        "report_id": target_id,
        "overall_similarity_pct": overall_pct,
        "total_matched_passages": len(raw_matches),
        "pages_with_matches": sorted(matches_by_page.keys()),
        "sources": sources_list,
        "matches_by_page": {str(k): v for k, v in sorted(matches_by_page.items())},
    }
    # Keep cache bounded
    if len(_SIM_CACHE) > 64:
        _SIM_CACHE.clear()
    _SIM_CACHE[cache_key] = result
    return result


def _extract_tight_matching_phrase(
    segment: str,
    shingle_index: dict[tuple[str, ...], list[int]],
    peer_id: int,
    k: int,
) -> str:
    """For a long sentence where only a sub-clause matched, isolate the exact contiguous matching span."""
    tokens = list(re.finditer(r"[A-Za-z0-9]+", segment))
    words = [m.group(0).lower() for m in tokens]
    hit_indices: list[int] = []
    for i in range(len(words) - k + 1):
        sh = tuple(words[i : i + k])
        if peer_id in shingle_index.get(sh, ()):
            hit_indices.extend(range(i, i + k))
    if not hit_indices:
        return segment
    start_tok = min(hit_indices)
    end_tok = max(hit_indices)
    return segment[tokens[start_tok].start() : tokens[end_tok].end()].strip()
