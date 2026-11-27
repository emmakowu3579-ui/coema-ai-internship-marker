"""Document extractor for PDF (.pdf) and Word (.docx) internship reports.

Extracts text, page structure, layout alignment metrics, embedded image stats,
and runs lightweight Tesseract OCR only on scanned/image-only pages (such as
attached log-in sheets and appraisal forms) so zero AI vision tokens are wasted.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import numpy as np
from docx import Document as DocxDocument
from docx.enum.text import WD_ALIGN_PARAGRAPH
from PIL import Image, ImageOps, ImageStat

from app.config import settings

logger = logging.getLogger(__name__)

try:
    import pytesseract

    _TESSERACT_IMPORTED = True
except ImportError:
    _TESSERACT_IMPORTED = False


@dataclass
class PageData:
    page_number: int
    text: str
    ocr_text: str = ""
    image_count: int = 0
    is_scanned: bool = False
    justified_blocks: int = 0
    unjustified_blocks: int = 0
    image_issues: list[str] = field(default_factory=list)

    @property
    def combined_text(self) -> str:
        if self.ocr_text:
            return f"{self.text}\n[OCR_SCANNED_PAGE]\n{self.ocr_text}".strip()
        return self.text


@dataclass
class ExtractedDocument:
    filename: str
    file_path: str
    file_hash: str
    file_type: str  # "pdf" or "docx"
    page_count: int
    pages: list[PageData]
    full_text: str
    raw_char_count: int
    estimated_raw_tokens: int
    total_images: int
    total_tables: int
    table_char_count: int
    corrupted_image_issues: list[str]
    scanned_page_numbers: list[int]
    alignment_score: float  # 0.0 to 1.0 (proportion of well-aligned body blocks)
    image_sizing_issues: list[str]
    ocr_performed: bool
    pdf_creator: str = ""
    pdf_producer: str = ""
    running_headers: list[str] = field(default_factory=list)
    form_stamp_detected: bool = False
    form_signature_detected: bool = False
    form_verification_evidence: list[str] = field(default_factory=list)
    docx_edit_minutes: int | None = None
    docx_revision_count: int | None = None
    docx_application: str = ""
    camera_exif_photo_count: int = 0
    camera_exif_dates: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def compute_file_hash(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _preprocess_for_ocr(img: Image.Image) -> Image.Image:
    """Enhance phone-photographed or scanned forms (gray paper, low contrast) for Tesseract."""
    gray = img.convert("L")
    w, h = gray.size
    if max(w, h) < 1600:
        scale = 1600 / max(w, h)
        gray = gray.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    return ImageOps.autocontrast(gray, cutoff=1)


def _alpha_word_count(text: str) -> int:
    return sum(1 for tok in text.split() if sum(ch.isalpha() for ch in tok) >= 3)


def _ocr_image_bytes(img_bytes: bytes) -> str:
    if not settings.enable_ocr or not _TESSERACT_IMPORTED:
        return ""
    try:
        raw_img = ImageOps.exif_transpose(Image.open(io.BytesIO(img_bytes)))
        img = _preprocess_for_ocr(raw_img)
        # --psm 6 performs best on KNUST CoE-VACT Vacation Training Log Sheets & Appraisal Forms
        best_text = pytesseract.image_to_string(img, config="--psm 6").strip()
        best_words = _alpha_word_count(best_text)

        # If sideways/upside-down phone photo yielded very few real words, try 90°/270°/180°
        if best_words < 12:
            for angle in (90, 270, 180):
                rotated = img.rotate(angle, expand=True)
                alt = pytesseract.image_to_string(rotated, config="--psm 6").strip()
                alt_words = _alpha_word_count(alt)
                if alt_words > best_words + 5:
                    best_text = alt
                    best_words = alt_words
                    if best_words >= 20:
                        break
        return best_text
    except Exception as exc:
        logger.debug("OCR skipped/failed: %s", exc)
        return ""


_FORM_OCR_KEYWORDS = (
    "log sheet",
    "logbook",
    "log-in",
    "coe-vact",
    "vact/",
    "vacation training",
    "appraisal",
    "activities undertaken",
    "week begins",
    "supervisor",
    "general comments",
)


def _is_knust_form_text(text: str) -> bool:
    low = (text or "").lower()
    return any(kw in low for kw in _FORM_OCR_KEYWORDS)


def inspect_form_stamp_and_signature(
    img_bytes: bytes,
    page_label: str = "form",
    use_ocr_boxes: bool = True,
) -> tuple[bool, bool, list[str]]:
    """Zero-token local CV check for official colored stamps and ink signatures on scanned forms.

    1. Colored Stamp Check (Pillow + NumPy HSV): Crops y in [0.22, 0.96] so the KNUST top
       letterhead crest is excluded, then looks for localized blue/purple/red/green ink clusters.
    2. Signature Ink Check: Detects blue/colored handwritten strokes in the lower 65% of the form
       AND (when Tesseract is available) checks grayscale ink stroke density right next to
       'Signature' / 'Stamp' labels so even black-and-white scans can confirm handwritten ink.
    """
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(img_bytes))).convert("RGB")
    except Exception:
        return False, False, []

    w, h = im.size
    if w < 120 or h < 120:
        return False, False, []
    if w > 1000:
        im = im.resize((1000, max(120, int(h * 1000 / w))), Image.Resampling.LANCZOS)
        w, h = im.size

    # Crop body/footer region (ignore top 22% letterhead logo & outer 3% margins)
    y0, y1 = int(h * 0.22), int(h * 0.96)
    x0, x1 = int(w * 0.03), int(w * 0.97)
    roi = im.crop((x0, y0, x1, y1))
    hsv = np.array(roi.convert("HSV"), dtype=np.uint8)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Classic stamp & ballpoint ink hues (exclude warm yellow/brown paper casts H=15..55)
    blue_purple = (H >= 135) & (H <= 218) & (S >= 60) & (V >= 35) & (V <= 230)
    red_ink = ((H <= 12) | (H >= 238)) & (S >= 75) & (V >= 45) & (V <= 225)
    green_ink = (H >= 65) & (H <= 118) & (S >= 65) & (V >= 35) & (V <= 220)
    ink = blue_purple | red_ink | green_ink

    rh, rw = ink.shape
    bh, bw = max(12, rh // 12), max(12, rw // 12)
    max_blk = 0.0
    dense_blocks = 0
    for r in range(0, max(1, rh - bh + 1), max(1, bh // 2)):
        for c in range(0, max(1, rw - bw + 1), max(1, bw // 2)):
            d = float(ink[r : r + bh, c : c + bw].mean())
            if d > max_blk:
                max_blk = d
            if d >= 0.035:
                dense_blocks += 1

    total_ink_pct = float(ink.mean()) * 100.0
    lower_half_blue_pct = float(blue_purple[rh // 3 :, :].mean()) * 100.0

    has_stamp = bool(
        (max_blk >= 0.045 and total_ink_pct >= 0.14)
        or (max_blk >= 0.035 and dense_blocks >= 5 and total_ink_pct >= 0.12)
    )
    has_signature = bool(lower_half_blue_pct >= 0.12)
    evidence: list[str] = []

    if has_stamp:
        evidence.append(
            f"{page_label}: Colored official stamp ink cluster detected (peak {max_blk * 100:.1f}%)"
        )
    if has_signature:
        evidence.append(
            f"{page_label}: Colored handwritten pen ink detected in lower form region"
        )

    # Grayscale label-adjacent ink verification (catches black-ink & B&W-scanned signatures/stamps)
    if use_ocr_boxes and settings.enable_ocr and _TESSERACT_IMPORTED:
        try:
            gray = np.array(ImageOps.autocontrast(im.convert("L"), cutoff=2), dtype=np.uint8)
            data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT, config="--psm 6")
            for i, raw_txt in enumerate(data.get("text", [])):
                tok = (raw_txt or "").strip().lower()
                if not tok or not any(k in tok for k in ("sign", "stamp", "official")):
                    continue
                ly = int(data["top"][i])
                if ly < int(h * 0.22):
                    continue
                lx, lw, lh = int(data["left"][i]), int(data["width"][i]), max(8, int(data["height"][i]))
                # Inspect area immediately to the right and slightly below the label
                rx0 = min(w - 1, lx + lw + 4)
                rx1 = min(w, lx + lw + int(w * 0.26))
                ry0 = max(0, ly - lh)
                ry1 = min(h, ly + lh * 3)
                patch = gray[ry0:ry1, rx0:rx1]
                if patch.size == 0:
                    continue
                dark = patch < 155
                # Strip straight horizontal rule lines (>45% dark across a row)
                row_means = dark.mean(axis=1)
                non_line = dark[row_means < 0.45]
                if non_line.size == 0:
                    continue
                ink_pct = float(non_line.mean()) * 100.0
                if "sign" in tok and ink_pct >= 2.5 and not has_signature:
                    has_signature = True
                    evidence.append(
                        f"{page_label}: Signature ink strokes confirmed beside '{raw_txt.strip()}' ({ink_pct:.1f}%)"
                    )
                elif ("stamp" in tok or "official" in tok) and ink_pct >= 4.5 and not has_stamp:
                    has_stamp = True
                    evidence.append(
                        f"{page_label}: Stamp ink impression confirmed beside '{raw_txt.strip()}' ({ink_pct:.1f}%)"
                    )
        except Exception as exc:
            logger.debug("Signature/stamp box inspection skipped on %s: %s", page_label, exc)

    return has_stamp, has_signature, evidence


def _extract_photo_exif(img_bytes: bytes) -> str | None:
    """Return camera/capture timestamp label if image carries authentic camera EXIF metadata."""
    try:
        im = Image.open(io.BytesIO(img_bytes))
        exif = im.getexif()
        if not exif:
            return None
        make = str(exif.get(271, "") or "").strip()
        model = str(exif.get(272, "") or "").strip()
        dt = str(exif.get(36867, "") or exif.get(306, "") or "").strip()
        if not (make or model or dt):
            return None
        cam = f"{make} {model}".strip()[:32]
        date_only = dt.split(" ")[0].replace(":", "-") if dt else ""
        if date_only and cam:
            return f"{date_only} ({cam})"
        return date_only or cam
    except Exception:
        return None


def _extract_docx_app_provenance(file_path: Path) -> tuple[int | None, str]:
    """Read TotalTime (editing minutes) & Application from DOCX docProps/app.xml safely."""
    try:
        with zipfile.ZipFile(str(file_path), "r") as zf:
            if "docProps/app.xml" not in zf.namelist():
                return None, ""
            xml_txt = zf.read("docProps/app.xml").decode("utf-8", errors="ignore")
        m_time = re.search(r"<TotalTime>\s*(\d+)\s*</TotalTime>", xml_txt)
        m_app = re.search(r"<Application>\s*([^<]+?)\s*</Application>", xml_txt)
        edit_mins = int(m_time.group(1)) if m_time else None
        app_name = m_app.group(1).strip() if m_app else ""
        return edit_mins, app_name
    except Exception:
        return None, ""


def _extract_pdf(file_path: Path, file_hash: str, run_ocr: bool = True) -> ExtractedDocument:
    doc = fitz.open(str(file_path))
    pages: list[PageData] = []
    total_images = 0
    total_tables = 0
    table_char_count = 0
    corrupted_image_issues: list[str] = []
    scanned_pages: list[int] = []
    image_sizing_issues: list[str] = []
    justified_total = 0
    unjustified_total = 0
    ocr_performed = False
    xref_page_counts: dict[int, int] = {}
    body_figure_xrefs: list[int] = []
    running_headers: list[str] = []
    form_stamp_detected = False
    form_signature_detected = False
    form_verification_evidence: list[str] = []
    exif_checked_xrefs: set[int] = set()
    camera_exif_dates: list[str] = []
    pdf_meta = doc.metadata or {}
    pdf_creator = str(pdf_meta.get("creator") or "").strip()
    pdf_producer = str(pdf_meta.get("producer") or "").strip()

    try:
        for idx, page in enumerate(doc):
            page_num = idx + 1
            text = page.get_text("text") or ""
            # Capture top running header (y0 < 95pt) AND bottom running footer (y1 > height - 95pt) on body pages 2..16
            if 2 <= page_num <= 16:
                try:
                    blocks = sorted(page.get_text("blocks"), key=lambda b: b[1])
                    page_h = float(page.rect.height)
                    got_hdr = False
                    got_ftr = False
                    for b in blocks:
                        if b[6] != 0:
                            continue
                        is_top = b[1] < 95.0
                        is_bot = b[3] > (page_h - 95.0)
                        if (is_top and not got_hdr) or (is_bot and not got_ftr):
                            raw_hf = re.sub(r"\s+", " ", str(b[4])).strip()
                            # Strip variable page numbers ("Page 6 of 78", "| 6", trailing digits) so repeated footers group cleanly
                            norm_hf = re.sub(r"\bpage\s+\d+(?:\s+of\s+\d+)?\b", "", raw_hf, flags=re.IGNORECASE)
                            norm_hf = re.sub(r"^\s*\d+\s*[|\-–—]?\s*|\s*[|\-–—]?\s*\d+\s*$", "", norm_hf).strip()
                            if len(norm_hf) >= 12:
                                running_headers.append(norm_hf[:140])
                                if is_top:
                                    got_hdr = True
                                if is_bot:
                                    got_ftr = True
                except Exception:
                    pass
            images = page.get_images(full=True)
            img_count = len(images)
            total_images += img_count
            for img_tuple in images:
                xr = img_tuple[0]
                xref_page_counts[xr] = xref_page_counts.get(xr, 0) + 1

            # Detect tables using PyMuPDF's built-in table finder if available
            try:
                tables = page.find_tables()
                if tables and tables.tables:
                    total_tables += len(tables.tables)
                    for tbl in tables.tables:
                        for row in tbl.extract() or []:
                            table_char_count += sum(len(str(c or "").strip()) for c in row)
            except Exception:
                pass

            # Inspect image sizing / overflow on page AND track max image page coverage
            page_rect = page.rect
            page_area = max(1.0, page_rect.width * page_rect.height)
            max_img_coverage = 0.0
            page_issues: list[str] = []
            for img_info in page.get_image_info(xrefs=True):
                bbox = img_info.get("bbox")
                if not bbox:
                    continue
                w = bbox[2] - bbox[0]
                h = bbox[3] - bbox[1]
                coverage = (w * h) / page_area
                if coverage > max_img_coverage:
                    max_img_coverage = coverage
                # Ignore tiny icons/logos (< 25pt)
                if w < 25 or h < 25:
                    continue
                if page_num > 1 and w >= 75 and h >= 65 and coverage < 0.72:
                    xr = img_info.get("xref", 0)
                    if xr:
                        body_figure_xrefs.append(xr)
                        # Check for corrupted / solid blacked-out image blocks (BMED Section E) & camera EXIF
                        if len(corrupted_image_issues) < 6 or (len(exif_checked_xrefs) < 25 and xr not in exif_checked_xrefs):
                            try:
                                raw_im = doc.extract_image(xr)
                                if raw_im and raw_im.get("image"):
                                    if xr not in exif_checked_xrefs and len(exif_checked_xrefs) < 25:
                                        exif_checked_xrefs.add(xr)
                                        exif_tag = _extract_photo_exif(raw_im["image"])
                                        if exif_tag:
                                            camera_exif_dates.append(exif_tag)
                                    if len(corrupted_image_issues) < 6:
                                        im_gray = Image.open(io.BytesIO(raw_im["image"])).convert("L")
                                        stat = ImageStat.Stat(im_gray)
                                        if stat.mean[0] < 12.0 and stat.stddev[0] < 10.0:
                                            corrupted_image_issues.append(
                                                f"Page {page_num}: Corrupted or solid blacked-out image block detected."
                                            )
                            except Exception:
                                pass
                if w > page_rect.width * 0.96 or h > page_rect.height * 0.96:
                    # Full-page scan is normal for scanned logbook/appraisal pages
                    if len(text.strip()) > 250:
                        msg = f"Page {page_num}: Image appears oversized/near page margins ({int(w)}x{int(h)}pt)."
                        page_issues.append(msg)
                aspect = max(w, h) / max(min(w, h), 1.0)
                if aspect > 6.5 and h > 30 and w > 30:
                    page_issues.append(
                        f"Page {page_num}: Image has extreme aspect ratio ({aspect:.1f}:1), may be stretched."
                    )
            image_sizing_issues.extend(page_issues)

            # Inspect paragraph alignment on body pages (skip cover page)
            p_just = 0
            p_unjust = 0
            if page_num > 1 and len(text.strip()) > 200:
                text_dict = page.get_text("dict")
                body_margin_right = page_rect.width * 0.80
                for block in text_dict.get("blocks", []):
                    if block.get("type") != 0:
                        continue
                    lines = block.get("lines", [])
                    if len(lines) < 3:
                        continue
                    # Check consistency of right edges across non-final lines in paragraph
                    non_final_rights = [
                        line["bbox"][2]
                        for line in lines[:-1]
                        if (line["bbox"][2] - line["bbox"][0]) > page_rect.width * 0.45
                    ]
                    if len(non_final_rights) >= 2:
                        spread = max(non_final_rights) - min(non_final_rights)
                        avg_right = sum(non_final_rights) / len(non_final_rights)
                        if spread <= 12.0 and avg_right >= body_margin_right * 0.85:
                            p_just += 1
                        elif spread > 45.0:
                            p_unjust += 1

            justified_total += p_just
            unjustified_total += p_unjust

            # Detect scanned/photographed form & certificate pages (even with an "Appendix"/"Certification" heading)
            stripped_len = len(text.strip())
            is_scanned = (stripped_len < 120 and img_count > 0) or (
                stripped_len < 380 and max_img_coverage >= 0.25
            )
            ocr_text = ""
            if is_scanned:
                scanned_pages.append(page_num)
                if run_ocr and settings.enable_ocr and _TESSERACT_IMPORTED:
                    ocr_parts: list[str] = []
                    # OCR large embedded photos directly first so white PDF margins don't ruin autocontrast
                    seen_xrefs: set[int] = set()
                    for img_info in page.get_image_info(xrefs=True):
                        xref = img_info.get("xref", 0)
                        bbox = img_info.get("bbox")
                        if not xref or xref in seen_xrefs or not bbox:
                            continue
                        w = bbox[2] - bbox[0]
                        h = bbox[3] - bbox[1]
                        if (w * h) / page_area < 0.25:
                            continue
                        seen_xrefs.add(xref)
                        try:
                            extracted = doc.extract_image(xref)
                            if extracted and extracted.get("image"):
                                part_txt = _ocr_image_bytes(extracted["image"])
                                if part_txt:
                                    ocr_parts.append(part_txt)
                                    # Check scanned KNUST log sheets / appraisal forms for official stamp & ink signature
                                    if _is_knust_form_text(f"{text}\n{part_txt}") and not (
                                        form_stamp_detected and form_signature_detected
                                    ):
                                        st_ok, sig_ok, fv_ev = inspect_form_stamp_and_signature(
                                            extracted["image"],
                                            page_label=f"Page {page_num}",
                                        )
                                        form_stamp_detected = form_stamp_detected or st_ok
                                        form_signature_detected = form_signature_detected or sig_ok
                                        form_verification_evidence.extend(fv_ev)
                        except Exception as exc:
                            logger.debug("PDF page %d embedded image OCR error: %s", page_num, exc)

                    if ocr_parts:
                        ocr_text = "\n\n".join(ocr_parts)
                        ocr_performed = True
                    else:
                        try:
                            pix = page.get_pixmap(dpi=200, colorspace=fitz.csGRAY)
                            ocr_text = _ocr_image_bytes(pix.tobytes("png"))
                            if ocr_text:
                                ocr_performed = True
                        except Exception as exc:
                            logger.debug("PDF page %d OCR error: %s", page_num, exc)

            pages.append(
                PageData(
                    page_number=page_num,
                    text=text.strip(),
                    ocr_text=ocr_text,
                    image_count=img_count,
                    is_scanned=is_scanned,
                    justified_blocks=p_just,
                    unjustified_blocks=p_unjust,
                    image_issues=page_issues,
                )
            )
    finally:
        doc.close()

    full_text = "\n\n".join(
        f"--- PAGE {p.page_number} ---\n{p.combined_text}" for p in pages if p.combined_text
    )
    raw_chars = len(full_text)
    total_blocks = justified_total + unjustified_total
    alignment_score = (justified_total / total_blocks) if total_blocks > 0 else 0.75

    # Count true body figures excluding repeated header/footer logos (appearing on 3+ pages)
    repeated_logos = {xr for xr, cnt in xref_page_counts.items() if cnt >= 3}
    unique_body_figures = sum(1 for xr in body_figure_xrefs if xr not in repeated_logos)

    return ExtractedDocument(
        filename=file_path.name,
        file_path=str(file_path),
        file_hash=file_hash,
        file_type="pdf",
        page_count=len(pages),
        pages=pages,
        full_text=full_text,
        raw_char_count=raw_chars,
        estimated_raw_tokens=max(1, raw_chars // 4),
        total_images=unique_body_figures if unique_body_figures or not total_images else total_images,
        total_tables=total_tables,
        table_char_count=table_char_count,
        corrupted_image_issues=corrupted_image_issues,
        scanned_page_numbers=scanned_pages,
        alignment_score=round(alignment_score, 3),
        image_sizing_issues=image_sizing_issues[:10],
        ocr_performed=ocr_performed,
        pdf_creator=pdf_creator,
        pdf_producer=pdf_producer,
        running_headers=running_headers,
        form_stamp_detected=form_stamp_detected,
        form_signature_detected=form_signature_detected,
        form_verification_evidence=form_verification_evidence[:6],
        camera_exif_photo_count=len(camera_exif_dates),
        camera_exif_dates=camera_exif_dates[:8],
    )


def _extract_docx(file_path: Path, file_hash: str, run_ocr: bool = True) -> ExtractedDocument:
    doc = DocxDocument(str(file_path))
    paragraphs_text: list[str] = []
    justified = 0
    unjustified = 0
    image_sizing_issues: list[str] = []

    # Check paragraphs and alignment
    for para in doc.paragraphs:
        txt = para.text.strip()
        if not txt:
            continue
        paragraphs_text.append(txt)
        if len(txt) > 120:
            if para.alignment == WD_ALIGN_PARAGRAPH.JUSTIFY:
                justified += 1
            elif para.alignment in (WD_ALIGN_PARAGRAPH.LEFT, None):
                unjustified += 1

    # Extract table text as well (e.g. cover page details or weekly log tables)
    table_texts: list[str] = []
    for t_idx, table in enumerate(doc.tables, start=1):
        rows_txt = []
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                rows_txt.append(" | ".join(cells))
        if rows_txt:
            table_texts.append(f"[TABLE {t_idx}]\n" + "\n".join(rows_txt[:25]))

    # Inspect embedded inline shapes (images)
    total_images = len(doc.inline_shapes)
    for idx, shape in enumerate(doc.inline_shapes, start=1):
        try:
            w_in = shape.width.inches
            h_in = shape.height.inches
            if w_in > 6.8:
                image_sizing_issues.append(
                    f"Image {idx}: Width ({w_in:.1f} in) may exceed standard page margins."
                )
            if w_in > 0.4 and h_in > 0.4:
                aspect = max(w_in, h_in) / min(w_in, h_in)
                if aspect > 6.5:
                    image_sizing_issues.append(
                        f"Image {idx}: Extreme aspect ratio ({aspect:.1f}:1), may be distorted."
                    )
        except Exception:
            pass

    # Check embedded image blobs for camera EXIF metadata and (when OCR enabled) scanned forms/certificates
    ocr_chunks: list[str] = []
    ocr_performed = False
    scanned_pages: list[int] = []
    form_stamp_detected = False
    form_signature_detected = False
    form_verification_evidence: list[str] = []
    camera_exif_dates: list[str] = []
    if total_images > 0:
        img_index = 0
        for rel in doc.part.rels.values():
            if "image" in rel.target_ref:
                img_index += 1
                try:
                    blob = rel.target_part.blob
                    if len(camera_exif_dates) < 8:
                        exif_tag = _extract_photo_exif(blob)
                        if exif_tag:
                            camera_exif_dates.append(exif_tag)
                    # Only OCR larger images (> 35KB, likely scanned forms/pages, not small logos)
                    if run_ocr and settings.enable_ocr and _TESSERACT_IMPORTED and len(blob) > 35_000:
                        txt = _ocr_image_bytes(blob)
                        if any(
                            kw in txt.lower()
                            for kw in (
                                "appraisal",
                                "log sheet",
                                "logbook",
                                "log-in",
                                "coe-vact",
                                "vact/",
                                "vacation training",
                                "activities undertaken",
                                "week begins",
                                "supervisor",
                                "attendance",
                                "provost",
                                "stamp",
                                "signature",
                                "certificate",
                                "certified",
                                "completion",
                                "validation number",
                                "validate at",
                                "credential",
                                "aws",
                                "credly",
                                "udemy",
                                "coursera",
                            )
                        ):
                            ocr_chunks.append(f"[OCR_EMBEDDED_IMAGE_{img_index}]\n{txt}")
                            ocr_performed = True
                            scanned_pages.append(img_index)
                            if _is_knust_form_text(txt) and not (form_stamp_detected and form_signature_detected):
                                st_ok, sig_ok, fv_ev = inspect_form_stamp_and_signature(
                                    blob, page_label=f"Image {img_index}"
                                )
                                form_stamp_detected = form_stamp_detected or st_ok
                                form_signature_detected = form_signature_detected or sig_ok
                                form_verification_evidence.extend(fv_ev)
                except Exception:
                    pass

    combined_parts = ["\n".join(paragraphs_text)]
    if table_texts:
        combined_parts.append("\n\n".join(table_texts))
    if ocr_chunks:
        combined_parts.append("\n\n".join(ocr_chunks))

    full_text = "\n\n".join(p for p in combined_parts if p.strip())
    raw_chars = len(full_text)
    est_pages = max(1, raw_chars // 2200)

    # Split into synthetic pages for uniform downstream handling
    chunk_size = max(1500, raw_chars // est_pages) if raw_chars else 1500
    pages: list[PageData] = []
    for i in range(0, max(1, raw_chars), chunk_size):
        p_num = len(pages) + 1
        pages.append(
            PageData(
                page_number=p_num,
                text=full_text[i : i + chunk_size],
                image_count=total_images if p_num == 1 else 0,
            )
        )

    total_blocks = justified + unjustified
    alignment_score = (justified / total_blocks) if total_blocks > 0 else 0.70

    # Extract DOCX running headers AND footers plus author/generator metadata for AI-template detection
    docx_headers: list[str] = []
    for sec in doc.sections:
        for part in (sec.header, sec.footer):
            try:
                raw_hf = re.sub(r"\s+", " ", " ".join(p.text.strip() for p in part.paragraphs if p.text.strip())).strip()
                norm_hf = re.sub(r"\bpage\s+\d+(?:\s+of\s+\d+)?\b", "", raw_hf, flags=re.IGNORECASE)
                norm_hf = re.sub(r"^\s*\d+\s*[|\-–—]?\s*|\s*[|\-–—]?\s*\d+\s*$", "", norm_hf).strip()
                if len(norm_hf) >= 12:
                    docx_headers.append(norm_hf[:140])
            except Exception:
                pass
    docx_author = str(getattr(doc.core_properties, "author", "") or "").strip()
    docx_mod = str(getattr(doc.core_properties, "last_modified_by", "") or "").strip()
    raw_rev = getattr(doc.core_properties, "revision", None)
    try:
        docx_revision_count = int(raw_rev) if raw_rev is not None else None
    except (TypeError, ValueError):
        docx_revision_count = None
    docx_edit_minutes, docx_application = _extract_docx_app_provenance(file_path)

    return ExtractedDocument(
        filename=file_path.name,
        file_path=str(file_path),
        file_hash=file_hash,
        file_type="docx",
        page_count=len(pages),
        pages=pages,
        full_text=full_text,
        raw_char_count=raw_chars,
        estimated_raw_tokens=max(1, raw_chars // 4),
        total_images=total_images,
        total_tables=len(doc.tables),
        table_char_count=sum(len(t) for t in table_texts),
        corrupted_image_issues=[],
        scanned_page_numbers=scanned_pages,
        alignment_score=round(alignment_score, 3),
        image_sizing_issues=image_sizing_issues[:10],
        ocr_performed=ocr_performed,
        pdf_creator=docx_author,
        pdf_producer=docx_mod or docx_application,
        running_headers=docx_headers,
        form_stamp_detected=form_stamp_detected,
        form_signature_detected=form_signature_detected,
        form_verification_evidence=form_verification_evidence[:6],
        docx_edit_minutes=docx_edit_minutes,
        docx_revision_count=docx_revision_count,
        docx_application=docx_application,
        camera_exif_photo_count=len(camera_exif_dates),
        camera_exif_dates=camera_exif_dates[:8],
    )


def extract_document(file_path: Path | str, run_ocr: bool = True) -> ExtractedDocument:
    """Extract text, layout signals, and scanned-page OCR from a PDF or DOCX report."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Report file not found: {path}")

    suffix = path.suffix.lower()
    file_hash = compute_file_hash(path)

    if suffix == ".pdf":
        return _extract_pdf(path, file_hash, run_ocr=run_ocr)
    if suffix == ".docx":
        return _extract_docx(path, file_hash, run_ocr=run_ocr)
    raise ValueError(f"Unsupported report format '{suffix}'. Supported: .pdf, .docx")
