"""Offline tests for zero-token colored stamp & handwritten signature verification on scanned forms."""

from __future__ import annotations

import io
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw

from app.deterministic import analyze_deterministic
from app.extractor import extract_document, inspect_form_stamp_and_signature
from tests.conftest import make_good_bmed_pdf


def _make_blank_knust_form_png() -> bytes:
    """Create a blank white KNUST form with a colored crest ONLY in the top letterhead (< 18% height)."""
    im = Image.new("RGB", (800, 1100), (252, 252, 250))
    draw = ImageDraw.Draw(im)
    # Top KNUST letterhead logo (red/gold crest inside top 15% — MUST be ignored!)
    draw.ellipse((350, 35, 450, 135), fill=(180, 25, 25), outline=(210, 175, 25), width=6)
    # Black printed form grid lines in body
    for y in range(280, 920, 90):
        draw.line((60, y, 740, y), fill=(40, 40, 40), width=2)
    # Signature blank dotted line at bottom
    draw.line((120, 980, 380, 980), fill=(50, 50, 50), width=2)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _make_stamped_and_signed_form_png() -> bytes:
    """Create a KNUST form with a blue rubber stamp cluster AND blue handwritten signature strokes."""
    im = Image.open(io.BytesIO(_make_blank_knust_form_png())).convert("RGB")
    draw = ImageDraw.Draw(im)
    # Official blue circular rubber stamp at bottom-right (y ~ 78%..88%)
    draw.ellipse((500, 820, 660, 970), outline=(25, 45, 195), width=10)
    draw.ellipse((520, 840, 640, 950), outline=(25, 45, 195), width=6)
    draw.rectangle((535, 875, 625, 915), fill=(30, 55, 200))
    # Handwritten blue ballpoint signature strokes at bottom-left
    pts = [(130, 965), (165, 925), (195, 972), (235, 915), (275, 968), (315, 930), (355, 962)]
    draw.line(pts, fill=(20, 50, 210), width=5)
    draw.line([(140, 950), (340, 945)], fill=(20, 50, 210), width=4)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_blank_knust_form_with_top_crest_is_not_falsely_stamped() -> None:
    blank_bytes = _make_blank_knust_form_png()
    has_stamp, has_sig, ev = inspect_form_stamp_and_signature(
        blank_bytes, page_label="Page 10", use_ocr_boxes=False
    )
    assert has_stamp is False
    assert has_sig is False
    assert ev == []


def test_stamped_and_signed_form_detected_zero_tokens() -> None:
    signed_bytes = _make_stamped_and_signed_form_png()
    has_stamp, has_sig, ev = inspect_form_stamp_and_signature(
        signed_bytes, page_label="Page 11", use_ocr_boxes=False
    )
    assert has_stamp is True
    assert has_sig is True
    assert any("stamp" in line.lower() for line in ev)
    assert any("pen ink" in line.lower() or "signature" in line.lower() for line in ev)


def test_deterministic_form_verification_status_and_advisory_flag(isolated_env: Path) -> None:
    pdf_path = make_good_bmed_pdf(isolated_env / "strong_forms.pdf")
    doc = extract_document(pdf_path, run_ocr=False)

    # Case 1: Forms detected in text, no stamp/signature detected -> advisory check flag
    det_unchecked = analyze_deterministic(doc)
    assert det_unchecked.attachment_gate_passed is True
    assert det_unchecked.form_verification_status == "Needs Visual Stamp/Signature Check"
    assert any("ADVISORY:" in f for f in det_unchecked.flags)

    # Case 2: Both stamp & signature confirmed -> Verified status, no advisory flag
    doc_verified = replace(
        doc,
        form_stamp_detected=True,
        form_signature_detected=True,
        form_verification_evidence=["Page 6: Colored official stamp ink cluster detected"],
    )
    det_verified = analyze_deterministic(doc_verified)
    assert det_verified.form_verification_status == "Verified (Stamped & Signed)"
    assert not any("ADVISORY:" in f for f in det_verified.flags)
