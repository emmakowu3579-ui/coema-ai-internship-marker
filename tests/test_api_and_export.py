"""Integration tests for FastAPI endpoints, ZIP upload, visual PDF rendering, Track override, Clear All, and Excel export."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import openpyxl
import pytest
from fastapi.testclient import TestClient

from app import database as db
from app.gdrive import parse_gdrive_url
from app.main import app
from tests.conftest import make_good_bmed_pdf


def test_gdrive_url_parser() -> None:
    assert parse_gdrive_url("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQr") == (
        "folder",
        "1AbCdEfGhIjKlMnOpQr",
    )
    assert parse_gdrive_url("https://drive.google.com/file/d/1XyZ9876543210AbCd/view") == (
        "file",
        "1XyZ9876543210AbCd",
    )
    assert parse_gdrive_url("https://docs.google.com/document/d/1DocId1234567890/edit") == (
        "gdoc",
        "1DocId1234567890",
    )
    with pytest.raises(ValueError):
        parse_gdrive_url("https://example.com/not-a-drive-link")


def test_full_api_lifecycle_reader_track_clear_and_excel(isolated_env: Path) -> None:
    pdf_path = make_good_bmed_pdf(isolated_env / "sample_student.pdf")

    with TestClient(app) as client:
        # 1. Core public health & UI endpoints, then create & authenticate examiner account
        assert client.get("/").status_code == 200
        assert client.get("/api/health").status_code == 200
        signup = client.post(
            "/api/auth/signup",
            json={
                "full_name": "Dr. Test Examiner",
                "email": "examiner@knust.edu.gh",
                "password": "StrongPassword123!",
            },
        )
        assert signup.status_code == 200 and signup.json()["authenticated"] is True
        rub = client.get("/api/rubric").json()
        assert len(rub["rubric"]) == 9
        assert len(rub["checklist_items"]) == 5

        # Save a dummy key and ensure /api/settings never leaks raw key value
        client.post("/api/settings", json={"gemini_api_key": "secret-test-key-123"})
        s_data = client.get("/api/settings").json()
        assert s_data["gemini_configured"] is True
        assert "secret-test-key-123" not in str(s_data)

        # 2. Single upload (0-token mode) -> Reader endpoints (file, PNG page, highlighted PNG, text, similarity)
        with open(pdf_path, "rb") as fh:
            up = client.post(
                "/api/upload-single?use_ai=false",
                files={"file": ("sample_student.pdf", fh, "application/pdf")},
            )
        assert up.status_code == 200, up.text
        rid = up.json()["id"]

        assert client.get(f"/api/reports/{rid}/file").status_code == 200
        png_raw = client.get(f"/api/reports/{rid}/page/1.png")
        assert png_raw.status_code == 200 and png_raw.content[:4] == b"\x89PNG"
        png_hl = client.get(f"/api/reports/{rid}/page/1.png?highlight=true")
        assert png_hl.status_code == 200 and png_hl.content[:4] == b"\x89PNG"
        assert len(client.get(f"/api/reports/{rid}/content").json()["pages"]) == 3
        assert client.get(f"/api/reports/{rid}/similarity-details").status_code == 200

        # 3. Manual lecturer review & 1-click Placement Track override
        rev = client.post(
            f"/api/reports/{rid}/review",
            json={
                "manual_scores": {"content_activities": 24.5, "content_results": 16.5},
                "lecturer_notes": "Verified log sheets.",
                "reviewed": True,
                "training_period": "Sept - Oct 2026",
            },
        )
        assert rev.status_code == 200
        assert rev.json()["effective_scores"]["content_activities"] == 24.5
        assert rev.json()["reviewed"] is True

        mode_res = client.post(f"/api/reports/{rid}/mode", json={"internship_mode": "online_course"})
        assert mode_res.status_code == 200
        assert mode_res.json()["internship_mode"] == "online_course"

        # 3b. Upload a second lower-scored report and verify /api/stats blind highest/lowest extremes
        low_pdf = make_good_bmed_pdf(isolated_env / "lower_student.pdf")
        with open(low_pdf, "rb") as f:
            up2 = client.post("/api/upload-single?use_ai=false", files={"file": ("7200001_low.pdf", f, "application/pdf")})
        assert up2.status_code == 200
        rid2 = up2.json()["id"]
        client.post(
            f"/api/reports/{rid2}/review",
            json={"manual_scores": {"content_activities": 5.0}, "index_number": "7200001", "reviewed": False},
        )
        stats_res = client.get("/api/stats")
        assert stats_res.status_code == 200
        st = stats_res.json()
        assert st["highest_report"]["id"] == rid
        assert st["highest_report"]["index_number"] == "7284512"
        assert "student_name" not in st["highest_report"]
        assert st["lowest_report"]["id"] == rid2
        assert st["lowest_report"]["index_number"] == "7200001"
        assert "student_name" not in st["lowest_report"]
        assert st["highest_report"]["total_score"] > st["lowest_report"]["total_score"]

        # 4. Excel (.xlsx) & CSV marksheet export
        xlsx_res = client.get("/api/export/excel")
        assert xlsx_res.status_code == 200
        wb = openpyxl.load_workbook(io.BytesIO(xlsx_res.content))
        assert wb.sheetnames == ["KNUST COEMA Marksheet", "Summary & Statistics"]
        ws = wb["KNUST COEMA Marksheet"]
        assert ws.max_row == 3
        col20_vals = [str(ws.cell(row=r, column=20).value) for r in range(2, ws.max_row + 1)]
        assert any("ONLINE COURSE" in v for v in col20_vals)

        csv_res = client.get("/api/export/csv")
        assert csv_res.status_code == 200 and "7284512" in csv_res.text

        # 5. ZIP batch upload
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.write(pdf_path, "batch/zipped_copy.pdf")
        zbuf.seek(0)
        z_res = client.post("/api/upload?use_ai=false", files={"files": ("reports.zip", zbuf, "application/zip")})
        assert z_res.status_code == 200 and "zipped_copy.pdf" in z_res.json()["uploaded"]

        # 6. Clear All Marks preserves saved API keys!
        clr = client.delete("/api/reports?delete_files=false")
        assert clr.status_code == 200
        assert len(client.get("/api/reports").json()["reports"]) == 0
        assert db.get_runtime_settings().get("gemini_api_key") == "secret-test-key-123"
