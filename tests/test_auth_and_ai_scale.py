"""Tests for PBKDF2 Sign-Up/Log-In authentication, session middleware, and 0-100% AI-generation scale."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.auth import hash_password, verify_password
from app.deterministic import analyze_deterministic, compute_ai_likelihood_pct
from app.extractor import extract_document
from app.main import app
from tests.conftest import make_ai_generated_pdf, make_good_bmed_pdf


def test_pbkdf2_password_hashing_and_verification() -> None:
    h1 = hash_password("SecurePass#2026")
    h2 = hash_password("SecurePass#2026")
    assert h1.startswith("pbkdf2_sha256$")
    assert h1 != h2  # unique random salt per password
    assert verify_password("SecurePass#2026", h1) is True
    assert verify_password("WrongPassword", h1) is False


def test_auth_middleware_signup_login_and_logout_lifecycle(isolated_env: Path) -> None:
    with TestClient(app) as client:
        # Public endpoints remain accessible when signed out
        assert client.get("/api/health").status_code == 200
        st0 = client.get("/api/auth/status").json()
        assert st0["auth_enabled"] is True
        assert st0["has_users"] is False
        assert st0["authenticated"] is False

        # Protected endpoints return 401 when unauthenticated
        assert client.get("/api/reports").status_code == 401
        assert client.get("/api/stats").status_code == 401
        assert client.get("/api/settings").status_code == 401

        # Reject weak password (< 8 chars)
        weak = client.post(
            "/api/auth/signup",
            json={"full_name": "Dr. Ama", "email": "ama@knust.edu.gh", "password": "short"},
        )
        assert weak.status_code == 400

        # Valid signup creates admin user + HttpOnly session cookie
        ok_up = client.post(
            "/api/auth/signup",
            json={"full_name": "Dr. Ama Mensah", "email": "ama@knust.edu.gh", "password": "MyPassword#2026"},
        )
        assert ok_up.status_code == 200
        assert ok_up.json()["user"]["role"] == "admin"
        assert client.get("/api/reports").status_code == 200

        # Duplicate email signup returns 409 Conflict
        dup = client.post(
            "/api/auth/signup",
            json={"full_name": "Another", "email": "AMA@knust.edu.gh", "password": "MyPassword#2026"},
        )
        assert dup.status_code == 409

        # Logout revokes session -> protected routes return 401 again
        out = client.post("/api/auth/logout")
        assert out.status_code == 200
        assert client.get("/api/reports").status_code == 401

        # Wrong password login returns 401
        bad_in = client.post(
            "/api/auth/login",
            json={"email": "ama@knust.edu.gh", "password": "WrongPassword99"},
        )
        assert bad_in.status_code == 401

        # Valid login restores access
        ok_in = client.post(
            "/api/auth/login",
            json={"email": "ama@knust.edu.gh", "password": "MyPassword#2026"},
        )
        assert ok_in.status_code == 200
        assert ok_in.json()["authenticated"] is True
        assert client.get("/api/stats").status_code == 200


def test_ai_generation_percentage_scale_calibration(isolated_env: Path) -> None:
    good_det = analyze_deterministic(extract_document(make_good_bmed_pdf(isolated_env / "good.pdf"), run_ocr=False))
    ai_det = analyze_deterministic(extract_document(make_ai_generated_pdf(isolated_env / "ai.pdf"), run_ocr=False))

    assert 0 <= good_det.ai_likelihood_pct < 30
    assert 65 <= ai_det.ai_likelihood_pct <= 99

    # Moderate synthetic signal lands in 30..59%
    mod_pct = compute_ai_likelihood_pct(
        ai_forensic_evidence=["Scripted/non-Word document generator metadata: 'Pandoc'"],
        cliche_count=3,
        sentence_length_std=5.8,
        word_count=2000,
    )
    assert 30 <= mod_pct < 60
