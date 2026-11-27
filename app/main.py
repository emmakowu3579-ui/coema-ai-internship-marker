"""FastAPI Backend & Batch Grading Worker for COEMA-AI Internship Report Marker."""

from __future__ import annotations

import asyncio
import logging
import shutil
import threading
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

import fitz
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import auth as auth_lib
from app import database as db
from app.config import EXAMINER_CHECKLIST_ITEMS, RUBRIC, settings
from app.exporter import export_csv_string, export_excel
from app.extractor import extract_document
from app.gdrive import import_from_gdrive
from app.grader import process_single_report
from app.llm_router import router as ai_router
from app.similarity import analyze_report_similarities

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="COEMA-AI Internship Report Marker", version="1.0.0")

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory live batch progress tracker
batch_state: dict[str, Any] = {
    "running": False,
    "total": 0,
    "completed": 0,
    "current_file": "",
    "errors": [],
}
_batch_lock = asyncio.Lock()

# Thread-safe bounded LRU caches for instant PDF page rendering & Clean Text tab
_CACHE_LOCK = threading.Lock()
_PAGE_PNG_CACHE: OrderedDict[tuple[int, str, int, int, bool], bytes] = OrderedDict()
_TEXT_CONTENT_CACHE: OrderedDict[tuple[int, str], dict[str, Any]] = OrderedDict()
_MAX_PNG_CACHE = 120
_MAX_TEXT_CACHE = 32


def _clear_render_caches(report_id: int | None = None) -> None:
    with _CACHE_LOCK:
        if report_id is None:
            _PAGE_PNG_CACHE.clear()
            _TEXT_CONTENT_CACHE.clear()
        else:
            for k in [k for k in _PAGE_PNG_CACHE if k[0] == report_id]:
                _PAGE_PNG_CACHE.pop(k, None)
            for k in [k for k in _TEXT_CONTENT_CACHE if k[0] == report_id]:
                _TEXT_CONTENT_CACHE.pop(k, None)


@app.on_event("startup")
def on_startup() -> None:
    db.init_db()
    settings.reports_path.mkdir(parents=True, exist_ok=True)
    settings.exports_path.mkdir(parents=True, exist_ok=True)
    logger.info("COEMA-AI initialized. Reports dir: %s", settings.reports_path)


_PUBLIC_API_PATHS = frozenset(
    {
        "/api/health",
        "/api/auth/status",
        "/api/auth/signup",
        "/api/auth/login",
        "/api/auth/logout",
    }
)


def _current_session_user(request: Request) -> dict[str, Any] | None:
    raw_token = request.cookies.get(auth_lib.SESSION_COOKIE_NAME, "")
    if not raw_token:
        return None
    token_hash = auth_lib.hash_session_token(raw_token)
    sess = db.get_session_user(token_hash)
    if not sess:
        return None
    if auth_lib.is_session_expired(sess["expires_at"]):
        db.delete_session(token_hash)
        return None
    return auth_lib.public_user_dict(sess)


@app.middleware("http")
async def require_auth_middleware(request: Request, call_next: Any) -> Response:
    path = request.url.path
    if settings.auth_enabled and path.startswith("/api/") and path not in _PUBLIC_API_PATHS:
        user = _current_session_user(request)
        if user is None:
            return JSONResponse(
                {"detail": "Authentication required. Please sign in."},
                status_code=401,
            )
        request.state.user = user
    return await call_next(request)


class SignupPayload(BaseModel):
    full_name: str
    email: str
    password: str


class LoginPayload(BaseModel):
    email: str
    password: str


class ReviewPayload(BaseModel):
    manual_scores: dict[str, float] = {}
    lecturer_notes: str = ""
    reviewed: bool = True
    student_name: str | None = None
    index_number: str | None = None
    reference_number: str | None = None
    programme: str | None = None
    company_name: str | None = None
    training_period: str | None = None


class ModePayload(BaseModel):
    internship_mode: str  # "in_person", "hybrid", or "online_course"


class GDriveImportRequest(BaseModel):
    url: str
    use_ai: bool = True
    gdrive_api_key: str = ""


class SettingsPayload(BaseModel):
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    openrouter_api_key: str = ""
    openrouter_model: str = "openrouter/free"


class BatchRequest(BaseModel):
    use_ai: bool = True
    force_regrade: bool = False


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>COEMA-AI Dashboard missing</h1>", status_code=500)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> dict[str, Any]:
    runtime_keys = db.get_runtime_settings()
    return {
        "status": "ok",
        "configured_providers": ai_router.available_providers(runtime_keys),
        "reports_dir": str(settings.reports_path),
    }


def _set_session_cookie(resp: JSONResponse, raw_token: str) -> None:
    resp.set_cookie(
        key=auth_lib.SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite="lax",
        max_age=auth_lib.SESSION_TTL_DAYS * 86400,
        path="/",
    )


@app.get("/api/auth/status")
async def auth_status(request: Request) -> dict[str, Any]:
    user = _current_session_user(request)
    return {
        "auth_enabled": settings.auth_enabled,
        "has_users": db.count_users() > 0,
        "authenticated": (not settings.auth_enabled) or (user is not None),
        "user": user,
    }


@app.post("/api/auth/signup")
async def auth_signup(payload: SignupPayload) -> JSONResponse:
    err = auth_lib.validate_signup_input(payload.full_name, payload.email, payload.password)
    if err:
        raise HTTPException(status_code=400, detail=err)
    norm_email = auth_lib.normalize_email(payload.email)
    if db.get_user_by_email(norm_email):
        raise HTTPException(status_code=409, detail="An account with this email already exists. Please sign in.")
    pw_hash = auth_lib.hash_password(payload.password)
    user = db.create_user(payload.full_name, norm_email, pw_hash)
    raw_token, token_hash, expires_at = auth_lib.generate_session_token()
    db.create_session(user["id"], token_hash, expires_at)
    resp = JSONResponse({"authenticated": True, "user": auth_lib.public_user_dict(user)})
    _set_session_cookie(resp, raw_token)
    return resp


@app.post("/api/auth/login")
async def auth_login(payload: LoginPayload) -> JSONResponse:
    norm_email = auth_lib.normalize_email(payload.email)
    user = db.get_user_by_email(norm_email)
    if not user or not auth_lib.verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    raw_token, token_hash, expires_at = auth_lib.generate_session_token()
    db.create_session(user["id"], token_hash, expires_at)
    resp = JSONResponse({"authenticated": True, "user": auth_lib.public_user_dict(user)})
    _set_session_cookie(resp, raw_token)
    return resp


@app.post("/api/auth/logout")
async def auth_logout(request: Request) -> JSONResponse:
    raw_token = request.cookies.get(auth_lib.SESSION_COOKIE_NAME, "")
    if raw_token:
        db.delete_session(auth_lib.hash_session_token(raw_token))
    resp = JSONResponse({"authenticated": False, "user": None})
    resp.delete_cookie(key=auth_lib.SESSION_COOKIE_NAME, path="/")
    return resp


@app.get("/api/rubric")
async def get_rubric() -> dict[str, Any]:
    return {"rubric": RUBRIC, "checklist_items": EXAMINER_CHECKLIST_ITEMS}


@app.get("/api/stats")
async def get_stats() -> dict[str, Any]:
    runtime_keys = db.get_runtime_settings()
    stats = db.get_dashboard_stats()
    stats["configured_providers"] = ai_router.available_providers(runtime_keys)
    stats["batch"] = batch_state
    return stats


@app.get("/api/settings")
async def get_settings_endpoint() -> dict[str, Any]:
    saved = db.get_runtime_settings()
    keys = ai_router.get_runtime_keys(saved)
    # Mask API keys for display while showing whether they are set
    return {
        "gemini_configured": bool(keys["gemini"]["api_key"]),
        "gemini_model": keys["gemini"]["model"],
        "groq_configured": bool(keys["groq"]["api_key"]),
        "groq_model": keys["groq"]["model"],
        "openrouter_configured": bool(keys["openrouter"]["api_key"]),
        "openrouter_model": keys["openrouter"]["model"],
        "provider_order": settings.provider_order,
        "max_llm_input_chars": settings.max_llm_input_chars,
        "enable_ocr": settings.enable_ocr,
    }


@app.post("/api/settings")
async def save_settings_endpoint(payload: SettingsPayload) -> dict[str, Any]:
    current = db.get_runtime_settings()
    updates: dict[str, str] = {
        "gemini_model": payload.gemini_model,
        "groq_model": payload.groq_model,
        "openrouter_model": payload.openrouter_model,
    }
    # Only overwrite a key if user entered a non-empty value (or "__CLEAR__" to remove)
    for field_name in ("gemini_api_key", "groq_api_key", "openrouter_api_key"):
        val = getattr(payload, field_name).strip()
        if val == "__CLEAR__":
            updates[field_name] = ""
        elif val:
            updates[field_name] = val
        elif field_name in current:
            updates[field_name] = current[field_name]

    db.save_runtime_settings(updates)
    return {
        "ok": True,
        "configured_providers": ai_router.available_providers(db.get_runtime_settings()),
    }


@app.post("/api/test-ai")
async def test_ai_connection() -> dict[str, Any]:
    """Ping all configured AI providers to confirm keys and models are working."""
    saved = db.get_runtime_settings()
    configured = ai_router.available_providers(saved)
    if not configured:
        return {"ok": False, "results": [], "message": "No AI API keys configured yet. Add a free Gemini, Groq, or OpenRouter key."}
    results = await ai_router.test_providers(saved)
    any_ok = any(r["ok"] for r in results)
    return {"ok": any_ok, "results": results}


@app.get("/api/reports")
async def get_reports() -> dict[str, Any]:
    return {"reports": db.list_reports()}


@app.get("/api/reports/{report_id}")
async def get_report(report_id: int) -> dict[str, Any]:
    rep = db.get_report_by_id(report_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Report not found")
    return rep


@app.get("/api/reports/{report_id}/file")
async def get_report_file(report_id: int) -> FileResponse:
    """Serve the original PDF inline for native side-by-side reading in the UI."""
    rep = db.get_report_by_id(report_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Report not found")
    path = Path(rep["file_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Original report file not found on disk")
    media_type = (
        "application/pdf"
        if path.suffix.lower() == ".pdf"
        else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    return FileResponse(
        path=str(path),
        media_type=media_type,
        headers={"Content-Disposition": f'inline; filename="{path.name}"'},
    )


def _draw_similarity_highlights(page: fitz.Page, matches: list[dict[str, Any]]) -> None:
    """Draw Turnitin-style translucent highlight boxes and numbered source badges onto a PyMuPDF page."""
    for m in matches:
        text = (m.get("text") or "").strip()
        if not text:
            continue
        rgb = tuple(m.get("color_rgb", (0.957, 0.247, 0.369)))
        src_num = m.get("source_num", 1)

        # Search full passage first; if wrapped/hyphenated, search 6-word overlapping chunks
        rects = page.search_for(text)
        if not rects:
            words = text.split()
            chunk_size = 6
            step = 4
            for i in range(0, max(1, len(words) - chunk_size + 1), step):
                sub = " ".join(words[i : i + chunk_size])
                if len(sub) >= 16:
                    rects.extend(page.search_for(sub))

        if not rects:
            continue

        # Draw soft translucent highlight rectangles
        shape = page.new_shape()
        for r in rects:
            padded = fitz.Rect(r.x0 - 1.5, r.y0 - 1.0, r.x1 + 1.5, r.y1 + 1.0)
            shape.draw_rect(padded)
        shape.finish(color=rgb, fill=rgb, fill_opacity=0.28, stroke_opacity=0.0, width=0)
        shape.commit()

        # Draw a crisp Turnitin-style numbered pill badge [1] right beside the start of the matched passage
        first = rects[0]
        badge_x0 = max(6.0, first.x0 - 17.0)
        badge_rect = fitz.Rect(badge_x0, first.y0 - 1.0, badge_x0 + 14.5, first.y0 + 11.5)
        bshape = page.new_shape()
        bshape.draw_rect(badge_rect)
        bshape.finish(color=rgb, fill=rgb, fill_opacity=0.92, stroke_opacity=0.95, width=0.5)
        bshape.commit()
        page.insert_textbox(
            badge_rect,
            str(src_num),
            fontsize=7.5,
            fontname="helv",
            color=(1, 1, 1),
            align=fitz.TEXT_ALIGN_CENTER,
        )


@app.get("/api/reports/{report_id}/similarity-details")
def get_report_similarity_details(report_id: int) -> dict[str, Any]:
    """Return Turnitin-style matched passages & color-coded peer sources for a report (0 AI tokens)."""
    rep = db.get_report_by_id(report_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Report not found")
    path = Path(rep["file_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Original report file not found on disk")
    all_rows = db.list_reports_with_bodies()
    return analyze_report_similarities(rep, all_rows)


@app.get("/api/reports/{report_id}/page/{page_num}.png")
def get_report_page_image(
    report_id: int,
    page_num: int,
    dpi: int = Query(default=125, ge=72, le=220),
    highlight: bool = Query(default=False),
) -> Response:
    """Render an exact visual page of a PDF report as PNG (threadpool + LRU cached for instant display)."""
    rep = db.get_report_by_id(report_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Report not found")
    path = Path(rep["file_path"])
    if not path.exists() or path.suffix.lower() != ".pdf":
        raise HTTPException(status_code=404, detail="PDF file not available for visual page rendering")

    file_hash = str(rep.get("file_hash") or "")
    cache_key = (report_id, file_hash, page_num, dpi, highlight)
    if not highlight:
        with _CACHE_LOCK:
            cached = _PAGE_PNG_CACHE.get(cache_key)
            if cached is not None:
                _PAGE_PNG_CACHE.move_to_end(cache_key)
                return Response(
                    content=cached,
                    media_type="image/png",
                    headers={"Cache-Control": "private, max-age=3600"},
                )

    page_matches: list[dict[str, Any]] = []
    if highlight:
        sim = analyze_report_similarities(rep, db.list_reports_with_bodies())
        page_matches = sim.get("matches_by_page", {}).get(str(page_num), [])

    doc = fitz.open(str(path))
    try:
        if page_num < 1 or page_num > len(doc):
            raise HTTPException(status_code=404, detail=f"Page {page_num} out of range (1..{len(doc)})")
        page = doc[page_num - 1]
        if highlight and page_matches:
            _draw_similarity_highlights(page, page_matches)
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        img_bytes = pix.tobytes("png")
    finally:
        doc.close()

    if not highlight:
        with _CACHE_LOCK:
            _PAGE_PNG_CACHE[cache_key] = img_bytes
            _PAGE_PNG_CACHE.move_to_end(cache_key)
            while len(_PAGE_PNG_CACHE) > _MAX_PNG_CACHE:
                _PAGE_PNG_CACHE.popitem(last=False)

    cache_hdr = "no-store" if highlight else "private, max-age=3600"
    return Response(
        content=img_bytes,
        media_type="image/png",
        headers={"Cache-Control": cache_hdr},
    )


@app.get("/api/reports/{report_id}/content")
def get_report_content(report_id: int) -> dict[str, Any]:
    """Return clean readable pages/text of the report (fast text-only PDF read + LRU cache)."""
    rep = db.get_report_by_id(report_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Report not found")
    path = Path(rep["file_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Original report file not found on disk")

    file_hash = str(rep.get("file_hash") or "")
    cache_key = (report_id, file_hash)
    with _CACHE_LOCK:
        cached = _TEXT_CONTENT_CACHE.get(cache_key)
        if cached is not None:
            _TEXT_CONTENT_CACHE.move_to_end(cache_key)
            return cached

    if path.suffix.lower() == ".pdf":
        pdf = fitz.open(str(path))
        try:
            pages_out = []
            for idx, pg in enumerate(pdf, start=1):
                txt = (pg.get_text("text") or "").strip()
                pages_out.append(
                    {
                        "page_number": idx,
                        "text": txt,
                        "ocr_text": "",
                        "is_scanned": len(txt) < 120 and len(pg.get_images()) > 0,
                    }
                )
        finally:
            pdf.close()
        result: dict[str, Any] = {
            "id": rep["id"],
            "filename": path.name,
            "file_type": "pdf",
            "page_count": len(pages_out),
            "pages": pages_out,
        }
    else:
        doc = extract_document(path, run_ocr=False)
        result = {
            "id": rep["id"],
            "filename": doc.filename,
            "file_type": doc.file_type,
            "page_count": doc.page_count,
            "pages": [
                {
                    "page_number": p.page_number,
                    "text": p.text,
                    "ocr_text": p.ocr_text,
                    "is_scanned": p.is_scanned,
                }
                for p in doc.pages
            ],
        }

    with _CACHE_LOCK:
        _TEXT_CONTENT_CACHE[cache_key] = result
        _TEXT_CONTENT_CACHE.move_to_end(cache_key)
        while len(_TEXT_CONTENT_CACHE) > _MAX_TEXT_CACHE:
            _TEXT_CONTENT_CACHE.popitem(last=False)
    return result


@app.post("/api/upload-single")
async def upload_single_report(
    file: UploadFile = File(...),
    use_ai: bool = Query(default=True),
) -> dict[str, Any]:
    """Upload one individual report, mark it immediately, and return it for side-by-side reading."""
    fname = Path(file.filename or "report.pdf").name
    if Path(fname).suffix.lower() not in (".pdf", ".docx"):
        raise HTTPException(status_code=400, detail="Only .pdf and .docx reports are supported.")
    dest = settings.reports_path / fname
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)
    result = await process_single_report(dest, use_ai=use_ai, force_regrade=False)
    return result


@app.post("/api/reports/{report_id}/review")
async def save_review(report_id: int, payload: ReviewPayload) -> dict[str, Any]:
    overrides = {}
    for k in ("student_name", "index_number", "reference_number", "programme", "company_name", "training_period"):
        v = getattr(payload, k)
        if v is not None:
            overrides[k] = v
    updated = db.update_manual_review(
        report_id=report_id,
        manual_scores=payload.manual_scores,
        lecturer_notes=payload.lecturer_notes,
        reviewed=payload.reviewed,
        student_overrides=overrides,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Report not found")
    return updated


@app.post("/api/reports/{report_id}/mode")
async def set_report_mode(report_id: int, payload: ModePayload) -> dict[str, Any]:
    """Allow lecturer to manually switch a report between in_person, hybrid, and online_course."""
    try:
        updated = db.update_internship_mode(report_id, payload.internship_mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Report not found")
    return updated


@app.post("/api/reports/{report_id}/regrade")
async def regrade_single(report_id: int, use_ai: bool = Query(default=True)) -> dict[str, Any]:
    rep = db.get_report_by_id(report_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Report not found")
    path = Path(rep["file_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Original file missing at {path}")
    return await process_single_report(path, use_ai=use_ai, force_regrade=True)


@app.delete("/api/reports")
async def clear_all_reports_endpoint(delete_files: bool = Query(default=False)) -> dict[str, Any]:
    """Clear all marked reports from the database (optionally also deleting uploaded report files)."""
    if batch_state["running"]:
        raise HTTPException(status_code=409, detail="Cannot clear while a batch grading job is running.")
    cleared_count = db.clear_all_reports()
    _clear_render_caches()
    deleted_files = 0
    if delete_files:
        for p in settings.reports_path.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".pdf", ".docx"):
                try:
                    p.unlink()
                    deleted_files += 1
                except Exception:
                    pass
    return {"cleared_reports": cleared_count, "deleted_files": deleted_files}


@app.delete("/api/reports/{report_id}")
async def remove_report(report_id: int) -> dict[str, Any]:
    ok = db.delete_report(report_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Report not found")
    return {"deleted": True}


@app.post("/api/upload")
async def upload_reports(
    files: list[UploadFile] = File(...),
    use_ai: bool = Query(default=True),
) -> dict[str, Any]:
    saved_paths: list[Path] = []
    skipped: list[str] = []
    for f in files:
        fname = Path(f.filename or "report.pdf").name
        ext = Path(fname).suffix.lower()
        if ext == ".zip":
            tmp_zip = settings.reports_path / f"_tmp_{fname}"
            with open(tmp_zip, "wb") as out:
                shutil.copyfileobj(f.file, out)
            try:
                with zipfile.ZipFile(tmp_zip, "r") as zf:
                    for member in zf.infolist():
                        if member.is_dir():
                            continue
                        m_name = Path(member.filename).name
                        if m_name.startswith("~$") or m_name.startswith(".") or "__MACOSX" in member.filename:
                            continue
                        if Path(m_name).suffix.lower() in (".pdf", ".docx"):
                            dest = settings.reports_path / m_name
                            with zf.open(member, "r") as src, open(dest, "wb") as dst:
                                shutil.copyfileobj(src, dst)
                            saved_paths.append(dest)
            finally:
                tmp_zip.unlink(missing_ok=True)
            continue

        if ext not in (".pdf", ".docx"):
            skipped.append(fname)
            continue
        dest = settings.reports_path / fname
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)
        saved_paths.append(dest)

    if saved_paths:
        asyncio.create_task(_run_batch_job(saved_paths, use_ai=use_ai, force_regrade=False))

    return {
        "uploaded": [p.name for p in saved_paths],
        "skipped": skipped,
        "batch_started": bool(saved_paths),
    }


@app.post("/api/import-gdrive")
async def import_gdrive_endpoint(req: GDriveImportRequest) -> dict[str, Any]:
    """Download student reports from a shared Google Drive folder/file link and mark them."""
    if not req.url.strip():
        raise HTTPException(status_code=400, detail="Please paste a Google Drive folder or file link.")
    try:
        downloaded = await import_from_gdrive(
            url=req.url.strip(),
            dest_dir=settings.reports_path,
            gdrive_api_key=req.gdrive_api_key.strip(),
        )
    except (ValueError, PermissionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Google Drive import failed")
        raise HTTPException(
            status_code=502,
            detail=f"Could not download from Google Drive. Make sure the link is shared as 'Anyone with the link can view'. ({exc})",
        ) from exc

    if not downloaded:
        raise HTTPException(
            status_code=404,
            detail="No .pdf or .docx internship reports were found at that Google Drive link.",
        )

    asyncio.create_task(_run_batch_job(downloaded, use_ai=req.use_ai, force_regrade=False))
    return {
        "imported": [p.name for p in downloaded],
        "count": len(downloaded),
        "batch_started": True,
    }


@app.post("/api/import-gdrive-single")
async def import_gdrive_single_endpoint(req: GDriveImportRequest) -> dict[str, Any]:
    """Download ONE individual report from a shared Google Drive file/doc link, mark it, and return it to open immediately in the Reader."""
    if not req.url.strip():
        raise HTTPException(status_code=400, detail="Please paste a Google Drive file or Google Doc link.")
    try:
        downloaded = await import_from_gdrive(
            url=req.url.strip(),
            dest_dir=settings.reports_path,
            gdrive_api_key=req.gdrive_api_key.strip(),
        )
    except (ValueError, PermissionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Single Google Drive import failed")
        raise HTTPException(
            status_code=502,
            detail=f"Could not download from Google Drive. Make sure the file is shared as 'Anyone with the link → Viewer'. ({exc})",
        ) from exc

    if not downloaded:
        raise HTTPException(
            status_code=404,
            detail="No .pdf or .docx report was found at that Google Drive link.",
        )

    # Mark the first downloaded report immediately so the UI can jump straight into the Side-by-Side Reader
    primary_file = downloaded[0]
    result = await process_single_report(primary_file, use_ai=req.use_ai, force_regrade=False)
    # If the user pasted a Drive folder with extra files, queue the rest in the background too
    if len(downloaded) > 1:
        asyncio.create_task(_run_batch_job(downloaded[1:], use_ai=req.use_ai, force_regrade=False))
    return result


@app.post("/api/retry-failed")
async def retry_failed_reports() -> dict[str, Any]:
    """Re-run AI grading ONLY on reports currently in 'error' or 'deterministic_only' status."""
    if batch_state["running"]:
        return {"started": False, "message": "A batch job is already running.", "count": 0}
    failed = [
        Path(r["file_path"])
        for r in db.list_reports()
        if r["status"] in ("error", "deterministic_only") and Path(r["file_path"]).exists()
    ]
    if not failed:
        return {"started": False, "message": "No failed or ungraded reports to retry.", "count": 0}
    asyncio.create_task(_run_batch_job(failed, use_ai=True, force_regrade=True))
    return {"started": True, "count": len(failed)}


@app.post("/api/scan-folder")
async def scan_folder(req: BatchRequest) -> dict[str, Any]:
    """Scan the mounted ./reports folder and grade all PDF/DOCX reports."""
    if batch_state["running"]:
        return {"started": False, "message": "A batch job is already running.", "batch": batch_state}

    files = sorted(
        p
        for p in settings.reports_path.rglob("*")
        if p.is_file() and p.suffix.lower() in (".pdf", ".docx") and not p.name.startswith("~$")
    )
    if not files:
        return {
            "started": False,
            "message": f"No .pdf or .docx files found in {settings.reports_path}",
            "count": 0,
        }

    asyncio.create_task(_run_batch_job(files, use_ai=req.use_ai, force_regrade=req.force_regrade))
    return {"started": True, "count": len(files)}


async def _run_batch_job(files: list[Path], use_ai: bool, force_regrade: bool) -> None:
    async with _batch_lock:
        batch_state["running"] = True
        batch_state["total"] = len(files)
        batch_state["completed"] = 0
        batch_state["errors"] = []
        batch_state["current_file"] = ""
        try:
            for fpath in files:
                batch_state["current_file"] = fpath.name
                try:
                    await process_single_report(fpath, use_ai=use_ai, force_regrade=force_regrade)
                except Exception as exc:
                    logger.exception("Error processing %s", fpath.name)
                    batch_state["errors"].append(f"{fpath.name}: {exc}")
                batch_state["completed"] += 1
        finally:
            batch_state["running"] = False
            batch_state["current_file"] = ""


@app.get("/api/export/excel")
async def download_excel() -> FileResponse:
    reports = db.list_reports()
    out_path = export_excel(reports)
    return FileResponse(
        path=str(out_path),
        filename=out_path.name,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.get("/api/export/csv", response_class=PlainTextResponse)
async def download_csv() -> PlainTextResponse:
    reports = db.list_reports()
    csv_text = export_csv_string(reports)
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=KNUST_Internship_Marks.csv"},
    )
