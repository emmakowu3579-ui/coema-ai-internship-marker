# COEMA-AI — Token-Smart Internship Report Marking Assistant

[![CI — Lint, Security, Pytest & Docker](https://github.com/emmakowu3579-ui/coema-ai-internship-marker/actions/workflows/ci.yml/badge.svg)](https://github.com/emmakowu3579-ui/coema-ai-internship-marker/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A production-ready, containerized, human-in-the-loop AI marking platform built for **University Internship & Industrial Training Reports** using the **Calibrated C.O.E.MA Marking Scheme** (`100%`).

Designed to run reliably on **free-tier AI quotas** by combining **zero-token local document forensics, OCR, and Turnitin-style similarity highlighting** with **section-aware compression** and a **resilient multi-provider AI router**.

---

## Core Capabilities

### 1. Hybrid Zero-Token Pre-Audit (40–90% Token Savings)
- **Student Metadata Extraction**: Extracts Student Name, Index Number, Reference Number, Programme, Host Facility, Academic Year, and Training Period — then verifies them inside the single AI call.
- **Direct Embedded-Photo OCR (`Tesseract`) & Stamp/Signature Verification**: Automatically detects phone-photographed **KNUST `CoE-VACT` Vacation Training Log Sheets**, **Supervisor Appraisal Forms**, and **Online Course / Industry Certificates** (including AWS Certified, Coursera, Udemy, Credly, etc.), and performs zero-token local CV verification for **official colored stamps and ink signatures** on scanned forms.
- **Zero-Token PII & Clinical Privacy Redaction**: Masks student names, index/reference numbers, emails, phone numbers, Ghana Card IDs, and labeled patient/folder IDs **before** calling external free-tier LLMs, while keeping real student records strictly local in SQLite.
- **3-Track Placement Classification**: Distinguishes **In-Person**, **Hybrid**, and **Online Course (Exempt)** reports using a physical-forms override + cover/intro analysis + AI confirmation, plus a **1-click Lecturer Track Toggle** in the UI.
- **AI-Generated Document Forensics**: Flags whole-document AI templates (repeating student-name running headers, scripted PDF generators like Ghostscript/ReportLab/WeasyPrint, heavy em-dash `—` overuse, web-AI zero-width spaces, and raw Markdown leakage) and applies an automatic **Expression ≤ 4.0/10** cap.
- **Turnitin-Style Cross-Report Similarity Highlighter (0 Tokens)**: Compares passages across all reports in the batch (ignoring KNUST boilerplate) and renders **toggleable translucent colored highlight boxes** with numbered source badges directly onto the original PDF pages and Clean Text view, plus one-click page jump chips.
- **IEEE Referencing & Layout Audit**: Handles decimal/trailing-period headings (`6.0 REFERENCES`, `5.0 REFERENCES.`), multi-line IEEE entries, 1:1 citation matching, sequential Figure/Table captions, corrupted/blacked-out visual blocks, and table-to-text ratios.

### 2. Resilient Free-Tier Multi-Provider AI Router
- **Single Structured JSON Call** per report using strict Gemini `responseSchema`, trailing-comma JSON repair, automatic network-error retries (`httpx.RequestError` + `5xx`), and seamless fallback:
  - **Google Gemini (Free Tier)**: `gemini-3.5-flash-lite` → `gemini-3.8-flash` → `gemini-3.5-flash` → `gemini-3.1-flash-lite`
  - **Groq (Free Tier)**: `llama-3.3-70b-versatile`
  - **OpenRouter (Free Models)**: `openrouter/free`
- **Lecturer-to-Lecturer Marking Brief**: Generates Examiner-facing rationales, **Examiner’s 5-Point Rapid Audit Checklist**, live **High Rigor / Partial / Lazy-Flawed** band pills, and programmatic **Hard Anti-Summary Ceilings** (`Activities ≤ 13.5/30`, `Results ≤ 7.5/20` strictly for truly lazy table dumps/rehashes).
- **SHA-256 SQLite Cache**: Unchanged files are never re-graded or charged tokens twice.

### 3. Minimalist Frosted-Glass Studio & Batch Workflow
- **Batch Upload**: Multi-file upload, folder picker, **`.zip` archive upload** (great for private Google Drive folders), **Google Drive Link import**, and `./reports` folder scan.
- **Side-by-Side Glass Studio**: Read exact visual PDF pages (zoomable PNG rendering that works in every browser & webview) alongside tactile `−`/`+` steppers, smooth sliders, live AI deltas, **Retry Failed**, **Clear All**, and **2-Tab KNUST Excel Marksheet (`.xlsx`) & CSV export**.

---

## Getting Started (Choose Your Setup Path)

| Setup Path | Best For | What You Need Installed |
|---|---|---|
| **Path 1 — GitHub Codespaces** | Zero local setup (runs in your browser) | Only a free GitHub account (nothing installed locally) |
| **Path 2 — 1-Click Local Launcher** | Fresh PC with **no Docker & no libraries** | Only Python 3.10+ (auto-installs all libraries & opens browser) |
| **Path 3 — Docker Compose *(Recommended)*** | Most reliable local run with full OCR | Docker Desktop + Git |
| **Path 4 — Manual Python `.venv`** | Developers customizing code locally | Git + Python 3.10+ + Tesseract OCR |

> **Free AI Key Needed (for all paths — no credit card required):**  
> Grab at least one free API key before grading:
> - **Google Gemini (Recommended Primary):** https://aistudio.google.com/apikey
> - **Groq (Fast Secondary Failover):** https://console.groq.com/keys
> - **OpenRouter (Free Fallback):** https://openrouter.ai/keys

---

### Path 1 — Zero Install (Run in GitHub Codespaces)
No Docker, no Python, no libraries, and no Git needed on your computer:
1. Open https://github.com/emmakowu3579-ui/coema-ai-internship-marker (or your fork).
2. Click the green **`<> Code`** button → **Codespaces** tab → **Create codespace on main**.
3. Wait ~1–2 minutes while `.devcontainer/devcontainer.json` automatically installs Python 3.11, Tesseract OCR, all libraries, and Docker-in-Docker.
4. In the Codespaces terminal, start the server using **either**:
   - **Instant start (fastest):**
     ```bash
     uvicorn app.main:app --host 0.0.0.0 --port 8000
     ```
   - **OR Docker Compose (also supported inside Codespaces):**
     ```bash
     docker compose up --build -d
     ```
5. Click the **"Open in Browser"** popup for port `8000` (or open the **Ports** tab → port `8000`).

---

### Path 2 — Fresh PC (No Docker, No Libraries, No Git)
If you do not have Docker or any Python packages installed:
1. **Install Python 3.11** from https://www.python.org/downloads/  
   *(Windows users: tick **"Add python.exe to PATH"** at the bottom of the installer!)*
2. **Download the project:** Click **`<> Code`** → **Download ZIP** on GitHub and extract the folder. *(Or fork & `git clone` if you have Git.)*
3. **Run the 1-click launcher** — it automatically creates an isolated `.venv`, installs every library from `requirements.txt`, prepares `.env`, starts the server, and opens the Web Studio in your browser:
   - **Windows:** Double-click **`run_local.bat`**
   - **macOS / Linux:**
     ```bash
     chmod +x run_local.sh
     ./run_local.sh
     ```
   *(First run installs libraries in ~1–2 minutes; every launch after that starts in ~2 seconds.)*
4. *(Optional — only needed for phone-photographed log sheets/appraisal forms)* Install **Tesseract OCR**:
   - **Windows:** `winget install UB-Mannheim.TesseractOCR`
   - **macOS:** `brew install tesseract`
   - **Ubuntu / Debian:** `sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-eng`

---

### Path 3 — Fork, Clone & Run with Docker Compose (Recommended)
Everything (Python 3.11, PyMuPDF, Tesseract OCR, FastAPI) is bundled inside one container:

1. Click **Fork** at the top-right of https://github.com/emmakowu3579-ui/coema-ai-internship-marker, then clone your fork:
   ```bash
   git clone https://github.com/<your-username>/coema-ai-internship-marker.git
   cd coema-ai-internship-marker
   ```
   *(Optional)* Track upstream updates:
   ```bash
   git remote add upstream https://github.com/emmakowu3579-ui/coema-ai-internship-marker.git
   ```
2. *(Optional)* Pre-configure keys in `.env` (or skip and enter keys directly in the Web UI):
   ```bash
   cp .env.example .env          # macOS / Linux
   Copy-Item .env.example .env   # Windows PowerShell
   ```
3. Build and launch the container:
   ```bash
   docker compose up --build -d
   docker compose ps
   ```
   Open **http://localhost:8000** in your browser.  
   To view logs or stop: `docker compose logs -f coema-ai` / `docker compose down`.

---

### Path 4 — Manual Python Virtual Environment (Developers)
```bash
git clone https://github.com/<your-username>/coema-ai-internship-marker.git
cd coema-ai-internship-marker
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install --upgrade pip && pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Open **http://localhost:8000** in your browser.

---

### First-Run Verification & Grading Workflow
1. Open **http://localhost:8000** (or your Codespaces forwarded port `8000` URL).
2. Click **AI Keys** in the top bar, paste 1–3 free API keys, and click **Save Keys** *(skipped if you already populated `.env`)*.
3. Click **Test AI** in the header — confirm a green `OK` latency badge appears for each configured provider.
4. Load reports using any of the 4 supported inputs:
   - **Upload Reports:** Select `.pdf`, `.docx`, or a `.zip` archive of reports.
   - **Import Google Drive:** Paste a public Drive folder/file link (or download a private folder as `.zip` and upload it).
   - **Drop into `./reports`:** Copy `.pdf`/`.docx` files into the local `reports/` folder and click **Scan Folder**.
   - **Read Single Report:** Quickly inspect & grade one local file or Drive link.
5. Open any graded report in the **Side-by-Side Glass Studio** to inspect visual PDF pages, toggle **Highlight Similarities**, adjust criterion sliders or Track (`In-Person | Hybrid | Online Course`), and export the final **Excel (`.xlsx`)** or **CSV** marksheet.

> **Privacy Note:** `.env`, `data/`, `exports/`, and student reports inside `reports/` are strictly ignored by `.gitignore` and blocked by CI so your API keys and student files are never committed to Git.

---

## Data Privacy & Security Best Practices

Student internship reports contain personally identifiable information (student IDs, signatures, supervisor appraisals) and—for healthcare/clinical placements—may risk exposing clinical data. Handle all submissions with strict confidentiality under institutional policies and **Ghana's Data Protection Act, 2012 (Act 843)**:

1. **Keep Student Google Drive Folders Private:**  
   **Never** set a Google Drive folder containing student internship reports to *"Anyone with the link can view"* just to import by URL. Instead, keep the folder **private**, download the folder as a `.zip` while signed into your institutional Google account, and upload the `.zip` locally via **Upload Reports**.
2. **Clear All & Delete Local Student Reports After Marking:**  
   Once you have exported and safely archived your final `.xlsx`/`.csv` marksheet—especially when running on a **shared department or lab computer**:
   - Click **Clear All** in the Web UI to wipe all student records, grades, and cached text from `data/grades.db` *(your saved AI API keys remain intact)*.
   - **Delete all local student `.pdf`/`.docx` files from `./reports/`** (keep only `reports/README.txt`) and remove temporary marksheets from `./exports/` after archiving them securely.
3. **Automatic PII Redaction Before Cloud AI Calls (Enabled by Default):**  
   `PII_REDACTION_ENABLED=true` automatically masks student names, index/reference numbers, emails, phone numbers, Ghana Card IDs, and labeled clinical/patient IDs (`[STUDENT_NAME]`, `[INDEX_NUMBER]`, `[CLINICAL_ID_REDACTED]`) before sending compressed excerpts to free-tier Gemini, Groq, or OpenRouter APIs. Real student details stay strictly local in SQLite.
4. **Localhost-Only Access (`127.0.0.1:8000`):**  
   Both `docker-compose.yml` (`127.0.0.1:8000:8000`) and the local launchers bind strictly to localhost so student files and marks are never exposed over campus Wi-Fi or LAN.
5. **Distribute the Student Preparation Guide Before Submission:**  
   Share [`BMED_Student_Report_Preparation_Guide.docx`](BMED_Student_Report_Preparation_Guide.docx) with students so they export searchable PDFs, scan upright/signed/stamped KNUST forms cleanly, attach clear certificates, and **exclude all patient names, hospital folder numbers, and identifiable clinical photos**.

---

### Troubleshooting
- **Port `8000` is already in use:** In `docker-compose.yml`, change `"8000:8000"` to `"8080:8000"` (or run `uvicorn app.main:app --port 8080`) and visit `http://localhost:8080`.
- **Docker permission error on native Linux bind mounts (`./data` or `./reports`):** Run `mkdir -p data exports reports && chmod 777 data exports reports` before `docker compose up --build -d` *(handled automatically in GitHub Codespaces by `.devcontainer/devcontainer.json`)*.
- **OCR skipped when running without Docker on Windows:** Confirm `tesseract --version` works in a new terminal, or set `ENABLE_OCR=false` in `.env` if you only grade digital text PDFs.
- **Want a fresh slate without losing your API keys:** Use the **Clear All** button in the Web UI (preserves saved API keys while removing all graded reports from SQLite).

---

## Testing, Linting & CI/CD

GitHub Actions automatically runs on every push and pull request (`.github/workflows/ci.yml`):
1. **Privacy & Secret Guard**: Blocks commits containing student reports (`reports/*.pdf|docx|zip`), `data/`, `exports/`, or `.env`.
2. **Lint & Security**: `ruff check` + `bandit -r app -ll`.
3. **Automated Pytest Suite**: Full offline unit & integration tests with coverage (`pytest --cov=app`).
4. **Docker Smoke Test**: Builds the hardened non-root container and verifies `GET /api/health` returns `200 OK`.
5. **Release CD (`.github/workflows/release-docker.yml`)**: Pushing a version tag (`git tag v2.0.0 && git push --tags`) builds and publishes the Docker image to GitHub Container Registry (`ghcr.io`).

### Run Checks Locally
```bash
pip install -r requirements-dev.txt
ruff check app tests
bandit -r app -ll
pytest --cov=app --cov-report=term-missing
```

---

## Project Structure
```text
├── app/
│   ├── config.py           # Settings & C.O.E.MA rubric bands
│   ├── database.py         # SQLite cache, settings, migrations & overrides
│   ├── extractor.py        # PDF/DOCX extraction, embedded-photo OCR & forensics
│   ├── deterministic.py    # Zero-token rubric audit, 3-mode Track & AI forensics
│   ├── compressor.py       # Section-aware digest builder (40-90% token savings)
│   ├── similarity.py       # Turnitin-style 6-word shingle passage matcher
│   ├── llm_router.py       # Multi-provider AI router with strict JSON & failover
│   ├── privacy.py          # Zero-token PII & clinical-ID redaction before LLM calls
│   ├── grader.py           # End-to-end hybrid grading orchestrator
│   ├── gdrive.py           # Google Drive folder/file/Docs importer
│   ├── exporter.py         # 2-tab KNUST Excel (.xlsx) & CSV marksheet exporter
│   ├── main.py             # FastAPI backend, visual PDF renderer & batch worker
│   └── static/index.html   # Minimalist frosted-glass Dashboard & Studio UI
├── scripts/
│   └── bootstrap_and_run.py # Cross-platform zero-dependency local bootstrapper
├── tests/                  # Automated offline pytest suite
├── .devcontainer/          # GitHub Codespaces 1-click zero-install config
├── .github/workflows/      # GitHub Actions CI & GHCR Docker release CD
├── BMED_Student_Report_Preparation_Guide.docx # Distributable student OCR & privacy handout
├── run_local.bat           # Windows 1-click local launcher (no Docker needed)
├── run_local.sh            # macOS/Linux 1-click local launcher (no Docker needed)
├── Dockerfile              # Non-root Python 3.11 + Tesseract OCR + HEALTHCHECK
└── docker-compose.yml
```
