"""Application configuration and KNUST BMED High-Rigor C.O.E.MA marking rubric definitions."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Free-tier AI provider credentials
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    openrouter_api_key: str = ""
    openrouter_model: str = "openrouter/free"

    provider_order: str = "gemini,groq,openrouter"

    # Token budget, privacy & rate-limiting
    max_llm_input_chars: int = 14500
    rate_limit_delay_seconds: float = 4.0
    enable_ocr: bool = True
    pii_redaction_enabled: bool = True
    auth_enabled: bool = True

    # Storage paths
    reports_dir: str = "./reports"
    data_dir: str = "./data"
    exports_dir: str = "./exports"

    @property
    def reports_path(self) -> Path:
        p = Path(self.reports_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def data_path(self) -> Path:
        p = Path(self.data_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def exports_path(self) -> Path:
        p = Path(self.exports_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def db_path(self) -> Path:
        return self.data_path / "grades.db"

    @property
    def ordered_providers(self) -> list[str]:
        return [p.strip().lower() for p in self.provider_order.split(",") if p.strip()]


# Updated KNUST Final-Year Biomedical Engineering (BMED) Marking Scheme (Total = 100%)
# Source: BMED_Internship_Marking_Scheme.docx
RUBRIC = {
    "content_title": {
        "label": "A. Title Page & Metadata Integrity",
        "max_marks": 5.0,
        "category": "CONTENT",
        "bands": {"high": [4.0, 5.0], "partial": [2.0, 3.5], "low": [0.0, 1.5]},
        "description": (
            "Exact, descriptive title identifying host facility & training context; complete, error-free "
            "student name, index number, BSc. Biomedical Engineering programme, department/college, "
            "academic year, and training dates; clean layout."
        ),
    },
    "content_intro": {
        "label": "B. Introduction, Purpose & Domain Context",
        "max_marks": 10.0,
        "category": "CONTENT",
        "bands": {"high": [8.0, 10.0], "partial": [4.5, 7.5], "low": [0.0, 4.0]},
        "description": (
            "States KNUST College of Engineering vacation training purpose; situates host hospital/workshop/"
            "medtech firm/lab in real operational context; specific measurable BMED objectives aligned with body. "
            "Penalizes generic AI platitudes."
        ),
    },
    "content_activities": {
        "label": "C. Detailed Internship Activities",
        "max_marks": 30.0,
        "category": "CONTENT",
        "bands": {"high": [24.0, 30.0], "partial": [14.0, 23.5], "low": [0.0, 13.5]},
        "anti_summary_cap": 13.5,
        "description": (
            "Substantive narrative with clear weekly progression; distinguishes facility operations from personal "
            "hands-on work; explains technical mechanisms, fault isolation, calibration/testing procedures, "
            "safety/infection/electrical standards, and skills acquired. HARD CAP <=13.5/30 if table-only or one-line summaries."
        ),
    },
    "content_results": {
        "label": "D. Results, Technical Findings & Observations",
        "max_marks": 20.0,
        "category": "CONTENT",
        "bands": {"high": [16.0, 20.0], "partial": [8.0, 15.5], "low": [0.0, 7.5]},
        "anti_summary_cap": 7.5,
        "description": (
            "Analytical synthesis of technical outcomes, test/calibration checks, equipment downtime/fault patterns, "
            "or clinical/workflow constraints; root causes, significance, and honest limitations. "
            "HARD CAP <=7.5/20 if rehashing weekly logs or listing generic skills gained."
        ),
    },
    "organisation": {
        "label": "E. Organisation, Visual Evidence & Layout",
        "max_marks": 15.0,
        "category": "ORGANISATION",
        "bands": {"high": [12.0, 15.0], "partial": [6.5, 11.5], "low": [0.0, 6.0]},
        "description": (
            "Logical hierarchy, purposeful figures/tables legibly sized without distortion, sequential captions "
            "(Figure 1, 2...; Table 1, 2...) explicitly referenced and discussed in prose, consistent alignment; "
            "penalizes tables replacing prose and corrupted/blacked-out visual blocks."
        ),
    },
    "expression": {
        "label": "F. Expression, Technical Voice & Academic Integrity",
        "max_marks": 10.0,
        "category": "EXPRESSION",
        "bands": {"high": [8.0, 10.0], "partial": [4.5, 7.5], "low": [0.0, 4.0]},
        "description": (
            "Crisp, precise engineering prose, strong grammar/spelling, authentic voice grounded in site work; "
            "penalizes both careless writing and smooth ungrounded AI filler that fails the Swap Test."
        ),
    },
    "mechanical_accuracy": {
        "label": "G. Mechanical Accuracy & Completeness",
        "max_marks": 5.0,
        "category": "MECH. ACCURACY",
        "bands": {"high": [4.0, 5.0], "partial": [2.0, 3.5], "low": [0.0, 1.5]},
        "description": (
            "PRE-MARKING GATE: Signed/stamped Vacation Training Log Sheets and Supervisor Appraisal Form attached; "
            "full consistency across dates, week counts, TOC, cross-references, and zero contradictions with log sheets."
        ),
    },
    "conclusion": {
        "label": "H. Conclusion",
        "max_marks": 3.0,
        "category": "CONCLUSION",
        "bands": {"high": [2.5, 3.0], "partial": [1.0, 2.0], "low": [0.0, 0.5]},
        "description": (
            "Concise, coherent synthesis grounded in actual internship experience and technical growth; "
            "realistic takeaways/recommendations without unsubstantiated claims."
        ),
    },
    "reference": {
        "label": "I. References — IEEE Style",
        "max_marks": 2.0,
        "category": "REFERENCE",
        "bands": {"high": [1.5, 2.0], "partial": [0.5, 1.0], "low": [0.0, 0.0]},
        "description": (
            "Strict IEEE numbered citations ([#]) and reference list (standards, manuals, datasheets, articles) "
            "with 1:1 matching between in-text citations and reference list."
        ),
    },
}

EXAMINER_CHECKLIST_ITEMS = [
    ("narrative_vs_table", "Narrative vs. Table Check"),
    ("mechanism_verification", "Mechanism & Verification Check"),
    ("generic_ai_padding", "Generic / AI-Padding ('Swap') Check"),
    ("logbook_appraisal_audit", "Logbook & Appraisal Audit"),
    ("visual_ieee_citation", "Visual & IEEE Citation Check"),
]

TOTAL_MAX_MARKS = sum(item["max_marks"] for item in RUBRIC.values())  # 100.0

settings = Settings()
