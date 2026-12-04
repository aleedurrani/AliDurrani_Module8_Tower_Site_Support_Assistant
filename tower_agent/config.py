"""Central configuration: paths, model names, limits."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env", override=False)

# Accept GEMINI_API_KEY as an alias
if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

# ---- data locations (override the root with TOWER_DATA_DIR) -------------------------------------
DATA_ROOT = Path(os.getenv("TOWER_DATA_DIR") or PROJECT_DIR / "Tower_Site_Workshop").resolve()
KB_DIR = DATA_ROOT / "knowledge_base"
SITE_REGISTER_CSV = DATA_ROOT / "data" / "site_register.csv"
INCIDENT_CSV = DATA_ROOT / "data" / "incident_history.csv"
CATALOGUE_JSON = DATA_ROOT / "data" / "artifact_catalogue.json"
IMAGES_DIR = DATA_ROOT / "images"
UPLOAD_DIR = PROJECT_DIR / "uploads"          # photos uploaded in the UI (validated, re-encoded as PNG)

# ---- models --------------------------------------------------------------------------------------
CHAT_MODEL = os.getenv("TOWER_CHAT_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("TOWER_EMBED_MODEL", "models/gemini-embedding-001")
RERANK_MODEL = os.getenv("TOWER_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")

# ---- limits --------------------------------------------------------------------------------------
MAX_AGENT_STEPS = int(os.getenv("TOWER_MAX_STEPS", "16"))   # LangGraph recursion limit (bounded execution)
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
RETRIEVAL_CANDIDATES = 8                                      # per retriever, before fusion + rerank

KNOWN_MODELS = ("NS-200", "NS-220", "GL-100")

WINDOWS_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def configure_tesseract() -> None:
    """Point pytesseract at the Tesseract binary (env TESSERACT_CMD, PATH, or the default Windows path)."""
    import pytesseract

    custom = os.getenv("TESSERACT_CMD")
    if custom:
        pytesseract.pytesseract.tesseract_cmd = custom
    elif shutil.which("tesseract") is None and Path(WINDOWS_TESSERACT).exists():
        pytesseract.pytesseract.tesseract_cmd = WINDOWS_TESSERACT
