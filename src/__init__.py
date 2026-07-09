"""PressMint OCR pipeline: PeroOCR layout segmentation + GLM-OCR text recognition."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PERO_CONFIG = PROJECT_ROOT / 'config' / 'pero_ocr.ini'
GLM_LOCAL_DIR = PROJECT_ROOT / 'models' / 'glm-ocr'
GLM_HUB_ID = 'zai-org/GLM-OCR'
RESULTS_DIR = PROJECT_ROOT / 'results'


def default_glm_model():
    """Local snapshot if present (offline-capable), otherwise the HF Hub id."""
    return str(GLM_LOCAL_DIR) if (GLM_LOCAL_DIR / 'config.json').exists() else GLM_HUB_ID
