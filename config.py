"""
PrivacyShield AI - Central Configuration Module
Defines paths, model thresholds, supported formats, and privacy defaults.
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TEMP_DIR = BASE_DIR / "temp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES_DIR = BASE_DIR / "sample_data"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

# Cache directories (to avoid permission errors on restricted environments)
CACHE_DIR = BASE_DIR / ".cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(CACHE_DIR / "matplotlib")
os.environ["YOLO_CONFIG_DIR"] = str(CACHE_DIR / "ultralytics")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

# SSL Certificate for model downloading
try:
    import certifi
    os.environ["SSL_CERT_FILE"] = certifi.where()
except ImportError:
    pass

# Model Paths
MEDIAPIPE_FACE_MODEL = MODELS_DIR / "blaze_face_short_range.tflite"
YUNET_FACE_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
YOLO_WEIGHTS_PATH = MODELS_DIR / "yolov8n.pt"
EASYOCR_MODEL_DIR = MODELS_DIR / "easyocr"
EASYOCR_MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Detection Thresholds
DEFAULT_FACE_CONFIDENCE = float(os.getenv("FACE_CONFIDENCE", "0.45"))
DEFAULT_PLATE_CONFIDENCE = float(os.getenv("PLATE_CONFIDENCE", "0.35"))
DEFAULT_OCR_CONFIDENCE = float(os.getenv("OCR_CONFIDENCE", "0.40"))
DEFAULT_PII_SCORE_THRESHOLD = float(os.getenv("PII_SCORE_THRESHOLD", "0.50"))

# Redaction Defaults
DEFAULT_REDACTION_METHOD = "blur"  # "blur", "pixelate", "solid"
DEFAULT_BLUR_STRENGTH = 35         # Kernel size (must be odd)
DEFAULT_PIXELATE_SIZE = 16         # Block size
DEFAULT_MASK_COLOR = (0, 0, 0)      # Solid color (BGR / RGB)
DEFAULT_PADDING_PERCENT = 0.15     # 15% bounding box margin expansion
CONSERVATIVE_PADDING_PERCENT = 0.30 # 30% margin in conservative privacy mode

# Video Processing Defaults
DEFAULT_DETECTION_INTERVAL = 5     # Run heavy detectors every N frames
MAX_VIDEO_DIMENSION = 1920          # Max processing width/height
DEFAULT_VIDEO_CODEC = "mp4v"

# File Upload Limits (in bytes)
MAX_IMAGE_SIZE_BYTES = 25 * 1024 * 1024    # 25 MB
MAX_DOC_SIZE_BYTES = 50 * 1024 * 1024      # 50 MB
MAX_VIDEO_SIZE_BYTES = 200 * 1024 * 1024   # 200 MB

# Whitelisted File Extensions
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SUPPORTED_DOC_EXTS = {".pdf", ".docx", ".png", ".jpg", ".jpeg"}
SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}

# Supported PII Entities
PII_ENTITIES = [
    "PERSON",
    "PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "LOCATION",
    "DATE_TIME",
    "US_SSN",
    "US_PASSPORT",
    "US_DRIVER_LICENSE",
    "CREDIT_CARD",
    "IBAN_CODE",
    "AADHAAR_NUMBER",
    "PAN_NUMBER"
]
