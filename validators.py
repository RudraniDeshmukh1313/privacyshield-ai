"""
PrivacyShield AI - Input Validation and Security Utilities
Protects against path traversal, unverified file types, corrupted files, and file size overruns.
"""

import os
import uuid
from pathlib import Path
from typing import Tuple, Optional
import config

class SecurityValidationError(ValueError):
    """Raised when an uploaded file fails security or integrity checks."""
    pass


def sanitize_filename(filename: str) -> str:
    """
    Strips directory traversal sequences and retains only safe characters.
    """
    if not filename:
        return f"file_{uuid.uuid4().hex[:8]}"
    
    # Take basename only to prevent directory traversal
    base = os.path.basename(filename)
    safe_chars = [c for c in base if c.isalnum() or c in ("-", "_", ".")]
    cleaned = "".join(safe_chars).strip(".")
    if not cleaned:
        return f"file_{uuid.uuid4().hex[:8]}"
    return cleaned


def create_safe_temp_path(original_filename: str, suffix_override: Optional[str] = None) -> Path:
    """
    Generates an unpredictable temporary file path in the application temp directory.
    """
    clean_name = sanitize_filename(original_filename)
    ext = suffix_override if suffix_override else Path(clean_name).suffix
    random_prefix = uuid.uuid4().hex
    safe_filename = f"{random_prefix}_{clean_name}"
    if suffix_override and not safe_filename.endswith(ext):
        safe_filename = f"{Path(safe_filename).stem}{ext}"
    return config.TEMP_DIR / safe_filename


def validate_file_size(file_bytes: bytes, max_allowed: int, file_category: str = "File") -> None:
    """
    Validates that file content does not exceed maximum allowed size.
    """
    size = len(file_bytes)
    if size == 0:
        raise SecurityValidationError(f"{file_category} is empty (0 bytes).")
    if size > max_allowed:
        mb_size = size / (1024 * 1024)
        mb_max = max_allowed / (1024 * 1024)
        raise SecurityValidationError(
            f"{file_category} size ({mb_size:.1f} MB) exceeds maximum allowed limit ({mb_max:.1f} MB)."
        )


def validate_image_file(filename: str, file_bytes: bytes) -> Tuple[bool, str]:
    """
    Validates image extension, file size, and decodability.
    """
    clean_name = sanitize_filename(filename)
    ext = Path(clean_name).suffix.lower()
    
    if ext not in config.SUPPORTED_IMAGE_EXTS:
        return False, f"Unsupported image format '{ext}'. Allowed: {', '.join(sorted(config.SUPPORTED_IMAGE_EXTS))}"
    
    try:
        validate_file_size(file_bytes, config.MAX_IMAGE_SIZE_BYTES, "Image")
    except SecurityValidationError as e:
        return False, str(e)
    
    # Verify image integrity via Pillow
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()
        return True, "Valid image"
    except Exception as e:
        return False, f"Image file is corrupted or unreadable: {str(e)}"


def validate_document_file(filename: str, file_bytes: bytes) -> Tuple[bool, str]:
    """
    Validates document extension and integrity for PDF, DOCX, and images.
    """
    clean_name = sanitize_filename(filename)
    ext = Path(clean_name).suffix.lower()
    
    if ext not in config.SUPPORTED_DOC_EXTS:
        return False, f"Unsupported document format '{ext}'. Allowed: {', '.join(sorted(config.SUPPORTED_DOC_EXTS))}"
    
    try:
        validate_file_size(file_bytes, config.MAX_DOC_SIZE_BYTES, "Document")
    except SecurityValidationError as e:
        return False, str(e)
    
    if ext == ".pdf":
        try:
            import pymupdf
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
            page_count = len(doc)
            doc.close()
            if page_count == 0:
                return False, "PDF document contains no pages."
            return True, f"Valid PDF ({page_count} pages)"
        except Exception as e:
            return False, f"PDF document is corrupted or password protected: {str(e)}"
            
    elif ext == ".docx":
        try:
            import io
            import docx
            doc = docx.Document(io.BytesIO(file_bytes))
            return True, "Valid DOCX document"
        except Exception as e:
            return False, f"DOCX document is corrupted or invalid: {str(e)}"
            
    else:
        # Image-based document
        return validate_image_file(filename, file_bytes)


def validate_video_file(filename: str, file_bytes: bytes) -> Tuple[bool, str]:
    """
    Validates video extension and size.
    """
    clean_name = sanitize_filename(filename)
    ext = Path(clean_name).suffix.lower()
    
    if ext not in config.SUPPORTED_VIDEO_EXTS:
        return False, f"Unsupported video format '{ext}'. Allowed: {', '.join(sorted(config.SUPPORTED_VIDEO_EXTS))}"
    
    try:
        validate_file_size(file_bytes, config.MAX_VIDEO_SIZE_BYTES, "Video")
    except SecurityValidationError as e:
        return False, str(e)
    
    return True, "Valid video file format and size"


def safe_cleanup_file(file_path: Optional[Path]) -> None:
    """
    Safely deletes a temporary file without throwing exceptions if it's already gone.
    """
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError:
            pass
