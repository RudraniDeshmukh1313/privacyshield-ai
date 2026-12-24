"""
Unit tests for PrivacyShield AI - Security Validators & File Handling
"""

import os
from pathlib import Path
import pytest
from validators import (
    sanitize_filename,
    create_safe_temp_path,
    validate_image_file,
    validate_document_file,
    validate_video_file,
    safe_cleanup_file
)
import config

def test_sanitize_filename_traversal_defense():
    """Verify path traversal sequences are neutralized."""
    evil_input = "../../../etc/passwd"
    clean = sanitize_filename(evil_input)
    assert "/" not in clean
    assert ".." not in clean
    assert clean == "passwd"

def test_sanitize_empty_filename():
    """Verify empty filename yields a safe fallback name."""
    clean = sanitize_filename("")
    assert clean.startswith("file_")

def test_create_safe_temp_path():
    """Verify temp path generation creates unpredictable paths inside TEMP_DIR."""
    temp_path = create_safe_temp_path("sample.mp4")
    assert temp_path.parent == config.TEMP_DIR
    assert temp_path.suffix == ".mp4"

def test_validate_image_format_rejection():
    """Verify unsupported extensions are rejected."""
    valid, msg = validate_image_file("malicious.exe", b"MZ dummy payload")
    assert not valid
    assert "Unsupported image format" in msg

def test_validate_corrupted_image():
    """Verify corrupted image bytes are caught by Pillow check."""
    valid, msg = validate_image_file("photo.jpg", b"not-a-real-jpeg-image")
    assert not valid
    assert "corrupted" in msg.lower() or "unreadable" in msg.lower()

def test_safe_cleanup_nonexistent():
    """Verify safe cleanup does not crash on non-existent file."""
    fake_path = config.TEMP_DIR / "non_existent_file_12345.tmp"
    # Should not raise exception
    safe_cleanup_file(fake_path)
