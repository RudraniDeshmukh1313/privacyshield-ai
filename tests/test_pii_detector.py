"""
Unit tests for PrivacyShield AI - Sensitive Text & PII Detector
"""

import pytest
from pii_detector import PIIDetector

def test_detect_email_and_phone():
    """Verify email and phone number detection."""
    detector = PIIDetector()
    text = "Reach out to alex.miller@example.com or call 555-019-3382 for support."
    results = detector.detect_pii_in_text(text)
    
    types = [r["entity_type"] for r in results]
    assert "EMAIL_ADDRESS" in types
    assert "PHONE_NUMBER" in types

def test_detect_us_ssn():
    """Verify US Social Security Number detection."""
    detector = PIIDetector()
    text = "Tax identification: SSN is 123-45-6789."
    results = detector.detect_pii_in_text(text)
    
    ssn_matches = [r for r in results if r["entity_type"] == "US_SSN"]
    assert len(ssn_matches) > 0
    assert ssn_matches[0]["text"] == "123-45-6789"

def test_detect_indian_aadhaar_and_pan():
    """Verify Indian identity card patterns (Aadhaar & PAN)."""
    detector = PIIDetector()
    text = "Aadhaar Card: 4567 8901 2345. PAN Card Number: ABCDE1234F."
    results = detector.detect_pii_in_text(text)
    
    types = [r["entity_type"] for r in results]
    assert "AADHAAR_NUMBER" in types
    assert "PAN_NUMBER" in types

def test_custom_user_regex():
    """Verify that user-supplied custom regex patterns are recognized."""
    detector = PIIDetector()
    text = "Confidential Patient Code: MED-99482-X"
    custom_patterns = [r"MED-\d{5}-[A-Z]"]
    
    results = detector.detect_pii_in_text(text, custom_regex_list=custom_patterns)
    custom_matches = [r for r in results if r["entity_type"] == "CUSTOM_PATTERN"]
    assert len(custom_matches) == 1
    assert custom_matches[0]["text"] == "MED-99482-X"

def test_map_pii_to_spatial_boxes():
    """Verify mapping of OCR tokens to bounding boxes."""
    detector = PIIDetector()
    ocr_items = [
        {"text": "Contact", "box": (10, 10, 50, 20), "score": 0.9},
        {"text": "user@test.org", "box": (70, 10, 120, 20), "score": 0.95}
    ]
    spatial = detector.map_pii_to_spatial_boxes(ocr_items)
    assert len(spatial) >= 1
    assert spatial[0]["category"] == "sensitive_text"
    assert spatial[0]["box"] == (70, 10, 120, 20)
