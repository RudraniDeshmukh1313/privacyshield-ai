"""
Unit tests for PrivacyShield AI - Face Detection Engine
"""

import numpy as np
import cv2
import pytest
from face_detector import FaceDetector

def test_face_detector_initialization():
    """Verify detector initializes with at least one active engine."""
    detector = FaceDetector()
    status = detector.get_status()
    assert status["mediapipe_available"] or status["yunet_available"]
    assert status["active_engine"] in ("mediapipe", "yunet")

def test_face_detector_on_blank_frame():
    """Verify no false positives on a completely blank image."""
    detector = FaceDetector()
    blank = np.full((300, 300, 3), 128, dtype=np.uint8)
    detections = detector.detect_faces(blank)
    assert len(detections) == 0

def test_face_detector_structure():
    """Verify that detections have the required dictionary keys."""
    detector = FaceDetector()
    # Test image with drawn face structure
    img = np.full((400, 400, 3), 240, dtype=np.uint8)
    cv2.circle(img, (200, 200), 70, (180, 210, 240), -1)
    cv2.circle(img, (180, 180), 10, (0, 0, 0), -1)
    cv2.circle(img, (220, 180), 10, (0, 0, 0), -1)
    cv2.ellipse(img, (200, 220), (25, 12), 0, 0, 180, (0, 0, 200), 3)

    detections = detector.detect_faces(img)
    # If detected, verify structure
    for d in detections:
        assert "category" in d
        assert d["category"] == "face"
        assert "box" in d
        assert len(d["box"]) == 4
        assert "score" in d
        assert d["score"] >= detector.min_confidence
