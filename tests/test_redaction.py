"""
Unit tests for PrivacyShield AI - Core Redaction Engine
"""

import numpy as np
import pytest
from redaction import (
    expand_box,
    apply_gaussian_blur,
    apply_pixelation,
    apply_solid_mask,
    redact_region,
    redact_image
)

def test_expand_box_clamping():
    """Verify that bounding box expansion respects image bounds."""
    w_img, h_img = 100, 100
    # Box near top-left corner
    box = (2, 2, 20, 20)
    expanded = expand_box(box, w_img, h_img, padding_percent=0.20)
    x, y, w, h = expanded
    assert x >= 0
    assert y >= 0
    assert x + w <= w_img
    assert y + h <= h_img
    # Expanded box should be larger than original
    assert w > 20
    assert h > 20

def test_apply_gaussian_blur():
    """Verify that Gaussian blur modifies the pixel values within ROI with high-frequency variations."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # Add stripes/alternating high-contrast pattern
    img[20:60:2, 20:60] = 255
    orig_roi = img[20:60, 20:60].copy()
    
    blurred = apply_gaussian_blur(img.copy(), (20, 20, 40, 40), kernel_size=25)
    # Edge gradient variance should be smoothed/reduced
    assert not np.array_equal(orig_roi, blurred[20:60, 20:60])
    # Region outside ROI should remain unchanged
    assert np.array_equal(img[:15, :15], blurred[:15, :15])

def test_apply_pixelation():
    """Verify that pixelation downscales and reduces unique color values."""
    img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    pixelated = apply_pixelation(img.copy(), (10, 10, 40, 40), block_size=10)
    
    # In a 40x40 block with block_size 10, there should only be 16 unique color patches
    roi = pixelated[10:50, 10:50]
    # Check that adjacent pixels within a block match
    assert np.array_equal(roi[0, 0], roi[2, 2])

def test_apply_solid_mask():
    """Verify solid color masking completely replaces pixels."""
    img = np.ones((50, 50, 3), dtype=np.uint8) * 128
    masked = apply_solid_mask(img.copy(), (10, 10, 20, 20), color=(0, 0, 0))
    roi = masked[10:30, 10:30]
    assert np.all(roi == 0)

def test_redact_image_counter():
    """Verify that multiple detections are properly redacted and counted."""
    img = np.full((100, 100, 3), 200, dtype=np.uint8)
    detections = [
        {"box": (5, 5, 20, 20), "category": "face"},
        {"box": (50, 50, 30, 20), "category": "license_plate"}
    ]
    out, count = redact_image(img, detections, method="solid")
    assert count == 2
    assert not np.array_equal(img, out)
