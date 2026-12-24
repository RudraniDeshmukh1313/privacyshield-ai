"""
PrivacyShield AI - Core Redaction Engine
Provides Gaussian blurring, pixelation, and solid opaque masking with bounding box padding.
"""

from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import cv2


def expand_box(
    box: Tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    padding_percent: float = 0.15
) -> Tuple[int, int, int, int]:
    """
    Expands a bounding box (x, y, w, h) by a percentage margin on all sides,
    strictly clamped within the image dimensions.
    """
    x, y, w, h = box
    pad_w = int(w * padding_percent)
    pad_h = int(h * padding_percent)
    
    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(frame_width, x + w + pad_w)
    y2 = min(frame_height, y + h + pad_h)
    
    return (x1, y1, max(1, x2 - x1), max(1, y2 - y1))


def apply_gaussian_blur(
    image: np.ndarray,
    box: Tuple[int, int, int, int],
    kernel_size: int = 35
) -> np.ndarray:
    """
    Applies an irreversible, strong Gaussian blur to the specified region.
    """
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return image
    
    # Ensure kernel_size is positive and odd
    k = max(3, kernel_size)
    if k % 2 == 0:
        k += 1
        
    roi = image[y:y+h, x:x+w]
    if roi.size == 0:
        return image
        
    blurred_roi = cv2.GaussianBlur(roi, (k, k), 0)
    image[y:y+h, x:x+w] = blurred_roi
    return image


def apply_pixelation(
    image: np.ndarray,
    box: Tuple[int, int, int, int],
    block_size: int = 16
) -> np.ndarray:
    """
    Applies coarse mosaic/pixelation to the specified region.
    """
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return image
        
    roi = image[y:y+h, x:x+w]
    if roi.size == 0:
        return image
        
    bs = max(2, block_size)
    # Downscale and upscale with nearest neighbor
    small_w = max(1, w // bs)
    small_h = max(1, h // bs)
    
    small_roi = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    pixelated_roi = cv2.resize(small_roi, (w, h), interpolation=cv2.INTER_NEAREST)
    
    image[y:y+h, x:x+w] = pixelated_roi
    return image


def apply_solid_mask(
    image: np.ndarray,
    box: Tuple[int, int, int, int],
    color: Tuple[int, int, int] = (0, 0, 0),
    show_label: bool = False,
    label_text: str = "REDACTED"
) -> np.ndarray:
    """
    Fills the region with an opaque solid rectangle.
    Optionally draws a small centered privacy label.
    """
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return image
        
    cv2.rectangle(image, (x, y), (x + w, y + h), color, -1)
    
    if show_label and w > 40 and h > 15:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = min(0.5, w / 150.0)
        thickness = 1
        text_size = cv2.getTextSize(label_text, font, scale, thickness)[0]
        text_x = x + (w - text_size[0]) // 2
        text_y = y + (h + text_size[1]) // 2
        
        # Contrasting text color
        text_color = (255, 255, 255) if sum(color) < 380 else (0, 0, 0)
        cv2.putText(image, label_text, (text_x, text_y), font, scale, text_color, thickness, cv2.LINE_AA)
        
    return image


def redact_region(
    image: np.ndarray,
    box: Tuple[int, int, int, int],
    method: str = "blur",
    strength: int = 35,
    padding_percent: float = 0.15,
    mask_color: Tuple[int, int, int] = (0, 0, 0)
) -> np.ndarray:
    """
    Dispatches redaction to the requested technique with margin padding.
    """
    h_img, w_img = image.shape[:2]
    expanded = expand_box(box, w_img, h_img, padding_percent)
    
    if method == "pixelate":
        return apply_pixelation(image, expanded, block_size=strength)
    elif method == "solid":
        return apply_solid_mask(image, expanded, color=mask_color)
    else:
        # Default Gaussian blur
        return apply_gaussian_blur(image, expanded, kernel_size=strength)


def redact_image(
    image: np.ndarray,
    detections: List[Dict[str, Any]],
    method: str = "blur",
    strength: int = 35,
    padding_percent: float = 0.15,
    mask_color: Tuple[int, int, int] = (0, 0, 0)
) -> Tuple[np.ndarray, int]:
    """
    Applies redaction across all detected regions.
    Returns the redacted copy and the number of regions redacted.
    """
    output = image.copy()
    redacted_count = 0
    
    for item in detections:
        box = item.get("box")
        if not box:
            continue
        output = redact_region(
            output,
            box,
            method=method,
            strength=strength,
            padding_percent=padding_percent,
            mask_color=mask_color
        )
        redacted_count += 1
        
    return output, redacted_count


def draw_detection_preview(
    image: np.ndarray,
    detections: List[Dict[str, Any]],
    selected_indices: Optional[List[int]] = None
) -> np.ndarray:
    """
    Draws highlighted bounding boxes and category badges on a copy of the image
    for the user's interactive review.
    """
    preview = image.copy()
    color_map = {
        "face": (255, 105, 65),       # Orange-Red
        "license_plate": (50, 205, 50), # Lime Green
        "sensitive_text": (30, 144, 255),# Dodger Blue
        "id_document": (147, 20, 255), # Purple
        "vehicle": (255, 215, 0)       # Gold
    }
    
    for i, item in enumerate(detections):
        box = item.get("box")
        if not box:
            continue
        x, y, w, h = box
        category = item.get("category", "face")
        score = item.get("score", 1.0)
        
        # Dim outline if deselected
        is_selected = True if selected_indices is None else (i in selected_indices)
        color = color_map.get(category, (0, 255, 255))
        if not is_selected:
            color = (128, 128, 128)
            
        cv2.rectangle(preview, (x, y), (x + w, y + h), color, 2)
        
        label = f"#{i+1} {category} ({score:.2f})"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        thickness = 1
        
        text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
        label_y = max(y - 5, text_size[1] + 5)
        
        # Label background
        cv2.rectangle(
            preview,
            (x, label_y - text_size[1] - 4),
            (x + text_size[0] + 6, label_y + 2),
            color,
            -1
        )
        cv2.putText(
            preview,
            label,
            (x + 3, label_y - 2),
            font,
            font_scale,
            (255, 255, 255) if sum(color) < 400 else (0, 0, 0),
            thickness,
            cv2.LINE_AA
        )
        
    return preview
