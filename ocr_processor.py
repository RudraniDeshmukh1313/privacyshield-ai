"""
PrivacyShield AI - OCR Processing Module
Wraps EasyOCR with bounding box normalization and character/word grouping.
"""

import os
from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np
import cv2
import config

class OCRProcessor:
    """
    Extracts text and spatial bounding boxes from images and rendered document pages.
    """
    
    def __init__(
        self,
        languages: Optional[List[str]] = None,
        min_confidence: float = config.DEFAULT_OCR_CONFIDENCE,
        use_gpu: bool = False
    ):
        self.languages = languages or ["en"]
        self.min_confidence = min_confidence
        self.use_gpu = use_gpu
        self.reader = None
        self._init_reader()

    def _init_reader(self) -> None:
        """Initializes EasyOCR reader with local model directory."""
        try:
            import easyocr
            self.reader = easyocr.Reader(
                self.languages,
                gpu=self.use_gpu,
                model_storage_directory=str(config.EASYOCR_MODEL_DIR),
                user_network_directory=str(config.EASYOCR_MODEL_DIR),
                download_enabled=False
            )
        except Exception:
            self.reader = None

    def extract_text_with_boxes(
        self,
        image_input: Union[np.ndarray, str]
    ) -> List[Dict[str, Any]]:
        """
        Runs OCR and returns detected text items with bounding boxes:
        [{"text": str, "box": (x, y, w, h), "score": float}]
        """
        if self.reader is None:
            return []
            
        try:
            results = self.reader.readtext(image_input)
            items = []
            
            for item in results:
                bbox_points, text, score = item
                score = float(score)
                if score < self.min_confidence:
                    continue
                    
                text_clean = str(text).strip()
                if not text_clean:
                    continue
                    
                # bbox_points is 4 corners [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
                pts = np.array(bbox_points, dtype=np.int32)
                x = int(np.min(pts[:, 0]))
                y = int(np.min(pts[:, 1]))
                max_x = int(np.max(pts[:, 0]))
                max_y = int(np.max(pts[:, 1]))
                w = max(1, max_x - x)
                h = max(1, max_y - y)
                
                items.append({
                    "text": text_clean,
                    "box": (x, y, w, h),
                    "score": score
                })
                
            return items
        except Exception:
            return []

    def extract_full_text(self, image_input: Union[np.ndarray, str]) -> str:
        """Extracts complete text content as a single joined string."""
        boxes = self.extract_text_with_boxes(image_input)
        return " ".join([b["text"] for b in boxes])
