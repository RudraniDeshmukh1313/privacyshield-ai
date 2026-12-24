"""
PrivacyShield AI - Image Privacy Protection Processor
Orchestrates face, license plate, and sensitive text detection and redaction on static images.
"""

import time
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import cv2
from PIL import Image

import config
from face_detector import FaceDetector
from plate_detector import LicensePlateDetector
from ocr_processor import OCRProcessor
from pii_detector import PIIDetector
from redaction import redact_image, draw_detection_preview

class ImageProcessor:
    """
    Detects and anonymizes sensitive content (faces, plates, text) in images.
    """
    
    def __init__(
        self,
        face_detector: Optional[FaceDetector] = None,
        plate_detector: Optional[LicensePlateDetector] = None,
        ocr_processor: Optional[OCRProcessor] = None,
        pii_detector: Optional[PIIDetector] = None
    ):
        self.face_detector = face_detector or FaceDetector()
        self.plate_detector = plate_detector or LicensePlateDetector()
        self.ocr_processor = ocr_processor or OCRProcessor()
        self.pii_detector = pii_detector or PIIDetector()

    def detect_all(
        self,
        image_bgr: np.ndarray,
        detect_faces: bool = True,
        detect_plates: bool = True,
        detect_text: bool = True,
        custom_regex_list: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Runs all selected detectors across the image and aggregates bounding boxes.
        """
        detections: List[Dict[str, Any]] = []
        
        # 1. Face Detection
        if detect_faces and self.face_detector:
            faces = self.face_detector.detect_faces(image_bgr)
            detections.extend(faces)
            
        # 2. License Plate Detection
        if detect_plates and self.plate_detector:
            plates = self.plate_detector.detect_plates(image_bgr)
            detections.extend(plates)
            
        # 3. Sensitive Text Detection
        if detect_text and self.ocr_processor and self.pii_detector:
            ocr_tokens = self.ocr_processor.extract_text_with_boxes(image_bgr)
            if ocr_tokens:
                text_items = self.pii_detector.map_pii_to_spatial_boxes(
                    ocr_tokens, custom_regex_list=custom_regex_list
                )
                detections.extend(text_items)
                
        return detections

    def process_image_file(
        self,
        input_path: Path,
        output_path: Path,
        detect_faces: bool = True,
        detect_plates: bool = True,
        detect_text: bool = True,
        redaction_method: str = "blur",
        redaction_strength: int = 35,
        padding_percent: float = 0.15,
        mask_color: Tuple[int, int, int] = (0, 0, 0),
        custom_regex_list: Optional[List[str]] = None,
        selected_detection_indices: Optional[List[int]] = None
    ) -> Dict[str, Any]:
        """
        Processes an image file from disk and saves the redacted version.
        """
        start_time = time.time()
        
        # Load image via cv2
        image_bgr = cv2.imread(str(input_path))
        if image_bgr is None:
            raise ValueError(f"Unable to read image at {input_path}")
            
        h, w = image_bgr.shape[:2]
        
        # Detect candidates
        all_detections = self.detect_all(
            image_bgr,
            detect_faces=detect_faces,
            detect_plates=detect_plates,
            detect_text=detect_text,
            custom_regex_list=custom_regex_list
        )
        
        # Filter detections if user selected specific ones
        if selected_detection_indices is not None:
            active_detections = [
                d for i, d in enumerate(all_detections)
                if i in selected_detection_indices
            ]
        else:
            active_detections = all_detections
            
        # Apply redaction
        redacted_bgr, count = redact_image(
            image_bgr,
            active_detections,
            method=redaction_method,
            strength=redaction_strength,
            padding_percent=padding_percent,
            mask_color=mask_color
        )
        
        # Write output
        cv2.imwrite(str(output_path), redacted_bgr)
        elapsed = time.time() - start_time
        
        # Category breakdown
        breakdown: Dict[str, int] = {}
        for d in active_detections:
            cat = d.get("category", "unknown")
            breakdown[cat] = breakdown.get(cat, 0) + 1
            
        return {
            "input_filename": input_path.name,
            "output_filename": output_path.name,
            "dimensions": (w, h),
            "total_detected": len(all_detections),
            "total_redacted": count,
            "detections_by_category": breakdown,
            "processing_time_sec": round(elapsed, 2),
            "all_detections": all_detections,
            "redaction_method": redaction_method
        }
