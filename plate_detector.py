"""
PrivacyShield AI - License Plate Detection Engine
Combines YOLO vehicle/plate object detection with morphological plate extraction.
"""

import os
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import cv2
import config

class LicensePlateDetector:
    """
    Detects vehicle license plates using YOLO object detection models
    with a robust morphological edge/contour plate detector fallback.
    """
    
    def __init__(
        self,
        min_confidence: float = config.DEFAULT_PLATE_CONFIDENCE,
        model_path: Optional[str] = None
    ):
        self.min_confidence = min_confidence
        self.yolo_model = None
        self.is_dedicated_plate_model = False
        self.active_engine = "none"
        
        # Check for dedicated plate model first, then standard vehicle model
        target_model = model_path or str(config.MODELS_DIR / "license_plate.pt")
        if not os.path.exists(target_model):
            target_model = str(config.YOLO_WEIGHTS_PATH)
            
        self._init_yolo(target_model)

    def _init_yolo(self, model_path: str) -> None:
        """Initializes the YOLO object detection model."""
        if not os.path.exists(model_path):
            self.active_engine = "morphology_fallback"
            return
            
        try:
            from ultralytics import YOLO
            self.yolo_model = YOLO(model_path)
            
            # Check model classes: does it have a dedicated 'plate' / 'license_plate' class?
            names = getattr(self.yolo_model, "names", {})
            if any("plate" in str(v).lower() for v in names.values()):
                self.is_dedicated_plate_model = True
                self.active_engine = "yolo_plate_dedicated"
            else:
                self.is_dedicated_plate_model = False
                self.active_engine = "yolo_vehicle_locator"
        except Exception:
            self.yolo_model = None
            self.active_engine = "morphology_fallback"

    def detect_plates_morphology(self, image_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """
        Morphological edge and contour-based plate candidate detector.
        Identifies rectangular, high-contrast regions with plate-like aspect ratios (1.8 to 5.5).
        """
        if image_bgr is None or image_bgr.size == 0:
            return []
            
        h_img, w_img = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        
        # Blackhat transform highlights dark characters on light background
        rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kernel)
        
        # Sobel gradient along X axis
        grad_x = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
        grad_x = np.absolute(grad_x)
        min_val, max_val = np.min(grad_x), np.max(grad_x)
        if max_val > min_val:
            grad_x = (255 * ((grad_x - min_val) / (max_val - min_val))).astype("uint8")
        else:
            grad_x = grad_x.astype("uint8")
            
        # Blur and morphological close
        grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3))
        closed = cv2.morphologyEx(grad_x, cv2.MORPH_CLOSE, close_kernel)
        
        # Thresholding
        _, thresh = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w <= 0 or h <= 0:
                continue
                
            aspect_ratio = float(w) / float(h)
            area = w * h
            img_area = float(w_img * h_img)
            
            # Standard license plate aspect ratio is between 1.8 and 5.5
            # and takes between 0.05% and 8% of the image
            if 1.8 <= aspect_ratio <= 5.5 and (0.0005 * img_area) <= area <= (0.08 * img_area):
                # Verify standard variance/contrast inside the candidate
                roi = gray[y:y+h, x:x+w]
                if roi.size > 0 and np.std(roi) > 20:
                    candidates.append({
                        "category": "license_plate",
                        "box": (x, y, w, h),
                        "score": 0.65,
                        "detector": "morphology"
                    })
                    
        return candidates

    def detect_plates(self, image_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """
        Runs license plate detection.
        If dedicated YOLO plate model is active, runs direct detection.
        If YOLO vehicle locator is active, extracts vehicle lower quadrants and runs plate detection.
        Otherwise uses morphological edge/contour detector.
        """
        if image_bgr is None or image_bgr.size == 0:
            return []
            
        h_img, w_img = image_bgr.shape[:2]
        detections: List[Dict[str, Any]] = []
        
        if self.yolo_model:
            try:
                results = self.yolo_model.predict(
                    source=image_bgr,
                    conf=self.min_confidence,
                    verbose=False
                )
                
                if results and len(results) > 0:
                    boxes = results[0].boxes
                    names = self.yolo_model.names
                    
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        cls_name = names.get(cls_id, "").lower()
                        score = float(box.conf[0])
                        xyxy = box.xyxy[0].cpu().numpy().astype(int)
                        x1, y1, x2, y2 = xyxy
                        bx = max(0, int(x1))
                        by = max(0, int(y1))
                        bw = min(w_img - bx, int(x2 - x1))
                        bh = min(h_img - by, int(y2 - y1))
                        
                        if bw <= 5 or bh <= 5:
                            continue
                            
                        # If dedicated plate model detected a plate
                        if "plate" in cls_name:
                            detections.append({
                                "category": "license_plate",
                                "box": (bx, by, bw, bh),
                                "score": score,
                                "detector": "yolo_plate"
                            })
                        # If standard COCO vehicle (car=2, motorcycle=3, bus=5, truck=7)
                        elif cls_name in ["car", "truck", "bus", "motorcycle"]:
                            # The license plate is located in the lower 35% of the vehicle
                            plate_h = int(bh * 0.30)
                            plate_y = by + int(bh * 0.65)
                            # Focus on the horizontal middle 60%
                            plate_w = int(bw * 0.60)
                            plate_x = bx + int(bw * 0.20)
                            
                            # Extract vehicle ROI to look for fine morphology plate inside
                            v_roi = image_bgr[plate_y:plate_y+plate_h, plate_x:plate_x+plate_w]
                            fine_plates = self.detect_plates_morphology(v_roi)
                            
                            if fine_plates:
                                for fp in fine_plates:
                                    fx, fy, fw, fh = fp["box"]
                                    detections.append({
                                        "category": "license_plate",
                                        "box": (plate_x + fx, plate_y + fy, fw, fh),
                                        "score": score,
                                        "detector": "yolo_vehicle_refined"
                                    })
                            else:
                                # Redact the lower central vehicle plate zone conservatively
                                detections.append({
                                    "category": "license_plate",
                                    "box": (plate_x, plate_y, plate_w, plate_h),
                                    "score": score * 0.85,
                                    "detector": "yolo_vehicle_zone"
                                })
                                
                    if detections:
                        return detections
            except Exception:
                pass
                
        # Morphological fallback if YOLO produced nothing or is absent
        return self.detect_plates_morphology(image_bgr)

    def get_status(self) -> Dict[str, Any]:
        """Returns detector engine availability and status."""
        return {
            "yolo_loaded": self.yolo_model is not None,
            "dedicated_plate_model": self.is_dedicated_plate_model,
            "active_engine": self.active_engine,
            "min_confidence": self.min_confidence
        }
