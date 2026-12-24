"""
PrivacyShield AI - Face Detection Engine
Combines Google MediaPipe Face Detection with OpenCV YuNet DNN fallback.
"""

import os
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import cv2
import config

class FaceDetector:
    """
    Dual-engine face detector supporting MediaPipe Short-Range Face Detector
    with automatic fallback to OpenCV YuNet DNN.
    """
    
    def __init__(
        self,
        min_confidence: float = config.DEFAULT_FACE_CONFIDENCE,
        use_fallback: bool = True
    ):
        self.min_confidence = min_confidence
        self.use_fallback = use_fallback
        self.mp_detector = None
        self.yunet_detector = None
        self.active_engine = "none"
        
        self._init_mediapipe()
        if not self.mp_detector and self.use_fallback:
            self._init_yunet()
            
    def _init_mediapipe(self) -> None:
        """Initializes the MediaPipe FaceDetector Tasks API."""
        model_path = config.MEDIAPIPE_FACE_MODEL
        if not model_path.exists():
            return
            
        try:
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python import BaseOptions
            
            options = vision.FaceDetectorOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                min_detection_confidence=self.min_confidence
            )
            self.mp_detector = vision.FaceDetector.create_from_options(options)
            self.active_engine = "mediapipe"
        except Exception:
            self.mp_detector = None

    def _init_yunet(self, width: int = 640, height: int = 480) -> None:
        """Initializes the OpenCV YuNet DNN Face Detector."""
        model_path = config.YUNET_FACE_MODEL
        if not model_path.exists():
            return
            
        try:
            self.yunet_detector = cv2.FaceDetectorYN_create(
                model=str(model_path),
                config="",
                input_size=(width, height),
                score_threshold=self.min_confidence,
                nms_threshold=0.3
            )
            self.active_engine = "yunet"
        except Exception:
            self.yunet_detector = None

    def detect_faces(self, image_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detects all faces in a BGR image array.
        Returns a list of detection dictionaries:
        [{"category": "face", "box": (x, y, w, h), "score": float, "detector": str}]
        """
        if image_bgr is None or image_bgr.size == 0:
            return []
            
        h, w = image_bgr.shape[:2]
        detections: List[Dict[str, Any]] = []
        
        # 1. Primary Engine: MediaPipe
        if self.mp_detector:
            try:
                import mediapipe as mp
                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
                results = self.mp_detector.detect(mp_image)
                
                if results and results.detections:
                    for det in results.detections:
                        score = float(det.categories[0].score) if det.categories else 1.0
                        if score < self.min_confidence:
                            continue
                            
                        bb = det.bounding_box
                        x = max(0, int(bb.origin_x))
                        y = max(0, int(bb.origin_y))
                        box_w = min(w - x, int(bb.width))
                        box_h = min(h - y, int(bb.height))
                        
                        if box_w > 5 and box_h > 5:
                            detections.append({
                                "category": "face",
                                "box": (x, y, box_w, box_h),
                                "score": score,
                                "detector": "mediapipe"
                            })
                    return detections
            except Exception:
                pass  # Fall back to YuNet
                
        # 2. Secondary Engine: OpenCV YuNet
        if not self.yunet_detector and self.use_fallback:
            self._init_yunet(w, h)
            
        if self.yunet_detector:
            try:
                self.yunet_detector.setInputSize((w, h))
                _, faces = self.yunet_detector.detect(image_bgr)
                if faces is not None:
                    for face in faces:
                        score = float(face[-1])
                        if score < self.min_confidence:
                            continue
                        x = max(0, int(face[0]))
                        y = max(0, int(face[1]))
                        box_w = min(w - x, int(face[2]))
                        box_h = min(h - y, int(face[3]))
                        
                        if box_w > 5 and box_h > 5:
                            detections.append({
                                "category": "face",
                                "box": (x, y, box_w, box_h),
                                "score": score,
                                "detector": "yunet"
                            })
                    return detections
            except Exception:
                pass
                
        return detections

    def get_status(self) -> Dict[str, Any]:
        """Returns detector engine availability and status."""
        return {
            "mediapipe_available": self.mp_detector is not None,
            "yunet_available": self.yunet_detector is not None or config.YUNET_FACE_MODEL.exists(),
            "active_engine": self.active_engine,
            "min_confidence": self.min_confidence
        }
