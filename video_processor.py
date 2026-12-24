"""
PrivacyShield AI - Video Privacy Protection Processor
Processes video frames with object tracking, periodic re-detection, conservative padding,
and lossless audio stream remuxing via FFmpeg.
"""

import os
import subprocess
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Callable
import numpy as np
import cv2
import imageio_ffmpeg

import config
from face_detector import FaceDetector
from plate_detector import LicensePlateDetector
from redaction import redact_region
from validators import safe_cleanup_file, create_safe_temp_path

class SimpleBoxTracker:
    """
    Lightweight, high-speed spatial tracker that preserves bounding boxes across
    consecutive video frames between heavy detector keyframes.
    """
    def __init__(self, max_missing_frames: int = 5, iou_threshold: float = 0.3):
        self.max_missing = max_missing_frames
        self.iou_threshold = iou_threshold
        self.tracked_objects: List[Dict[str, Any]] = []

    def _compute_iou(self, box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        box1_area = w1 * h1
        box2_area = w2 * h2
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0

    def update(self, detected_boxes: List[Dict[str, Any]], is_keyframe: bool) -> List[Dict[str, Any]]:
        """
        Updates tracked items with fresh detections or decays unconfirmed tracks.
        """
        if is_keyframe:
            updated_tracks = []
            used_detections = set()

            # Match existing tracks with new detections
            for track in self.tracked_objects:
                best_iou = 0.0
                best_det_idx = -1
                for idx, det in enumerate(detected_boxes):
                    if idx in used_detections:
                        continue
                    iou = self._compute_iou(track["box"], det["box"])
                    if iou > best_iou:
                        best_iou = iou
                        best_det_idx = idx

                if best_iou >= self.iou_threshold and best_det_idx >= 0:
                    matched_det = detected_boxes[best_det_idx]
                    used_detections.add(best_det_idx)
                    updated_tracks.append({
                        "box": matched_det["box"],
                        "category": matched_det["category"],
                        "score": matched_det["score"],
                        "missing_count": 0
                    })
                else:
                    # Decay track
                    if track.get("missing_count", 0) < self.max_missing:
                        track["missing_count"] = track.get("missing_count", 0) + 1
                        updated_tracks.append(track)

            # Add brand new detections
            for idx, det in enumerate(detected_boxes):
                if idx not in used_detections:
                    updated_tracks.append({
                        "box": det["box"],
                        "category": det["category"],
                        "score": det["score"],
                        "missing_count": 0
                    })

            self.tracked_objects = updated_tracks
        else:
            # On non-keyframes, keep active tracked objects
            pass

        return self.tracked_objects


class VideoProcessor:
    """
    Frame-by-frame video redaction engine with audio stream preservation.
    """
    
    def __init__(
        self,
        face_detector: Optional[FaceDetector] = None,
        plate_detector: Optional[LicensePlateDetector] = None
    ):
        self.face_detector = face_detector or FaceDetector()
        self.plate_detector = plate_detector or LicensePlateDetector()
        self.ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    def get_video_metadata(self, video_path: Path) -> Dict[str, Any]:
        """
        Extracts duration, resolution, frame rate, and frame count from video.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {"valid": False, "error": "Could not open video file"}
            
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0.0
        
        cap.release()
        return {
            "valid": True,
            "fps": fps,
            "width": width,
            "height": height,
            "total_frames": total_frames,
            "duration_seconds": round(duration, 2)
        }

    def process_video(
        self,
        input_path: Path,
        output_path: Path,
        detect_faces: bool = True,
        detect_plates: bool = True,
        redaction_method: str = "blur",
        redaction_strength: int = 35,
        padding_percent: float = 0.15,
        conservative_privacy: bool = True,
        preserve_audio: bool = True,
        detection_interval: int = config.DEFAULT_DETECTION_INTERVAL,
        progress_callback: Optional[Callable[[int, int, str], None]] = None
    ) -> Dict[str, Any]:
        """
        Processes video frame by frame, maintaining tracking and remuxing audio.
        """
        start_time = time.time()
        meta = self.get_video_metadata(input_path)
        if not meta.get("valid"):
            raise ValueError(f"Invalid video file: {meta.get('error')}")

        width, height = meta["width"], meta["height"]
        fps = meta["fps"]
        total_frames = meta["total_frames"]
        
        # Temp video file (video-only stream)
        temp_video_only = create_safe_temp_path("video_stream.mp4")
        temp_audio_file = create_safe_temp_path("audio_track.aac")

        # In conservative privacy mode, expand margin and hold detections longer
        actual_padding = config.CONSERVATIVE_PADDING_PERCENT if conservative_privacy else padding_percent
        tracker = SimpleBoxTracker(max_missing_frames=detection_interval * 2)

        cap = cv2.VideoCapture(str(input_path))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(temp_video_only), fourcc, fps, (width, height))

        frame_idx = 0
        total_faces_redacted = 0
        total_plates_redacted = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                is_keyframe = (frame_idx % detection_interval == 0)
                detections = []

                if is_keyframe:
                    if detect_faces and self.face_detector:
                        faces = self.face_detector.detect_faces(frame)
                        detections.extend(faces)
                    if detect_plates and self.plate_detector:
                        plates = self.plate_detector.detect_plates(frame)
                        detections.extend(plates)

                active_boxes = tracker.update(detections, is_keyframe=is_keyframe)

                # Redact each active object on this frame
                for obj in active_boxes:
                    box = obj["box"]
                    category = obj.get("category", "face")
                    if category == "face":
                        total_faces_redacted += 1
                    elif category == "license_plate":
                        total_plates_redacted += 1

                    frame = redact_region(
                        frame,
                        box,
                        method=redaction_method,
                        strength=redaction_strength,
                        padding_percent=actual_padding
                    )

                out.write(frame)
                frame_idx += 1

                if progress_callback and total_frames > 0 and frame_idx % 5 == 0:
                    pct = int((frame_idx / total_frames) * 100)
                    progress_callback(frame_idx, total_frames, f"Processing frame {frame_idx}/{total_frames} ({pct}%)")

            cap.release()
            out.release()

            # Remux audio if requested and available
            has_audio = False
            if preserve_audio:
                # 1. Extract audio from original video
                extract_cmd = [
                    self.ffmpeg_path,
                    "-y",
                    "-i", str(input_path),
                    "-vn",
                    "-acodec", "copy",
                    str(temp_audio_file)
                ]
                res = subprocess.run(extract_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                has_audio = (res.returncode == 0 and os.path.exists(temp_audio_file) and os.path.getsize(temp_audio_file) > 500)

            # 2. Encode to final browser-friendly H.264 MP4 with AAC
            if has_audio:
                merge_cmd = [
                    self.ffmpeg_path,
                    "-y",
                    "-i", str(temp_video_only),
                    "-i", str(temp_audio_file),
                    "-c:v", "libx264",
                    "-preset", "fast",
                    "-pix_fmt", "yuv420p",
                    "-c:a", "aac",
                    "-shortest",
                    str(output_path)
                ]
            else:
                merge_cmd = [
                    self.ffmpeg_path,
                    "-y",
                    "-i", str(temp_video_only),
                    "-c:v", "libx264",
                    "-preset", "fast",
                    "-pix_fmt", "yuv420p",
                    str(output_path)
                ]

            subprocess.run(merge_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

        finally:
            cap.release()
            out.release()
            safe_cleanup_file(temp_video_only)
            safe_cleanup_file(temp_audio_file)

        elapsed = time.time() - start_time
        return {
            "input_filename": input_path.name,
            "output_filename": output_path.name,
            "frames_processed": frame_idx,
            "fps": fps,
            "duration_seconds": round(frame_idx / fps, 2) if fps > 0 else 0,
            "total_faces_redacted": total_faces_redacted,
            "total_plates_redacted": total_plates_redacted,
            "audio_preserved": has_audio,
            "processing_time_sec": round(elapsed, 2),
            "conservative_mode": conservative_privacy
        }
