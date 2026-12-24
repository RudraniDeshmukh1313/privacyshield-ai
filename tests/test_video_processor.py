"""
Integration tests for PrivacyShield AI - Video Privacy Protection Engine
"""

from pathlib import Path
import pytest
import cv2
import numpy as np

from video_processor import VideoProcessor, SimpleBoxTracker
import config

def test_box_tracker_association():
    """Verify spatial tracker retains objects between keyframes."""
    tracker = SimpleBoxTracker(max_missing_frames=3, iou_threshold=0.3)
    
    # Keyframe 0: one object detected
    det0 = [{"box": (10, 10, 50, 50), "category": "face", "score": 0.9}]
    tracked0 = tracker.update(det0, is_keyframe=True)
    assert len(tracked0) == 1
    assert tracked0[0]["box"] == (10, 10, 50, 50)
    
    # Non-keyframe 1: intermediate frame
    tracked1 = tracker.update([], is_keyframe=False)
    assert len(tracked1) == 1
    
    # Keyframe 2: object moved slightly (overlapping IoU)
    det2 = [{"box": (14, 14, 50, 50), "category": "face", "score": 0.9}]
    tracked2 = tracker.update(det2, is_keyframe=True)
    assert len(tracked2) == 1
    assert tracked2[0]["box"] == (14, 14, 50, 50)

def test_video_metadata_extraction(tmp_path):
    """Verify video processor correctly reads dimensions, FPS, and duration."""
    test_vid = tmp_path / "meta_test.mp4"
    w, h, fps = 320, 240, 25.0
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(test_vid), fourcc, fps, (w, h))
    for _ in range(50):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        out.write(frame)
    out.release()

    processor = VideoProcessor()
    meta = processor.get_video_metadata(test_vid)
    assert meta["valid"] is True
    assert meta["width"] == w
    assert meta["height"] == h
    assert meta["total_frames"] == 50
    assert abs(meta["fps"] - fps) < 1.0

def test_video_processing_pipeline(tmp_path):
    """Verify end-to-end video processing and MP4 creation."""
    in_vid = tmp_path / "input_short.mp4"
    out_vid = tmp_path / "output_short.mp4"
    
    w, h, fps = 320, 240, 20.0
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(in_vid), fourcc, fps, (w, h))
    for i in range(15):
        frame = np.full((h, w, 3), 200, dtype=np.uint8)
        # Add target face
        cv2.circle(frame, (100, 100), 30, (180, 210, 240), -1)
        out.write(frame)
    out.release()

    processor = VideoProcessor()
    res = processor.process_video(
        input_path=in_vid,
        output_path=out_vid,
        detect_faces=True,
        detect_plates=False,
        preserve_audio=False,
        detection_interval=5
    )

    assert out_vid.exists()
    assert out_vid.stat().st_size > 0
    assert res["frames_processed"] == 15
    assert res["conservative_mode"] is True
