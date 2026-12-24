# 🛡️ PrivacyShield AI — Intelligent Video and Document Privacy Protection System

![Python Version](https://img.shields.io/badge/Python-3.11%20%7C%203.13-blue.svg)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red.svg)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV-green.svg)
![AI Detection](https://img.shields.io/badge/Models-MediaPipe%20%7C%20YOLOv8%20%7C%20Presidio-brightgreen.svg)
![Privacy](https://img.shields.io/badge/Processing-100%25%20Local-purple.svg)
![Tests](https://img.shields.io/badge/Tests-24%20Passing-success.svg)

**PrivacyShield AI** is a production-oriented, local privacy protection platform designed to detect and anonymize Personally Identifiable Information (**PII**), human faces, vehicle license plates, and identity documents in uploaded videos, images, and documents.

Built to address strict modern data protection standards (GDPR, HIPAA, and DPDP Act), PrivacyShield AI processes all media locally in an air-gapped environment without dispatching sensitive personal data to third-party cloud APIs.

---

## 🌟 Key Features

- **Multi-Engine Face Anonymization**: Google MediaPipe Short-Range Face Detection coupled with OpenCV Zoo YuNet DNN fallback for multi-angle face coverage with configurable Gaussian blur, pixelation, or opaque masking.
- **Vehicle License Plate Detection**: Ultralytics YOLOv8 object detection paired with high-contrast morphological contour analysis for plate localization.
- **Genuine PDF Vector Text Scrubbing**: Employs PyMuPDF content-stream redaction (`apply_redactions`) to permanently delete font glyphs and vector text rather than superficially painting black rectangles over extractable text.
- **Post-Redaction Content Audit**: Automatically verifies that redacted text strings are 100% unextractable through clipboard copying or text stream extraction.
- **Scanned PDF & Image Document Support**: Automated page rasterization, EasyOCR character detection, spatial PII mapping, and flattened PDF re-assembly.
- **Word (DOCX) Sanitization**: Structural paragraph, table, header, and footer entity scrubbing with clean redaction tokens.
- **Video Spatial Tracking with Audio Preservation**: Keyframe detection combined with Intersection-over-Union (`SimpleBoxTracker`) spatial tracking and lossless audio stream remuxing via bundled FFmpeg binaries.
- **Interactive Review & Manual Redaction**: Human-in-the-loop preview interface allowing privacy officers to toggle proposed regions, input manual bounding coordinates, or apply custom regex patterns.
- **Tamper-Evident Audit Reports**: Generates detailed, downloadable JSON and Markdown audit reports tracking detection counts, redaction techniques, and security verification results without storing raw sensitive PII.

---

## 🏛️ System Architecture

```
                               ┌─────────────────────────────────────────┐
                               │           Streamlit Dashboard           │
                               │  (Video, Image, Document, Audit Review) │
                               └────────────────────┬────────────────────┘
                                                    │
                               ┌────────────────────▼────────────────────┐
                               │           Security Validators           │
                               │  (Path Traversal, MIME, Size Limits)    │
                               └────────────────────┬────────────────────┘
                                                    │
                 ┌──────────────────────────────────┼──────────────────────────────────┐
                 │                                  │                                  │
   ┌─────────────▼─────────────┐      ┌─────────────▼─────────────┐      ┌─────────────▼─────────────┐
   │      Video Processor      │      │      Image Processor      │      │    Document Processor     │
   │  • Keyframe Inference     │      │  • Multi-Engine Pipeline  │      │  • Searchable PDF Scrub   │
   │  • Spatial Box Tracking   │      │  • Bounding Box Normalizer│      │  • Scanned OCR Redaction  │
   │  • FFmpeg Audio Remuxing  │      │  • Interactive Review     │      │  • Word DOCX Sanitization │
   └─────────────┬─────────────┘      └─────────────┬─────────────┘      └─────────────┬─────────────┘
                 │                                  │                                  │
                 └──────────────────────────────────┼──────────────────────────────────┘
                                                    │
        ┌───────────────────────────────────────────┼───────────────────────────────────────────┐
        │                                           │                                           │
┌───────▼────────┐                         ┌────────▼────────┐                         ┌────────▼────────┐
│  Face Engine   │                         │  Plate Engine   │                         │   Text Engine   │
│ • MediaPipe    │                         │ • YOLOv8n       │                         │ • EasyOCR       │
│ • OpenCV YuNet │                         │ • Morphology    │                         │ • Presidio NLP  │
└────────────────┘                         └─────────────────┘                         └─────────────────┘
```

---

## 📁 Project Directory Structure

```
privacyshield-ai/
├── app.py                      # Main Streamlit dashboard interface
├── config.py                   # Central configuration, paths, thresholds, and defaults
├── validators.py               # Security validation (traversal defense, MIME, file size)
├── redaction.py                # Core redaction algorithms (blur, pixelation, solid mask)
├── face_detector.py            # Dual-engine face detector (MediaPipe + YuNet)
├── plate_detector.py           # License plate detector (YOLOv8 + morphology fallback)
├── ocr_processor.py            # EasyOCR wrapper with normalized bounding boxes
├── pii_detector.py             # Microsoft Presidio NLP + Aadhaar/PAN regex recognizers
├── document_processor.py       # PDF genuine redaction, verification, and DOCX sanitization
├── video_processor.py          # Frame-by-frame tracker and audio stream preservation
├── report_generator.py         # Audit report and history exporter
├── pytest.ini                  # Pytest configuration
├── requirements.txt            # Pinned, tested Python dependencies
├── .gitignore                  # Git ignore rules for caches, weights, and temp files
├── .env.example                # Sample environment variables
├── models/                     # Downloaded model weights (blaze_face, yunet, yolov8n, easyocr)
├── sample_data/                # Synthetic test media generator and safe demonstration files
│   ├── generate_samples.py
│   ├── sample_id_card.png
│   ├── sample_employee_record.pdf
│   ├── sample_customer_record.docx
│   └── sample_street_clip.mp4
└── tests/                      # Automated unit and integration test suite
    ├── test_redaction.py
    ├── test_face_detector.py
    ├── test_pii_detector.py
    ├── test_document_processor.py
    ├── test_validators.py
    └── test_video_processor.py
```

---

## ⚙️ Installation & Setup Guide

### 1. Prerequisites
- Python 3.11 or Python 3.13
- macOS (Apple Silicon or Intel), Linux, or Windows

### 2. Clone or Enter Project Directory
```bash
cd /Users/rudranideshmukh/.gemini/antigravity/scratch/privacyshield-ai
```

### 3. Create & Activate Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Download Model Weights
The core models can be downloaded using standard commands:

```bash
# Download spaCy English NLP model for Presidio
python -m spacy download en_core_web_sm

# Download MediaPipe BlazeFace short-range model (224 KB)
curl -L -o models/blaze_face_short_range.tflite https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite

# Download OpenCV Zoo YuNet face model (227 KB)
curl -L -o models/face_detection_yunet_2023mar.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx

# Download YOLOv8n object detection weights (6.2 MB)
python -c "from ultralytics import YOLO; YOLO('models/yolov8n.pt')"
```

---

## 🚀 Running the Application

Launch the Streamlit dashboard:

```bash
python -m streamlit run app.py
```

The application will launch in your browser at `http://localhost:8501`.

---

## 🧪 Running Automated Tests

Run the full automated test suite covering all 24 unit and integration tests:

```bash
python -m pytest tests/ -v
```

Expected output:
```
======================= 24 passed in 8.04s =======================
```

---

## 🔍 Step-by-Step Demonstration Walkthrough

### 1. Video Privacy Protection
1. Navigate to **Video Protection** in the sidebar.
2. Click **"Load Test Video"** or upload an MP4/MOV file.
3. Review video metadata (framerate, dimensions, duration).
4. Select detection categories: **Faces**, **License Plates**, and **Preserve Audio**.
5. Click **"🚀 Process & Redact Video"**.
6. Observe real-time progress and side-by-side preview of the protected video.
7. Click **"⬇️ Download Protected MP4"**.

### 2. Image Privacy Protection
1. Navigate to **Image Protection**.
2. Click **"Load Test ID Badge"** or upload an image.
3. Click **"🔍 Scan for Sensitive Information"**.
4. Examine the proposed bounding boxes and deselect any unwanted categories.
5. Choose **Blur**, **Pixelate**, or **Solid Mask**.
6. Download the sanitized output image.

### 3. Document Privacy Protection
1. Navigate to **Document Protection**.
2. Click **"Test PDF"** or upload a confidential PDF or DOCX file.
3. Select which PII entities to scrub (e.g. `PERSON`, `EMAIL`, `PHONE`, `SSN`, `AADHAAR_NUMBER`, `PAN_NUMBER`).
4. Click **"🚀 Sanitize Document"**.
5. Check the **Content Scrubbing Audit: VERIFIED CLEAN** badge confirming that underlying vector glyphs were removed from the PDF content stream.
6. Download the sanitized document.

### 4. Audit Trail & Compliance Reports
1. Navigate to **Audit Reports**.
2. Review the structured audit cards detailing timestamp, job type, items detected, items redacted, and verification pass/fail status.
3. Click **"⬇️ Export JSON Audit Trail"** to export compliance records.

---

## 🔒 Security & Privacy Principles

1. **Zero Data Egress**: All detection inference, OCR, and encoding run 100% locally on the host machine.
2. **Cryptographic Temporary Storage**: Temporary files are stored with unpredictable UUID prefixes in an isolated temp directory and safely purged immediately after processing.
3. **Genuine Redaction vs. Superficial Masking**: Naive PDF redactions place black rectangles as visual annotations over text, leaving the underlying text stream extractable. PrivacyShield AI uses PyMuPDF's low-level content-stream sanitization to physically scrub text glyphs and runs an automated verification check to verify zero extractability.
4. **No Raw PII Logging**: Audit logs record only entity types, counts, and detection timestamps, never persisting raw sensitive names, phone numbers, or account credentials.

---

## ⚠️ Limitations & AI Disclosure

- **Probabilistic Detection**: Object and face detectors rely on neural networks trained on specific datasets. Detection accuracy may vary under extreme lighting conditions, severe motion blur, or unusual camera angles.
- **Conservative Mode**: We recommend keeping **Conservative Privacy Mode** enabled to expand bounding box margins by 30% and mitigate edge boundary omissions.
- **Manual Oversight**: Automated AI redaction should always be paired with human verification before publishing sensitive legal or healthcare documents.
