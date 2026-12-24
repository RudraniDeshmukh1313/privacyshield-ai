"""
PrivacyShield AI - Synthetic Sample Data Generator
Generates realistic, legally safe test files (images, PDF, DOCX, and video)
for local testing and viva demonstrations without containing any real personal information.
"""

import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import pymupdf
import docx

BASE_DIR = Path(__file__).resolve().parent

def create_sample_image(output_path: Path):
    """Creates a synthetic image with an illustrated face, license plate, and ID badge."""
    w, h = 640, 480
    img = np.full((h, w, 3), 240, dtype=np.uint8)
    
    # 1. Draw a realistic face-like illustration (skin tone, eyes, mouth)
    face_center = (200, 200)
    face_radius = 80
    cv2.circle(img, face_center, face_radius, (180, 210, 240), -1)  # skin tone
    cv2.circle(img, (175, 180), 12, (255, 255, 255), -1)          # left eye
    cv2.circle(img, (175, 180), 5, (0, 0, 0), -1)                  # left pupil
    cv2.circle(img, (225, 180), 12, (255, 255, 255), -1)          # right eye
    cv2.circle(img, (225, 180), 5, (0, 0, 0), -1)                  # right pupil
    cv2.ellipse(img, (200, 230), (30, 15), 0, 0, 180, (50, 50, 180), 3) # smile
    
    # 2. Draw a vehicle license plate
    plate_x, plate_y, plate_w, plate_h = 360, 280, 220, 70
    cv2.rectangle(img, (plate_x, plate_y), (plate_x + plate_w, plate_y + plate_h), (255, 255, 255), -1)
    cv2.rectangle(img, (plate_x, plate_y), (plate_x + plate_w, plate_y + plate_h), (0, 0, 0), 2)
    # Country badge
    cv2.rectangle(img, (plate_x, plate_y), (plate_x + 35, plate_y + plate_h), (200, 50, 0), -1)
    cv2.putText(img, "IND", (plate_x + 5, plate_y + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, "MH 12 AB 1234", (plate_x + 45, plate_y + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    # 3. Draw an identity card badge with sensitive text
    card_x, card_y, card_w, card_h = 360, 80, 240, 150
    cv2.rectangle(img, (card_x, card_y), (card_x + card_w, card_y + card_h), (250, 250, 250), -1)
    cv2.rectangle(img, (card_x, card_y), (card_x + card_w, card_y + card_h), (120, 120, 120), 1)
    cv2.putText(img, "IDENTITY BADGE", (card_x + 15, card_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 0, 0), 2)
    cv2.putText(img, "Name: Jane Doe", (card_x + 15, card_y + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.putText(img, "Phone: 555-019-2834", (card_x + 15, card_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.putText(img, "Aadhaar: 3456 7890 1234", (card_x + 15, card_y + 105), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.putText(img, "Email: jane.doe@example.org", (card_x + 15, card_y + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
    
    cv2.imwrite(str(output_path), img)
    print(f"Created sample image: {output_path}")


def create_sample_pdf(output_path: Path):
    """Creates a synthetic multi-paragraph PDF document containing searchable PII."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842) # A4 size
    
    text = (
        "CONFIDENTIAL MEDICAL & EMPLOYEE PROFILE\n\n"
        "Employee Information:\n"
        "Full Legal Name: Sarah Jenkins\n"
        "Date of Birth: 14/08/1992\n"
        "Contact Email: sarah.jenkins@securefirm.corp\n"
        "Direct Contact Phone: +1-555-019-4829\n"
        "Residential Address: 404 Elmwood Terrace, Springfield, IL\n\n"
        "Government Identification Numbers:\n"
        "Social Security Number (SSN): 123-45-6789\n"
        "Permanent Account Number (PAN): ABCDE1234F\n"
        "Unique Identity Aadhaar ID: 4567 8901 2345\n\n"
        "Financial & Banking Data:\n"
        "Primary Credit Card: 4111 2222 3333 4444\n"
        "Bank Account IBAN: GB29NWBK60161331926819\n\n"
        "Internal Disciplinary & Health Records:\n"
        "Patient exhibits severe allergy symptoms to penicillin compounds. Emergency contact:\n"
        "Dr. Robert Sterling, Chief Medical Officer, Tel: 555-014-9922.\n\n"
        "This confidential record is protected under strict organizational data privacy policies."
    )
    
    # Insert text into page
    rect = pymupdf.Rect(50, 60, 545, 780)
    page.insert_textbox(rect, text, fontsize=11, fontname="helv", color=(0.1, 0.1, 0.1))
    
    doc.save(str(output_path))
    doc.close()
    print(f"Created sample PDF: {output_path}")


def create_sample_docx(output_path: Path):
    """Creates a synthetic Word DOCX file with PII in paragraphs and tables."""
    doc = docx.Document()
    doc.add_heading("Customer Account Verification Record", level=1)
    
    doc.add_paragraph("Customer Full Name: Michael Vance")
    doc.add_paragraph("Registered Email: michael.vance@dataprotect.net")
    doc.add_paragraph("Telephone Contact: 555-018-7734")
    doc.add_paragraph("Government Identification Number (SSN): 987-65-4321")
    doc.add_paragraph("Aadhaar Identity Number: 9876 5432 1098")
    
    # Add table with account data
    table = doc.add_table(rows=1, cols=3)
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = "Field Description"
    hdr_cells[1].text = "Stored Value"
    hdr_cells[2].text = "Security Classification"
    
    data = [
        ("Account Holder", "Michael Vance", "Confidential"),
        ("PAN Card", "BKZPV9912K", "Strictly Restricted"),
        ("Payment Card", "5500 0000 0000 0004", "PCI-DSS Controlled")
    ]
    
    for desc, val, sec in data:
        row = table.add_row()
        row.cells[0].text = desc
        row.cells[1].text = val
        row.cells[2].text = sec
        
    doc.save(str(output_path))
    print(f"Created sample DOCX: {output_path}")


def create_sample_video(output_path: Path, num_frames: int = 40):
    """Creates a synthetic test video with an animated face and moving license plate."""
    w, h = 480, 360
    fps = 20.0
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
    
    for i in range(num_frames):
        frame = np.full((h, w, 3), 235, dtype=np.uint8)
        
        # Animate a moving face horizontally
        face_x = int(100 + i * 5)
        face_y = 120
        cv2.circle(frame, (face_x, face_y), 45, (180, 210, 240), -1)
        cv2.circle(frame, (face_x - 12, face_y - 8), 6, (0, 0, 0), -1)
        cv2.circle(frame, (face_x + 12, face_y - 8), 6, (0, 0, 0), -1)
        cv2.ellipse(frame, (face_x, face_y + 15), (15, 8), 0, 0, 180, (50, 50, 180), 2)
        
        # Animate a moving license plate
        plate_x = int(50 + i * 3)
        plate_y = 260
        cv2.rectangle(frame, (plate_x, plate_y), (plate_x + 160, plate_y + 45), (255, 255, 255), -1)
        cv2.rectangle(frame, (plate_x, plate_y), (plate_x + 160, plate_y + 45), (0, 0, 0), 2)
        cv2.putText(frame, "KA 01 AB 9999", (plate_x + 15, plate_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
        
        out.write(frame)
        
    out.release()
    print(f"Created sample video: {output_path}")


def generate_all():
    create_sample_image(BASE_DIR / "sample_id_card.png")
    create_sample_pdf(BASE_DIR / "sample_employee_record.pdf")
    create_sample_docx(BASE_DIR / "sample_customer_record.docx")
    create_sample_video(BASE_DIR / "sample_street_clip.mp4")

if __name__ == "__main__":
    generate_all()
