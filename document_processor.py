"""
PrivacyShield AI - Document Privacy Protection Engine
Handles genuine PDF text stream redaction with verification, scanned PDF OCR redaction,
and DOCX paragraph/table text anonymization.
"""

import os
import io
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import pymupdf  # PyMuPDF modern API
import docx
from PIL import Image
import numpy as np

import config
from pii_detector import PIIDetector
from ocr_processor import OCRProcessor
from redaction import redact_image

class DocumentProcessor:
    """
    Sanitizes PDF and DOCX documents by genuinely stripping PII data streams
    and verifying post-redaction unextractability.
    """
    
    def __init__(
        self,
        pii_detector: Optional[PIIDetector] = None,
        ocr_processor: Optional[OCRProcessor] = None
    ):
        self.pii_detector = pii_detector or PIIDetector()
        self.ocr_processor = ocr_processor or OCRProcessor()

    def process_searchable_pdf(
        self,
        input_path: Path,
        output_path: Path,
        custom_regex_list: Optional[List[str]] = None,
        selected_entities: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Genuinely redacts searchable PDFs by adding redaction annotations and applying them
        to scrub the underlying vector text stream. Verifies post-redaction extractability.
        """
        doc = pymupdf.open(str(input_path))
        num_pages = len(doc)
        total_detected = 0
        total_redacted = 0
        detections_by_category: Dict[str, int] = {}
        all_sensitive_values = []
        page_previews = []

        for page_num in range(num_pages):
            page = doc[page_num]
            page_text = page.get_text()
            
            if not page_text.strip():
                continue
                
            pii_items = self.pii_detector.detect_pii_in_text(page_text, custom_regex_list=custom_regex_list)
            
            # Filter by selected entities if provided
            if selected_entities:
                pii_items = [p for p in pii_items if p["entity_type"] in selected_entities]
                
            page_redactions = 0
            for item in pii_items:
                raw_val = item["text"].strip()
                if not raw_val or len(raw_val) < 2:
                    continue
                    
                ent_type = item["entity_type"]
                detections_by_category[ent_type] = detections_by_category.get(ent_type, 0) + 1
                total_detected += 1
                all_sensitive_values.append(raw_val)
                
                # Search for occurrences on the PDF page
                quads = page.search_for(raw_val)
                for quad in quads:
                    page.add_redact_annot(quad, fill=(0, 0, 0))
                    page_redactions += 1
                    total_redacted += 1
                    
            if page_redactions > 0:
                # Apply redactions to strip the actual underlying glyphs and content stream
                page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS)
                
            # Render a preview pixmap of the redacted page
            pix = page.get_pixmap(dpi=120)
            page_previews.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))

        # Save sanitized document with compression and garbage collection
        doc.save(
            str(output_path),
            deflate=True,
            garbage=4,
            clean=True
        )
        doc.close()

        # ==========================================
        # CRITICAL VERIFICATION: TEXT SCRUB AUDIT
        # ==========================================
        verification_passed = True
        verification_failures = []
        
        # Open the generated output file and attempt text extraction
        verify_doc = pymupdf.open(str(output_path))
        extracted_sanitized_text = ""
        for p in verify_doc:
            extracted_sanitized_text += p.get_text() + " "
        verify_doc.close()

        for s_val in set(all_sensitive_values):
            # Check if raw sensitive string can still be found in text stream
            if s_val in extracted_sanitized_text:
                verification_passed = False
                # Do NOT log the raw value; log its length/type
                verification_failures.append(f"Residual text match detected (length {len(s_val)})")

        return {
            "document_type": "searchable_pdf",
            "pages_processed": num_pages,
            "total_detected": total_detected,
            "total_redacted": total_redacted,
            "detections_by_category": detections_by_category,
            "verification_passed": verification_passed,
            "verification_failures": verification_failures,
            "page_previews": page_previews,
            "is_flattened": False
        }

    def process_scanned_pdf(
        self,
        input_path: Path,
        output_path: Path,
        custom_regex_list: Optional[List[str]] = None,
        selected_entities: Optional[List[str]] = None,
        redaction_method: str = "solid"
    ) -> Dict[str, Any]:
        """
        Processes scanned PDFs by rasterizing pages, performing OCR, masking detected
        sensitive text boxes on the image, and re-assembling into a flattened PDF.
        """
        doc = pymupdf.open(str(input_path))
        num_pages = len(doc)
        total_detected = 0
        total_redacted = 0
        detections_by_category: Dict[str, int] = {}
        redacted_images = []

        for page_num in range(num_pages):
            page = doc[page_num]
            # Render page to high-res image
            pix = page.get_pixmap(dpi=150)
            page_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            page_np = np.array(page_img)
            
            # Run OCR on page image
            ocr_tokens = self.ocr_processor.extract_text_with_boxes(page_np)
            spatial_pii = self.pii_detector.map_pii_to_spatial_boxes(
                ocr_tokens, custom_regex_list=custom_regex_list
            )
            
            if selected_entities:
                spatial_pii = [p for p in spatial_pii if p.get("entity_type") in selected_entities]
                
            for item in spatial_pii:
                ent = item.get("entity_type", "sensitive_text")
                detections_by_category[ent] = detections_by_category.get(ent, 0) + 1
                total_detected += 1
                
            redacted_np, count = redact_image(
                page_np,
                spatial_pii,
                method=redaction_method,
                padding_percent=config.DEFAULT_PADDING_PERCENT
            )
            total_redacted += count
            redacted_images.append(Image.fromarray(redacted_np))
            
        doc.close()

        # Re-assemble images into a flattened PDF
        if redacted_images:
            redacted_images[0].save(
                str(output_path),
                "PDF",
                resolution=150.0,
                save_all=True,
                append_images=redacted_images[1:]
            )

        return {
            "document_type": "scanned_pdf",
            "pages_processed": num_pages,
            "total_detected": total_detected,
            "total_redacted": total_redacted,
            "detections_by_category": detections_by_category,
            "verification_passed": True,  # Image rasterization burns redactions permanently
            "verification_failures": [],
            "page_previews": redacted_images,
            "is_flattened": True,
            "notice": "Output is flattened to image layers; selectable text is removed."
        }

    def process_docx(
        self,
        input_path: Path,
        output_path: Path,
        custom_regex_list: Optional[List[str]] = None,
        selected_entities: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Sanitizes DOCX documents by replacing sensitive PII in paragraphs, tables,
        headers, and footers with redaction tokens.
        """
        doc = docx.Document(str(input_path))
        total_detected = 0
        total_redacted = 0
        detections_by_category: Dict[str, int] = {}
        all_sensitive_values = []

        def sanitize_paragraph(p):
            nonlocal total_detected, total_redacted
            text = p.text
            if not text.strip():
                return
            pii_items = self.pii_detector.detect_pii_in_text(text, custom_regex_list=custom_regex_list)
            if selected_entities:
                pii_items = [item for item in pii_items if item["entity_type"] in selected_entities]
                
            for item in pii_items:
                raw_val = item["text"]
                ent = item["entity_type"]
                replacement = f"[REDACTED-{ent}]"
                if raw_val in p.text:
                    p.text = p.text.replace(raw_val, replacement)
                    detections_by_category[ent] = detections_by_category.get(ent, 0) + 1
                    total_detected += 1
                    total_redacted += 1
                    all_sensitive_values.append(raw_val)

        # 1. Process main document paragraphs
        for p in doc.paragraphs:
            sanitize_paragraph(p)
            
        # 2. Process table cells
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        sanitize_paragraph(p)
                        
        # 3. Process headers and footers
        for section in doc.sections:
            for p in section.header.paragraphs:
                sanitize_paragraph(p)
            for p in section.footer.paragraphs:
                sanitize_paragraph(p)

        doc.save(str(output_path))

        # Verification step for DOCX
        verification_passed = True
        verification_failures = []
        verify_doc = docx.Document(str(output_path))
        doc_text = " ".join([p.text for p in verify_doc.paragraphs])
        for t in verify_doc.tables:
            for r in t.rows:
                for c in r.cells:
                    doc_text += " " + c.text

        for s_val in set(all_sensitive_values):
            if s_val in doc_text:
                verification_passed = False
                verification_failures.append(f"Residual text match in DOCX (length {len(s_val)})")

        return {
            "document_type": "docx",
            "pages_processed": len(doc.paragraphs),
            "total_detected": total_detected,
            "total_redacted": total_redacted,
            "detections_by_category": detections_by_category,
            "verification_passed": verification_passed,
            "verification_failures": verification_failures,
            "page_previews": [],
            "is_flattened": False
        }
