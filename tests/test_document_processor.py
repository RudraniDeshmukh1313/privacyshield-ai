"""
Integration tests for PrivacyShield AI - Document Privacy Protection Engine
Verifies genuine vector text scrubbing in PDFs and text replacement in DOCX.
"""

from pathlib import Path
import pytest
import pymupdf
import docx

from document_processor import DocumentProcessor
import config

def test_pdf_genuine_redaction_and_unextractability(tmp_path):
    """
    Critical security test:
    Ensures that sensitive text is completely removed from the PDF content stream
    and CANNOT be extracted via text extraction or copy-paste after redaction.
    """
    # 1. Create a synthetic test PDF with known PII
    test_pdf_path = tmp_path / "test_confidential.pdf"
    redacted_pdf_path = tmp_path / "redacted_output.pdf"
    
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=500)
    secret_email = "supersecret.agent@classified.gov"
    secret_ssn = "111-22-3333"
    content = f"Public Header\nContact: {secret_email}\nIdentity: {secret_ssn}\nPublic Footer"
    page.insert_textbox(pymupdf.Rect(50, 50, 450, 450), content, fontsize=12)
    doc.save(str(test_pdf_path))
    doc.close()

    # Verify original file contains the secrets
    orig_doc = pymupdf.open(str(test_pdf_path))
    orig_text = orig_doc[0].get_text()
    orig_doc.close()
    assert secret_email in orig_text
    assert secret_ssn in orig_text

    # 2. Process with DocumentProcessor
    processor = DocumentProcessor()
    report = processor.process_searchable_pdf(test_pdf_path, redacted_pdf_path)

    # 3. Assert report results
    assert report["total_redacted"] >= 2
    assert report["verification_passed"] is True
    assert len(report["verification_failures"]) == 0

    # 4. Independent Verification: Read back sanitized PDF directly
    sanitized_doc = pymupdf.open(str(redacted_pdf_path))
    sanitized_text = sanitized_doc[0].get_text()
    sanitized_doc.close()

    # The sensitive strings MUST NOT exist in the output text stream
    assert secret_email not in sanitized_text
    assert secret_ssn not in sanitized_text
    # Public non-sensitive text MUST still be present
    assert "Public Header" in sanitized_text
    assert "Public Footer" in sanitized_text

def test_docx_text_redaction_and_verification(tmp_path):
    """
    Ensures that sensitive text in DOCX documents is replaced with redaction tokens
    and verified not to linger in the saved file.
    """
    test_docx_path = tmp_path / "test_client.docx"
    redacted_docx_path = tmp_path / "test_client_redacted.docx"

    secret_phone = "555-019-8877"
    secret_pan = "ABCDE9999Z"

    doc = docx.Document()
    doc.add_paragraph(f"Client Phone: {secret_phone}")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "PAN"
    table.rows[0].cells[1].text = secret_pan
    doc.save(str(test_docx_path))

    processor = DocumentProcessor()
    report = processor.process_docx(test_docx_path, redacted_docx_path)

    assert report["total_redacted"] >= 2
    assert report["verification_passed"] is True

    # Read back sanitized DOCX
    verify_doc = docx.Document(str(redacted_docx_path))
    all_text = " ".join([p.text for p in verify_doc.paragraphs])
    for t in verify_doc.tables:
        for r in t.rows:
            for c in r.cells:
                all_text += " " + c.text

    assert secret_phone not in all_text
    assert secret_pan not in all_text
    assert "[REDACTED-" in all_text
