"""
PrivacyShield AI - Audit and Redaction Report Generator
Produces structured, transparent reports of privacy processing without persisting raw PII.
"""

import json
import time
from typing import Dict, Any, List, Optional
from pathlib import Path

class ReportGenerator:
    """
    Generates privacy protection audit reports distinguishing detected, proposed,
    redacted, and verified security metrics.
    """

    @staticmethod
    def generate_report(
        job_type: str,
        input_filename: str,
        output_filename: str,
        processing_stats: Dict[str, Any],
        active_detectors: List[str],
        categories_enabled: List[str],
        redaction_method: str = "blur",
        verification_passed: bool = True,
        verification_warnings: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Creates a structured audit dictionary.
        """
        warnings = verification_warnings or []
        
        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "job_type": job_type,
            "input_file": input_filename,
            "output_file": output_filename,
            "redaction_method": redaction_method,
            "categories_enabled": categories_enabled,
            "detectors_used": active_detectors,
            "metrics": {
                "total_items_detected": processing_stats.get("total_detected", 0),
                "total_items_redacted": processing_stats.get("total_redacted", 0),
                "breakdown_by_category": processing_stats.get("detections_by_category", {}),
                "processing_time_sec": processing_stats.get("processing_time_sec", 0.0),
                "frames_processed": processing_stats.get("frames_processed", 0),
                "pages_processed": processing_stats.get("pages_processed", 0)
            },
            "security_verification": {
                "status": "PASS" if verification_passed else "WARNING",
                "verification_passed": verification_passed,
                "warnings_count": len(warnings),
                "warnings": warnings
            },
            "system_limitations_notice": (
                "PrivacyShield AI employs state-of-the-art probabilistic computer vision "
                "and NLP models. Detection coverage is subject to image quality, lighting, "
                "occlusion, unusual face angles, handwritten variations, and document compression. "
                "Users must inspect the final exported file before public dissemination."
            )
        }
        return report

    @staticmethod
    def to_markdown(report: Dict[str, Any]) -> str:
        """Converts an audit report into formatted Markdown."""
        m = report["metrics"]
        v = report["security_verification"]
        
        md = f"### 🛡️ PrivacyShield AI — Redaction Audit Report\n\n"
        md += f"- **Timestamp:** `{report['timestamp']}`\n"
        md += f"- **Job Category:** `{report['job_type'].upper()}`\n"
        md += f"- **Input File:** `{report['input_file']}`\n"
        md += f"- **Protected Output:** `{report['output_file']}`\n"
        md += f"- **Redaction Technique:** `{report['redaction_method']}`\n"
        md += f"- **Active Detectors:** {', '.join(report['detectors_used'])}\n\n"
        
        md += "#### 📊 Summary Metrics\n"
        md += f"| Metric | Value |\n| :--- | :--- |\n"
        md += f"| Items Detected | **{m['total_items_detected']}** |\n"
        md += f"| Items Successfully Redacted | **{m['total_items_redacted']}** |\n"
        if m.get("pages_processed"):
            md += f"| Pages Processed | **{m['pages_processed']}** |\n"
        if m.get("frames_processed"):
            md += f"| Video Frames Processed | **{m['frames_processed']}** |\n"
        md += f"| Processing Duration | **{m['processing_time_sec']}s** |\n\n"
        
        if m["breakdown_by_category"]:
            md += "#### 🏷️ Detections by Category\n"
            for cat, count in m["breakdown_by_category"].items():
                md += f"- **{cat.replace('_', ' ').title()}:** {count}\n"
            md += "\n"
            
        status_badge = "🟢 VERIFIED CLEAN" if v["status"] == "PASS" else "⚠️ ATTENTION REQUIRED"
        md += f"#### 🔍 Content Verification Status: {status_badge}\n"
        if v["warnings"]:
            md += "> [!WARNING]\n"
            for w in v["warnings"]:
                md += f"> - {w}\n"
        else:
            md += "> [!NOTE]\n> Post-redaction text stream audit confirmed no residual sensitive tokens remain extractable.\n"
            
        md += "\n---\n"
        md += f"> [!IMPORTANT]\n> {report['system_limitations_notice']}\n"
        return md

    @staticmethod
    def to_json(report: Dict[str, Any]) -> str:
        """Converts an audit report to a formatted JSON string."""
        return json.dumps(report, indent=2)
