"""
PrivacyShield AI - Sensitive Text & Identity Protection Engine
Integrates Microsoft Presidio with country-specific identity recognizers and OCR spatial mapping.
"""

import re
from typing import List, Dict, Any, Tuple, Optional
import config

class PIIDetector:
    """
    Detects Personally Identifiable Information (PII) using Microsoft Presidio,
    augmented with custom regular expressions for Indian, US, and international IDs.
    """
    
    def __init__(
        self,
        min_score: float = config.DEFAULT_PII_SCORE_THRESHOLD,
        enabled_entities: Optional[List[str]] = None
    ):
        self.min_score = min_score
        self.enabled_entities = enabled_entities or config.PII_ENTITIES
        self.analyzer = None
        self._init_presidio()

    def _init_presidio(self) -> None:
        """Initializes Presidio AnalyzerEngine and registers custom recognizers."""
        try:
            from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern
            from presidio_analyzer.nlp_engine import SpacyNlpEngine
            
            # Use lightweight local spacy pipeline
            nlp_engine = SpacyNlpEngine(models={"en": "en_core_web_sm"})
            self.analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
            
            # 1. Custom Recognizer: Indian Aadhaar Number (12 digits, cannot start with 0 or 1)
            aadhaar_pattern = Pattern(
                name="aadhaar_pattern",
                regex=r"\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b",
                score=0.85
            )
            aadhaar_recognizer = PatternRecognizer(
                supported_entity="AADHAAR_NUMBER",
                patterns=[aadhaar_pattern],
                context=["aadhaar", "uid", "unique identification", "gov", "india", "identity"]
            )
            self.analyzer.registry.add_recognizer(aadhaar_recognizer)
            
            # 2. Custom Recognizer: Indian PAN Number (5 letters, 4 digits, 1 letter)
            pan_pattern = Pattern(
                name="pan_pattern",
                regex=r"\b[A-Z]{5}[0-9]{4}[A-Z]{1}\b",
                score=0.90
            )
            pan_recognizer = PatternRecognizer(
                supported_entity="PAN_NUMBER",
                patterns=[pan_pattern],
                context=["pan", "income tax", "permanent account", "taxpayer"]
            )
            self.analyzer.registry.add_recognizer(pan_recognizer)
            
            # 3. Custom Recognizer: Passport Numbers (with surrounding context)
            passport_pattern = Pattern(
                name="passport_pattern",
                regex=r"\b[A-Z][0-9]{7,8}\b",
                score=0.75
            )
            passport_recognizer = PatternRecognizer(
                supported_entity="PASSPORT_NUMBER",
                patterns=[passport_pattern],
                context=["passport", "passport no", "republic", "nationality", "travel document"]
            )
            self.analyzer.registry.add_recognizer(passport_recognizer)
            
        except Exception:
            # Fallback to pure regex engine if Presidio or spaCy encounters initialization issue
            self.analyzer = None

    def detect_pii_in_text(
        self,
        text: str,
        custom_regex_list: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Scans raw text string and identifies sensitive PII entities.
        Returns detection objects with entity type, start/end span, text snippet, and score.
        """
        if not text or not text.strip():
            return []
            
        results: List[Dict[str, Any]] = []
        seen_spans = set()
        
        # 1. Run Presidio Analyzer if available
        if self.analyzer:
            try:
                # Map our entity list to Presidio standard names
                presidio_entities = [e for e in self.enabled_entities if e not in ("AADHAAR_NUMBER", "PAN_NUMBER")]
                if "AADHAAR_NUMBER" in self.enabled_entities:
                    presidio_entities.append("AADHAAR_NUMBER")
                if "PAN_NUMBER" in self.enabled_entities:
                    presidio_entities.append("PAN_NUMBER")
                    
                analyzer_results = self.analyzer.analyze(
                    text=text,
                    language="en",
                    entities=presidio_entities,
                    score_threshold=self.min_score
                )
                
                for res in analyzer_results:
                    val = text[res.start:res.end].strip()
                    if not val:
                        continue
                    span_key = (res.start, res.end)
                    if span_key not in seen_spans:
                        seen_spans.add(span_key)
                        results.append({
                            "entity_type": res.entity_type,
                            "start": res.start,
                            "end": res.end,
                            "text": val,
                            "score": float(res.score),
                            "detector": "presidio"
                        })
            except Exception:
                pass
                
        # 2. Rule-Based Regex Checks (handles Aadhaar, PAN, emails, phones, SSN directly)
        regex_rules = [
            ("EMAIL_ADDRESS", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", 0.95),
            ("PHONE_NUMBER", r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b", 0.75),
            ("US_SSN", r"\b\d{3}-\d{2}-\d{4}\b", 0.90),
            ("AADHAAR_NUMBER", r"\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b", 0.85),
            ("PAN_NUMBER", r"\b[A-Z]{5}[0-9]{4}[A-Z]{1}\b", 0.90),
            ("CREDIT_CARD", r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|6(?:011|5[0-9]{2})[0-9]{12})\b", 0.85),
            ("DATE_TIME", r"\b(?:0?[1-9]|[12][0-9]|3[01])[-/.](?:0?[1-9]|1[012])[-/.](?:19|20)\d\d\b", 0.70)
        ]
        
        for entity_type, pattern, base_score in regex_rules:
            if entity_type not in self.enabled_entities:
                continue
            for m in re.finditer(pattern, text, re.IGNORECASE):
                span_key = (m.start(), m.end())
                if span_key not in seen_spans:
                    seen_spans.add(span_key)
                    results.append({
                        "entity_type": entity_type,
                        "start": m.start(),
                        "end": m.end(),
                        "text": m.group(0),
                        "score": base_score,
                        "detector": "regex_rule"
                    })
                    
        # 3. Custom User-Supplied Regex Patterns
        if custom_regex_list:
            for pattern_str in custom_regex_list:
                try:
                    compiled = re.compile(pattern_str, re.IGNORECASE)
                    for m in compiled.finditer(text):
                        span_key = (m.start(), m.end())
                        if span_key not in seen_spans:
                            seen_spans.add(span_key)
                            results.append({
                                "entity_type": "CUSTOM_PATTERN",
                                "start": m.start(),
                                "end": m.end(),
                                "text": m.group(0),
                                "score": 1.0,
                                "detector": "user_regex"
                            })
                except re.error:
                    continue

        return results

    def map_pii_to_spatial_boxes(
        self,
        ocr_items: List[Dict[str, Any]],
        custom_regex_list: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Maps detected text PII to image pixel coordinates using OCR tokens.
        Matches both exact tokens and concatenated multi-token entities.
        """
        if not ocr_items:
            return []
            
        full_text = " ".join([item["text"] for item in ocr_items])
        pii_results = self.detect_pii_in_text(full_text, custom_regex_list=custom_regex_list)
        
        spatial_detections: List[Dict[str, Any]] = []
        
        # Check individual OCR tokens first for sensitive matches
        for ocr in ocr_items:
            token_text = ocr["text"]
            token_pii = self.detect_pii_in_text(token_text, custom_regex_list=custom_regex_list)
            if token_pii:
                top_entity = token_pii[0]
                spatial_detections.append({
                    "category": "sensitive_text",
                    "entity_type": top_entity["entity_type"],
                    "text": token_text,
                    "box": ocr["box"],
                    "score": top_entity["score"],
                    "detector": top_entity["detector"]
                })
                
        # Also check multi-token spans if full text contains matched PII
        for pii in pii_results:
            target_val = pii["text"].strip().lower()
            # If target_val spans across tokens, merge their bounding boxes
            matched_boxes = []
            for ocr in ocr_items:
                ocr_word = ocr["text"].strip().lower()
                if ocr_word in target_val or target_val in ocr_word:
                    matched_boxes.append(ocr["box"])
                    
            if matched_boxes:
                # Union the bounding boxes
                min_x = min(b[0] for b in matched_boxes)
                min_y = min(b[1] for b in matched_boxes)
                max_x = max(b[0] + b[2] for b in matched_boxes)
                max_y = max(b[1] + b[3] for b in matched_boxes)
                merged_box = (min_x, min_y, max_x - min_x, max_y - min_y)
                
                # Check for duplicates
                if not any(d.get("box") == merged_box for d in spatial_detections):
                    spatial_detections.append({
                        "category": "sensitive_text",
                        "entity_type": pii["entity_type"],
                        "text": pii["text"],
                        "box": merged_box,
                        "score": pii["score"],
                        "detector": pii["detector"]
                    })
                    
        return spatial_detections
