"""
Answer Parser Module
Parses raw OCR output into structured entities:
- Student ID (with OCR O/0 normalization)
- Question ID
- Extracted Question Text
- Student Answer Text
"""

import re
from typing import Dict, Any, Optional, List

class AnswerParser:
    """Robust parser for extracting structured assignment fields from OCR text."""

    @staticmethod
    def normalize_student_id(raw_id: str) -> str:
        """
        Normalizes OCR misreads such as letter 'O' instead of digit '0'.
        E.g., 'MCAOO1' -> 'MCA001', 'mca002' -> 'MCA002'
        """
        clean = raw_id.strip().upper()
        m = re.match(r"^(MCA)([O0-9]{3})$", clean)
        if m:
            prefix, digits_part = m.groups()
            normalized_digits = digits_part.replace("O", "0")
            return f"{prefix}{normalized_digits}"
        return clean

    @classmethod
    def parse(cls, raw_ocr_text: str, detected_lines: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Parses raw text and line items into structured fields.
        """
        if not raw_ocr_text or not raw_ocr_text.strip():
            return {
                "student_id": "",
                "question_id": "",
                "extracted_question": "",
                "student_answer": "",
                "is_complete": False,
                "warnings": ["OCR output was empty."]
            }

        lines = [line.strip() for line in raw_ocr_text.split("\n") if line.strip()]
        warnings = []

        # 1. Parse Student ID
        student_id = ""
        student_id_pattern = re.compile(r"(?:Student\s*(?:ID|Id|id)[\s.:#]*)?([A-Za-z]{3}[O0-9]{3})", re.IGNORECASE)
        for line in lines[:8]:
            m = student_id_pattern.search(line)
            if m:
                student_id = cls.normalize_student_id(m.group(1))
                break

        if not student_id:
            m_all = re.search(r"\b(MCA[O0-9]{3})\b", raw_ocr_text, re.IGNORECASE)
            if m_all:
                student_id = cls.normalize_student_id(m_all.group(1))
            else:
                warnings.append("Could not automatically identify Student ID.")

        # 2. Parse Question ID
        question_id = ""
        qid_pattern = re.compile(r"(?:Question[\s.:#]*)*(Q[0-9]+)\b", re.IGNORECASE)
        for line in lines[:10]:
            m = qid_pattern.search(line)
            if m:
                question_id = m.group(1).upper()
                break

        if not question_id:
            m_num = re.search(r"Question[\s.:#]+([1-8])\b", raw_ocr_text, re.IGNORECASE)
            if m_num:
                question_id = f"Q{m_num.group(1)}"
            else:
                warnings.append("Could not automatically identify Question ID.")

        # 3. Locate Question and Answer sections
        q_lines = []
        ans_lines = []
        mode = "HEADER"  # transitions: HEADER -> QUESTION -> ANSWER -> END

        for line in lines:
            line_clean = line.strip()
            line_lower = line_clean.lower()

            # Ignore header document titles
            if "student answer sheet" in line_lower or "mca department" in line_lower:
                continue

            if "end of answer" in line_lower:
                mode = "END"
                continue

            # Check if this line marks the start of Student Answer
            if re.match(r"^student\s*answer[\s.:#]*", line_lower):
                mode = "ANSWER"
                # If there's answer text on the same line after the marker
                remainder = re.sub(r"^student\s*answer[\s.:#]*", "", line_clean, flags=re.IGNORECASE).strip()
                if remainder:
                    ans_lines.append(remainder)
                continue

            # Check if this line marks the Question
            if re.match(r"^question[\s.:#]*", line_lower):
                # If Question: Q1, skip just the Q1 marker or extract question text
                remainder = re.sub(r"^question[\s.:#]*(?:Q[0-9]+[\s.:#]*)?", "", line_clean, flags=re.IGNORECASE).strip()
                mode = "QUESTION"
                if remainder and not remainder.upper().startswith("Q"):
                    q_lines.append(remainder)
                continue

            if mode == "QUESTION":
                q_lines.append(line_clean)
            elif mode == "ANSWER":
                ans_lines.append(line_clean)

        extracted_question = " ".join(q_lines).strip()
        student_answer = " ".join(ans_lines).strip()

        # Fallback if answer wasn't captured by state machine
        if not student_answer:
            # Look for lines after the question
            for idx, line in enumerate(lines):
                if "student answer:" in line.lower():
                    student_answer = " ".join(lines[idx + 1:]).strip()
                    break

        # Remove any lingering "End of answer" or trailing colons
        student_answer = re.sub(r"(?i)\s*end\s+of\s+answer.*$", "", student_answer).strip()
        student_answer = re.sub(r"[\s:]+$", "", student_answer).strip()
        # Normalize common OCR confusables like 'Al' -> 'AI'
        from src.text_preprocessing import TextPreprocessor
        student_answer = TextPreprocessor.normalize_ocr_confusables(student_answer)

        is_complete = bool(student_id and question_id and student_answer)

        return {
            "student_id": student_id,
            "question_id": question_id,
            "extracted_question": extracted_question,
            "student_answer": student_answer,
            "is_complete": is_complete,
            "warnings": warnings,
            "line_count": len(lines)
        }
