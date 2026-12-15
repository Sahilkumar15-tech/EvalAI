"""
Unit Tests for Answer Parser & Normalization
"""

import pytest
from src.answer_parser import AnswerParser

def test_normalize_student_id():
    """Verify OCR misread letter 'O' vs digit '0' normalization."""
    assert AnswerParser.normalize_student_id("MCAOO1") == "MCA001"
    assert AnswerParser.normalize_student_id("MCAO02") == "MCA002"
    assert AnswerParser.normalize_student_id("mca003") == "MCA003"
    assert AnswerParser.normalize_student_id("MCA001") == "MCA001"

def test_parse_sample_ocr_text():
    """Verify field extraction from simulated OCR output."""
    sample = """MCA DEPARTMENT
STUDENT ANSWER SHEET
Student ID: MCAOO1
Question: Q1
Question:
What is Natural Language Processing?
Student Answer:
NLP is branch of Al that helps computers understand and process human language:
End of answer"""

    parsed = AnswerParser.parse(sample)
    assert parsed["student_id"] == "MCA001"
    assert parsed["question_id"] == "Q1"
    assert "Natural Language Processing" in parsed["extracted_question"]
    assert "understand and process human language" in parsed["student_answer"]
    assert parsed["is_complete"] is True

def test_parse_missing_fields():
    """Verify warnings when fields are missing."""
    empty_ocr = ""
    parsed = AnswerParser.parse(empty_ocr)
    assert parsed["is_complete"] is False
    assert len(parsed["warnings"]) > 0

    no_ans = """Student ID: MCA002
Question: Q3"""
    parsed_no_ans = AnswerParser.parse(no_ans)
    assert parsed_no_ans["student_id"] == "MCA002"
    assert parsed_no_ans["question_id"] == "Q3"
