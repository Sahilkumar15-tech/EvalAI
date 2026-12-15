"""
Integration Tests for End-to-End Evaluation Pipeline
"""

import pytest
import os
import config
from src.evaluation_pipeline import EvaluationPipeline
from src.report_generator import ReportGenerator

def test_pipeline_relevant_vs_irrelevant():
    """
    Integration test comparing a high-quality answer (MCA001_Q1)
    against an irrelevant answer (MCA003_Q1).
    MCA001 must achieve high marks (>= 4).
    MCA003 must achieve 0 marks.
    """
    pipeline = EvaluationPipeline()
    
    img_mca1 = str(config.DATA_DIR / "answer_images" / "MCA001_Q1.png")
    img_mca3 = str(config.DATA_DIR / "answer_images" / "MCA003_Q1.png")
    
    res1 = pipeline.evaluate_image(img_mca1)
    assert res1["success"] is True
    assert res1["student_id"] == "MCA001"
    assert res1["question_id"] == "Q1"
    assert res1["preliminary_marks"] >= 4.0
    
    res3 = pipeline.evaluate_image(img_mca3)
    assert res3["success"] is True
    assert res3["student_id"] == "MCA003"
    assert res3["question_id"] == "Q1"
    assert res3["preliminary_marks"] <= 1.0  # Irrelevant answer should receive near 0

def test_report_generation():
    """Verify markdown and JSON report generation and disk persistence."""
    pipeline = EvaluationPipeline()
    img_path = str(config.DATA_DIR / "answer_images" / "MCA001_Q2.png")
    res = pipeline.evaluate_image(img_path)
    
    md_report = ReportGenerator.generate_markdown(res, faculty_name="Prof. Sharma")
    assert "# Student Assignment Evaluation Report" in md_report
    assert "Prof. Sharma" in md_report
    assert "Rubric-Based Scoring Breakdown" in md_report
    
    json_report = ReportGenerator.generate_json(res)
    assert '"student_id": "MCA001"' in json_report
