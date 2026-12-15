"""
Unit Tests for Dataset Loader & Integrity
"""

import pytest
import os
from pathlib import Path
import pandas as pd

from src.dataset_loader import DatasetLoader
import config

def test_dataset_files_exist():
    """Verify that all core CSV files and images directory exist."""
    loader = DatasetLoader()
    assert loader.questions_file.exists(), "questions.csv must exist"
    assert loader.rubric_file.exists(), "marking_rubric.csv must exist"
    assert loader.benchmark_file.exists(), "student_answers.csv must exist"
    assert loader.images_dir.exists(), "answer_images/ directory must exist"

def test_questions_schema_and_values():
    """Verify questions.csv columns, row counts, and no missing values."""
    loader = DatasetLoader()
    df = loader.load_questions()
    
    assert len(df) == 8, f"Expected 8 questions, found {len(df)}"
    assert not df["question_id"].duplicated().any(), "Question IDs must be unique"
    assert (df["maximum_marks"] == 5).all(), "All questions must carry 5 maximum marks"
    assert df.isnull().sum().sum() == 0, "No null values allowed in questions.csv"

def test_rubric_schema_and_integrity():
    """Verify marking_rubric.csv has exactly 5 concepts per question and matches questions.csv."""
    loader = DatasetLoader()
    q_df = loader.load_questions()
    r_df = loader.load_rubric()
    
    assert len(r_df) == 40, f"Expected 40 rubric items, found {len(r_df)}"
    assert (r_df["marks"] == 1).all(), "Each concept point carries 1 mark"
    
    # Check each question has exactly 5 concepts
    counts = r_df.groupby("question_id")["concept_or_expected_point"].count()
    for qid in q_df["question_id"]:
        assert counts.get(qid) == 5, f"Question {qid} must have exactly 5 rubric concepts"

def test_benchmark_schema():
    """Verify student_answers.csv has valid columns and 24 records."""
    loader = DatasetLoader()
    b_df = loader.load_benchmark_data()
    assert len(b_df) == 24, f"Expected 24 benchmark rows, found {len(b_df)}"
    assert set(b_df["expected_marks_out_of_5"].unique()).issubset({0, 1, 2, 3, 4, 5})
    assert b_df.isnull().sum().sum() == 0, "No null values allowed in student_answers.csv"

def test_image_mapping_integrity():
    """Verify that every image file corresponds to a valid student ID and question ID."""
    loader = DatasetLoader()
    images = [f for f in os.listdir(loader.images_dir) if f.lower().endswith(".png")]
    assert len(images) == 24, f"Expected 24 answer images, found {len(images)}"
    
    q_ids = set(loader.load_questions()["question_id"])
    for img_name in images:
        parts = img_name.replace(".png", "").split("_")
        assert len(parts) == 2, f"Image name {img_name} does not follow StudentID_QID pattern"
        sid, qid = parts
        assert sid in {"MCA001", "MCA002", "MCA003"}, f"Invalid student ID in image: {sid}"
        assert qid in q_ids, f"Invalid question ID in image: {qid}"
