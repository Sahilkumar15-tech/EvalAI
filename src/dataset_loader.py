"""
Dataset Loader Module
Handles loading, validation, and schema checking for questions, rubrics, and benchmark data.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Any
import pandas as pd

import config

class DatasetLoader:
    """Manages loading and integrity verification of dataset files."""

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or config.DATA_DIR
        self.questions_file = self.data_dir / "questions.csv"
        self.rubric_file = self.data_dir / "marking_rubric.csv"
        self.benchmark_file = self.data_dir / "student_answers.csv"
        self.images_dir = self.data_dir / "answer_images"

        self._questions_df: Optional[pd.DataFrame] = None
        self._rubric_df: Optional[pd.DataFrame] = None
        self._benchmark_df: Optional[pd.DataFrame] = None

    def load_questions(self, reload: bool = False) -> pd.DataFrame:
        """Loads and validates questions.csv."""
        if self._questions_df is not None and not reload:
            return self._questions_df

        if not self.questions_file.exists():
            raise FileNotFoundError(f"Questions file not found: {self.questions_file}")

        df = pd.read_csv(self.questions_file)
        expected_cols = {"question_id", "subject", "question", "maximum_marks", "reference_answer"}
        missing_cols = expected_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"questions.csv missing expected columns: {missing_cols}")

        if df["question_id"].duplicated().any():
            duplicates = df[df["question_id"].duplicated()]["question_id"].tolist()
            raise ValueError(f"Duplicate question IDs found in questions.csv: {duplicates}")

        # Normalize ID whitespace
        df["question_id"] = df["question_id"].astype(str).str.strip().str.upper()
        df["maximum_marks"] = pd.to_numeric(df["maximum_marks"], errors="coerce").fillna(5).astype(int)

        self._questions_df = df
        return self._questions_df

    def load_rubric(self, reload: bool = False) -> pd.DataFrame:
        """Loads and validates marking_rubric.csv."""
        if self._rubric_df is not None and not reload:
            return self._rubric_df

        if not self.rubric_file.exists():
            raise FileNotFoundError(f"Rubric file not found: {self.rubric_file}")

        df = pd.read_csv(self.rubric_file)
        expected_cols = {"question_id", "concept_or_expected_point", "marks"}
        missing_cols = expected_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"marking_rubric.csv missing expected columns: {missing_cols}")

        df["question_id"] = df["question_id"].astype(str).str.strip().str.upper()
        df["concept_or_expected_point"] = df["concept_or_expected_point"].astype(str).str.strip()
        df["marks"] = pd.to_numeric(df["marks"], errors="coerce").fillna(1).astype(int)

        self._rubric_df = df
        return self._rubric_df

    def load_benchmark_data(self, reload: bool = False) -> pd.DataFrame:
        """
        Loads student_answers.csv strictly for post-evaluation testing and validation.
        NEVER pass this data to evaluation modules.
        """
        if self._benchmark_df is not None and not reload:
            return self._benchmark_df

        if not self.benchmark_file.exists():
            raise FileNotFoundError(f"Benchmark file not found: {self.benchmark_file}")

        df = pd.read_csv(self.benchmark_file)
        expected_cols = {
            "student_id", "question_id", "answer_image",
            "student_answer_text_for_validation_only", "expected_marks_out_of_5", "expected_category"
        }
        missing_cols = expected_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"student_answers.csv missing expected columns: {missing_cols}")

        df["student_id"] = df["student_id"].astype(str).str.strip().str.upper()
        df["question_id"] = df["question_id"].astype(str).str.strip().str.upper()
        df["expected_marks_out_of_5"] = pd.to_numeric(df["expected_marks_out_of_5"], errors="coerce").fillna(0).astype(int)

        self._benchmark_df = df
        return self._benchmark_df

    def get_question(self, question_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves details for a specific question ID."""
        df = self.load_questions()
        normalized_id = str(question_id).strip().upper()
        match = df[df["question_id"] == normalized_id]
        if match.empty:
            return None
        row = match.iloc[0]
        return {
            "question_id": row["question_id"],
            "subject": row["subject"],
            "question": row["question"],
            "maximum_marks": int(row["maximum_marks"]),
            "reference_answer": row["reference_answer"]
        }

    def get_rubric(self, question_id: str) -> List[Dict[str, Any]]:
        """Retrieves the rubric concepts and marks for a specific question ID."""
        df = self.load_rubric()
        normalized_id = str(question_id).strip().upper()
        matches = df[df["question_id"] == normalized_id]
        rubric_items = []
        for _, row in matches.iterrows():
            rubric_items.append({
                "concept": row["concept_or_expected_point"],
                "marks": int(row["marks"])
            })
        return rubric_items

    def get_dataset_statistics(self) -> Dict[str, Any]:
        """Calculates authentic summary statistics for the dataset."""
        q_df = self.load_questions()
        r_df = self.load_rubric()
        
        image_count = 0
        if self.images_dir.exists():
            image_count = len([f for f in os.listdir(self.images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

        benchmark_count = 0
        if self.benchmark_file.exists():
            b_df = self.load_benchmark_data()
            benchmark_count = len(b_df)

        return {
            "total_questions": len(q_df),
            "total_rubric_concepts": len(r_df),
            "concepts_per_question": len(r_df) / max(len(q_df), 1),
            "total_answer_images": image_count,
            "total_benchmark_records": benchmark_count,
            "subjects": q_df["subject"].unique().tolist(),
            "questions_list": q_df["question_id"].tolist()
        }
