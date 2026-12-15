"""
Question Retrieval Module
Queries questions.csv and marking_rubric.csv to fetch questions, reference answers,
and rubric criteria, with fallback fuzzy matching for missing question IDs.
"""

from typing import Dict, Any, List, Optional
import difflib
import pandas as pd

from src.dataset_loader import DatasetLoader
import config

class QuestionRetriever:
    """Retrieves faculty question metadata and rubric definitions."""

    def __init__(self, dataset_loader: Optional[DatasetLoader] = None):
        self.loader = dataset_loader or DatasetLoader()

    def get_question_by_id(self, question_id: str) -> Optional[Dict[str, Any]]:
        """Direct retrieval by normalized Question ID (e.g. 'Q1')."""
        if not question_id:
            return None
        return self.loader.get_question(question_id)

    def get_rubric_for_question(self, question_id: str) -> List[Dict[str, Any]]:
        """Direct retrieval of the 5 rubric criteria for a Question ID."""
        if not question_id:
            return []
        return self.loader.get_rubric(question_id)

    def fuzzy_match_question(self, candidate_text: str) -> Optional[Dict[str, Any]]:
        """
        Fuzzy matches extracted question text against the known questions in questions.csv.
        Returns the closest matching question dictionary if similarity exceeds threshold.
        """
        if not candidate_text or not candidate_text.strip():
            return None

        questions_df = self.loader.load_questions()
        candidate_clean = candidate_text.lower().strip()

        best_match = None
        best_ratio = 0.0

        for _, row in questions_df.iterrows():
            target_clean = str(row["question"]).lower().strip()
            # SequenceMatcher ratio
            ratio = difflib.SequenceMatcher(None, candidate_clean, target_clean).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = row

        if best_ratio >= config.QUESTION_FUZZY_MATCH_THRESHOLD and best_match is not None:
            return {
                "question_id": best_match["question_id"],
                "subject": best_match["subject"],
                "question": best_match["question"],
                "maximum_marks": int(best_match["maximum_marks"]),
                "reference_answer": best_match["reference_answer"],
                "match_confidence": round(best_ratio, 4)
            }

        return None

    def retrieve(self, question_id: Optional[str] = None, candidate_text: Optional[str] = None) -> Dict[str, Any]:
        """
        Comprehensive retrieval pipeline:
        Tries exact ID lookup first, then falls back to fuzzy question matching.
        """
        question_data = None
        retrieval_method = "none"

        # 1. Try exact ID lookup
        if question_id:
            question_data = self.get_question_by_id(question_id)
            if question_data:
                retrieval_method = "exact_id"

        # 2. Try fuzzy question text matching if ID lookup failed or ID was missing
        if not question_data and candidate_text:
            matched = self.fuzzy_match_question(candidate_text)
            if matched:
                question_data = matched
                retrieval_method = "fuzzy_text"

        if not question_data:
            return {
                "found": False,
                "question_id": question_id or "",
                "error": f"Question could not be resolved from ID '{question_id}' or text '{candidate_text}'."
            }

        # 3. Retrieve Rubric
        rubric_items = self.get_rubric_for_question(question_data["question_id"])

        return {
            "found": True,
            "retrieval_method": retrieval_method,
            "question_id": question_data["question_id"],
            "subject": question_data["subject"],
            "question": question_data["question"],
            "maximum_marks": question_data["maximum_marks"],
            "reference_answer": question_data["reference_answer"],
            "rubric_items": rubric_items,
            "rubric_concept_count": len(rubric_items)
        }
