"""
Evaluation Pipeline Module
End-to-end orchestrator connecting image preprocessing, OCR, parsing,
question retrieval, semantic evaluation, rubric scoring, and feedback generation.
"""

from typing import Dict, Any, Optional, Union
import numpy as np
from PIL import Image

from src.image_preprocessing import ImagePreprocessor
from src.ocr_engine import OCREngine
from src.answer_parser import AnswerParser
from src.question_retrieval import QuestionRetriever
from src.semantic_evaluator import SemanticEvaluator
from src.rubric_engine import RubricEngine
from src.feedback_generator import FeedbackGenerator

class EvaluationPipeline:
    """Orchestrates the entire student assignment evaluation workflow."""

    def __init__(self):
        self.retriever = QuestionRetriever()
        self.rubric_engine = RubricEngine()

    def evaluate_image(
        self,
        image_input: Union[str, bytes, np.ndarray, Image.Image],
        override_student_id: Optional[str] = None,
        override_question_id: Optional[str] = None,
        override_student_answer: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes end-to-end evaluation on an uploaded student answer sheet image.
        Allows faculty overrides for human-in-the-loop corrections.
        """
        # 1. Image Preprocessing & Quality Assessment
        prep_result = ImagePreprocessor.preprocess_pipeline(image_input)
        quality = prep_result["quality_metrics"]

        # 2. OCR Text Extraction
        ocr_result = OCREngine.extract_text(prep_result["processed_image"], preprocess=False)
        if not ocr_result["success"]:
            return {
                "success": False,
                "stage": "OCR",
                "error": ocr_result.get("error", "OCR failed to process image."),
                "quality": quality
            }

        raw_ocr_text = ocr_result["raw_text"]

        # 3. Answer Parsing
        parsed = AnswerParser.parse(raw_ocr_text, ocr_result["detected_lines"])

        student_id = (override_student_id or parsed["student_id"]).strip().upper()
        question_id = (override_question_id or parsed["question_id"]).strip().upper()
        student_answer = (override_student_answer or parsed["student_answer"]).strip()
        extracted_question = parsed["extracted_question"]

        # 4. Question & Rubric Retrieval
        retrieval = self.retriever.retrieve(
            question_id=question_id,
            candidate_text=extracted_question
        )

        if not retrieval["found"]:
            return {
                "success": False,
                "stage": "RETRIEVAL",
                "error": retrieval.get("error", f"Could not find question metadata for '{question_id}'"),
                "student_id": student_id,
                "question_id": question_id,
                "student_answer": student_answer,
                "raw_ocr_text": raw_ocr_text,
                "quality": quality
            }

        resolved_qid = retrieval["question_id"]
        subject = retrieval["subject"]
        question_text = retrieval["question"]
        reference_answer = retrieval["reference_answer"]
        maximum_marks = retrieval["maximum_marks"]
        rubric_items = retrieval["rubric_items"]

        # 5. Semantic NLP Evaluation
        # A. Diagnostic overall similarity (for reference only)
        overall_similarity = SemanticEvaluator.compute_overall_similarity(student_answer, reference_answer)

        # B. Concept-by-concept rubric evaluation
        concept_evals = SemanticEvaluator.evaluate_all_concepts(rubric_items, student_answer)

        # 6. Rubric Scoring
        rubric_scoring = self.rubric_engine.score_concepts(
            rubric_items=rubric_items,
            concept_evaluations=concept_evals,
            maximum_marks=maximum_marks
        )

        # 7. Feedback Generation
        feedback = FeedbackGenerator.generate(
            rubric_result=rubric_scoring,
            subject=subject,
            question_text=question_text
        )

        return {
            "success": True,
            "student_id": student_id,
            "question_id": resolved_qid,
            "subject": subject,
            "question": question_text,
            "extracted_question_ocr": extracted_question,
            "reference_answer": reference_answer,
            "student_answer": student_answer,
            "raw_ocr_text": raw_ocr_text,
            "ocr_confidence": ocr_result["average_confidence"],
            "image_quality": quality,
            "overall_similarity": overall_similarity,
            "preliminary_marks": rubric_scoring["preliminary_marks"],
            "maximum_marks": maximum_marks,
            "percentage": rubric_scoring["percentage"],
            "rubric_breakdown": rubric_scoring["scored_breakdown"],
            "covered_concepts": rubric_scoring["covered_concepts"],
            "partially_covered_concepts": rubric_scoring["partially_covered_concepts"],
            "missing_concepts": rubric_scoring["missing_concepts"],
            "contradicted_concepts": rubric_scoring["contradicted_concepts"],
            "uncertain_concepts": rubric_scoring["uncertain_concepts"],
            "requires_faculty_review": rubric_scoring["requires_faculty_review"],
            "feedback": feedback,
            "parsed_metadata": parsed
        }
