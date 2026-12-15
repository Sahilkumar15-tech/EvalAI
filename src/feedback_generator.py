"""
Feedback Generator Module
Constructs personalized, actionable, rubric-aligned diagnostic feedback for students and faculty.
"""

from typing import Dict, Any, List

class FeedbackGenerator:
    """Generates structured educational feedback based on rubric evaluation."""

    @classmethod
    def generate(cls, rubric_result: Dict[str, Any], subject: str = "", question_text: str = "") -> Dict[str, Any]:
        """
        Creates detailed feedback items:
        - Strengths (covered concepts)
        - Partial matches requiring elaboration
        - Critical missing concepts
        - Contradictions / negation warnings
        - Actionable study recommendations
        """
        covered = rubric_result.get("covered_concepts", [])
        partially_covered = rubric_result.get("partially_covered_concepts", [])
        missing = rubric_result.get("missing_concepts", [])
        contradicted = rubric_result.get("contradicted_concepts", [])
        marks = rubric_result.get("preliminary_marks", 0.0)
        max_marks = rubric_result.get("maximum_marks", 5)

        summary_paragraphs = []
        actionable_recommendations = []

        # 1. Strengths
        if covered:
            covered_str = ", ".join([f"'{c}'" for c in covered])
            summary_paragraphs.append(
                f"**Strengths:** Your answer successfully demonstrated clear understanding of {covered_str}."
            )
        else:
            summary_paragraphs.append(
                "**Assessment:** The submitted response did not demonstrate sufficient alignment with the required core concepts."
            )

        # 2. Partial Credit & Elaboration
        if partially_covered:
            partial_str = ", ".join([f"'{c}'" for c in partially_covered])
            summary_paragraphs.append(
                f"**Needs Elaboration:** Concepts such as {partial_str} were touched upon partially. Expanding on their definitions and technical context would strengthen your score."
            )
            actionable_recommendations.append(
                f"Provide more complete explanations or definitions for: {partial_str}."
            )

        # 3. Contradictions & Negations
        if contradicted:
            contra_str = ", ".join([f"'{c}'" for c in contradicted])
            summary_paragraphs.append(
                f"**Warning - Contradiction Detected:** The statement addressing {contra_str} appeared in a negated or contradictory context (e.g. asserting that a system cannot or does not perform this function). Review the theoretical principles to avoid reversed assertions."
            )
            actionable_recommendations.append(
                f"Re-evaluate your statements regarding {contra_str} to ensure polarity and factual claims are correct."
            )

        # 4. Missing Concepts
        if missing:
            missing_str = ", ".join([f"'{c}'" for c in missing])
            summary_paragraphs.append(
                f"**Key Missing Concepts:** To achieve full marks, your answer should explicitly incorporate: {missing_str}."
            )
            for m in missing:
                actionable_recommendations.append(
                    f"Include discussion or examples of '{m}' in your response."
                )

        # 5. Overall Recommendation
        if marks == max_marks:
            overall_verdict = "Excellent work! Your answer thoroughly covers all rubric criteria with sound technical accuracy."
        elif marks >= 3.0:
            overall_verdict = "Good foundational response. Incorporating the remaining missing rubric points will bring this answer to full credit."
        elif marks > 0.0:
            overall_verdict = "Developing response. Your answer captures partial ideas but lacks several essential technical concepts defined in the marking rubric."
        else:
            overall_verdict = "Unsatisfactory. The response is either irrelevant to the assigned question or omits all required rubric concepts."

        full_feedback_text = "\n\n".join(summary_paragraphs)

        return {
            "overall_verdict": overall_verdict,
            "strengths": covered,
            "partial_concepts": partially_covered,
            "missing_concepts": missing,
            "contradicted_concepts": contradicted,
            "recommendations": actionable_recommendations,
            "formatted_feedback_text": full_feedback_text
        }
