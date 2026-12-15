"""
Rubric Scoring Engine Module
Primary scoring authority for evaluating student answers against marking_rubric.csv.
"""

from typing import Dict, Any, List, Optional
import config

class RubricEngine:
    """Enforces rubric-based scoring, marks bounding, and concept breakdown."""

    def __init__(self, partial_credit: bool = config.ENABLE_PARTIAL_CREDIT):
        self.partial_credit = partial_credit
        self.partial_factor = config.PARTIAL_CREDIT_FACTOR

    def score_concepts(
        self,
        rubric_items: List[Dict[str, Any]],
        concept_evaluations: List[Dict[str, Any]],
        maximum_marks: int = config.DEFAULT_MAX_MARKS
    ) -> Dict[str, Any]:
        """
        Computes rubric scores based on semantic concept evaluations.

        Enforces:
        - 0 <= awarded_marks <= maximum_marks
        - Independent concept scoring
        - Missing or contradicted concepts receive 0 marks
        - Diagnostic similarity never overrides absent rubric concepts
        """
        scored_breakdown = []
        total_awarded = 0.0

        covered_concepts = []
        partially_covered_concepts = []
        missing_concepts = []
        contradicted_concepts = []
        uncertain_concepts = []

        # Map evaluations by concept string
        eval_map = {item["concept"].lower().strip(): item for item in concept_evaluations}

        for rubric in rubric_items:
            concept_raw = rubric["concept"]
            allocated_marks = float(rubric.get("marks", 1.0))
            concept_key = concept_raw.lower().strip()

            eval_res = eval_map.get(concept_key)
            if not eval_res:
                # Concept missing from evaluation
                awarded = 0.0
                status = "Missing"
                reason = "Concept was not detected in student answer."
                evidence = ""
                sim_score = 0.0
                missing_concepts.append(concept_raw)
            else:
                sim_score = eval_res.get("similarity_score", 0.0)
                is_negated = eval_res.get("is_negated", False)
                evidence = eval_res.get("matched_evidence", "")
                reason = eval_res.get("reason", "")

                if is_negated:
                    awarded = 0.0
                    status = "Contradicted"
                    contradicted_concepts.append(concept_raw)
                elif sim_score >= config.CONCEPT_FULL_MATCH_THRESHOLD:
                    awarded = allocated_marks
                    status = "Covered"
                    covered_concepts.append(concept_raw)
                elif self.partial_credit and sim_score >= config.CONCEPT_PARTIAL_MATCH_THRESHOLD:
                    awarded = allocated_marks * self.partial_factor
                    status = "Partially Covered"
                    partially_covered_concepts.append(concept_raw)
                    uncertain_concepts.append(concept_raw)
                else:
                    awarded = 0.0
                    status = "Missing"
                    missing_concepts.append(concept_raw)

            total_awarded += awarded
            scored_breakdown.append({
                "concept": concept_raw,
                "allocated_marks": allocated_marks,
                "marks_awarded": round(awarded, 2),
                "status": status,
                "similarity_score": round(sim_score, 4),
                "evidence": evidence,
                "reason": reason
            })

        # Strict score bounding
        final_preliminary_marks = min(max(total_awarded, 0.0), float(maximum_marks))

        # Check for discrepancies
        requires_faculty_review = len(uncertain_concepts) > 0 or len(contradicted_concepts) > 0 or (final_preliminary_marks < 2.0 and final_preliminary_marks > 0.0)

        return {
            "preliminary_marks": round(final_preliminary_marks, 2),
            "maximum_marks": maximum_marks,
            "percentage": round((final_preliminary_marks / max(maximum_marks, 1)) * 100, 1),
            "scored_breakdown": scored_breakdown,
            "covered_concepts": covered_concepts,
            "partially_covered_concepts": partially_covered_concepts,
            "missing_concepts": missing_concepts,
            "contradicted_concepts": contradicted_concepts,
            "uncertain_concepts": uncertain_concepts,
            "requires_faculty_review": requires_faculty_review
        }
