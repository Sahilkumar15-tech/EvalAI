"""
Unit Tests for Rubric Engine and Marks Calculation
"""

import pytest
from src.rubric_engine import RubricEngine
from src.feedback_generator import FeedbackGenerator

def test_rubric_scoring_calculation():
    """Verify concept score summation and bounding."""
    rubric_items = [
        {"concept": "Artificial Intelligence / AI", "marks": 1},
        {"concept": "computers", "marks": 1},
        {"concept": "understand human language", "marks": 1},
        {"concept": "interpret language", "marks": 1},
        {"concept": "process human language", "marks": 1}
    ]
    
    # Simulate 3 covered, 1 missing, 1 contradicted
    evaluations = [
        {"concept": "Artificial Intelligence / AI", "similarity_score": 0.85, "is_negated": False, "matched_evidence": "AI branch"},
        {"concept": "computers", "similarity_score": 0.90, "is_negated": False, "matched_evidence": "computers"},
        {"concept": "understand human language", "similarity_score": 0.88, "is_negated": False, "matched_evidence": "understand language"},
        {"concept": "interpret language", "similarity_score": 0.20, "is_negated": False, "matched_evidence": ""},
        {"concept": "process human language", "similarity_score": 0.80, "is_negated": True, "matched_evidence": "does not process"}
    ]
    
    engine = RubricEngine(partial_credit=True)
    res = engine.score_concepts(rubric_items, evaluations, maximum_marks=5)
    
    assert res["preliminary_marks"] == 3.0
    assert res["maximum_marks"] == 5
    assert len(res["covered_concepts"]) == 3
    assert len(res["missing_concepts"]) == 1
    assert len(res["contradicted_concepts"]) == 1
    assert 0.0 <= res["preliminary_marks"] <= 5.0

def test_feedback_generation():
    """Verify actionable feedback generation based on rubric results."""
    rubric_res = {
        "covered_concepts": ["computers", "understand human language"],
        "partially_covered_concepts": [],
        "missing_concepts": ["Artificial Intelligence", "interpret language"],
        "contradicted_concepts": [],
        "preliminary_marks": 2.0,
        "maximum_marks": 5
    }
    
    fb = FeedbackGenerator.generate(rubric_res)
    assert len(fb["strengths"]) == 2
    assert len(fb["missing_concepts"]) == 2
    assert "Artificial Intelligence" in fb["formatted_feedback_text"]
