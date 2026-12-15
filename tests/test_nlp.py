"""
Unit Tests for NLP, Semantic Evaluator, and Negation Detection
"""

import pytest
from src.text_preprocessing import TextPreprocessor
from src.semantic_evaluator import SemanticEvaluator

def test_negation_preservation_in_stopwords():
    """Verify negation words are strictly kept when removing stopwords."""
    text = "Computers can not understand and will never process human language"
    cleaned = TextPreprocessor.remove_stopwords_safe(text, preserve_negations=True)
    assert "not" in cleaned
    assert "never" in cleaned

def test_detect_negation():
    """Verify negation words are detected."""
    assert TextPreprocessor.detect_negation("The model cannot predict outputs") is True
    assert TextPreprocessor.detect_negation("It never extracts features") is True
    assert TextPreprocessor.detect_negation("Tokenization splits text into words") is False

def test_paraphrase_semantic_matching():
    """Verify that semantic variations receive high similarity."""
    concept = "understand human language"
    student_ans = "NLP allows machines to comprehend human speech and language."
    eval_res = SemanticEvaluator.evaluate_concept(concept, student_ans)
    
    assert eval_res["covered"] is True
    assert eval_res["similarity_score"] >= 0.60
    assert eval_res["is_negated"] is False

def test_negation_contradiction_handling():
    """
    CRITICAL REQUIREMENT:
    'Computers cannot understand human language' must NOT receive credit
    for correctly explaining that computers understand human language.
    """
    concept = "understand human language"
    student_ans = "Computers cannot understand human language or natural communication."
    eval_res = SemanticEvaluator.evaluate_concept(concept, student_ans)
    
    assert eval_res["is_negated"] is True
    assert eval_res["covered"] is False
    assert eval_res["status"] == "Contradicted"

def test_irrelevant_answer_scoring():
    """Verify irrelevant answers receive low similarity and are marked Missing."""
    concept = "understand human language"
    irrelevant_ans = "Artificial Intelligence is widely used in robotics and automation."
    eval_res = SemanticEvaluator.evaluate_concept(concept, irrelevant_ans)
    
    assert eval_res["covered"] is False
    assert eval_res["status"] == "Missing"
