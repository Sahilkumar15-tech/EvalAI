"""
Unit Tests for Benchmark Validation and Metric Utilities
"""

import pytest
from src.validation import calculate_cer, calculate_wer, levenshtein_distance
from src.evaluation_pipeline import EvaluationPipeline

def test_cer_and_wer_metrics():
    """Verify exact match, substitution, and deletion metric computations."""
    ref = "Natural Language Processing"
    
    # Exact match
    assert calculate_cer(ref, ref) == 0.0
    assert calculate_wer(ref, ref) == 0.0
    
    # Single character typo
    hyp = "Natural Language Processin"
    assert 0.0 < calculate_cer(ref, hyp) < 0.1
    
    # Word substitution
    hyp_words = "Natural Computer Processing"
    assert calculate_wer(ref, hyp_words) == pytest.approx(1/3, rel=1e-2)

def test_zero_leakage_interface():
    """Verify EvaluationPipeline accepts only image inputs and has no benchmark parameters."""
    pipeline = EvaluationPipeline()
    import inspect
    sig = inspect.signature(pipeline.evaluate_image)
    param_names = set(sig.parameters.keys())
    
    # Must not have benchmark answers or benchmark marks as inputs
    assert "benchmark_answer" not in param_names
    assert "expected_marks" not in param_names
    assert "student_answers_csv" not in param_names
