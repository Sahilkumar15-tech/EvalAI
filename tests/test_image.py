"""
Unit Tests for Image Preprocessor
"""

import pytest
import numpy as np
import cv2
from PIL import Image

from src.image_preprocessing import ImagePreprocessor
import config

def test_load_and_validate_real_image():
    """Verify loading and quality check of an actual dataset image."""
    img_path = str(config.DATA_DIR / "answer_images" / "MCA001_Q1.png")
    img = ImagePreprocessor.load_image(img_path)
    assert isinstance(img, np.ndarray)
    assert img.shape == (950, 1500, 3)
    
    val = ImagePreprocessor.validate_image(img)
    assert val["valid"] is True
    assert val["height"] == 950
    assert val["width"] == 1500

def test_assess_quality_metrics():
    """Verify sharpness, contrast, and brightness metrics."""
    img_path = str(config.DATA_DIR / "answer_images" / "MCA001_Q1.png")
    img = ImagePreprocessor.load_image(img_path)
    quality = ImagePreprocessor.assess_quality(img)
    
    assert quality["sharpness_score"] > 50.0
    assert quality["mean_brightness"] > 200.0
    assert quality["quality_status"] == "GOOD"
    assert quality["is_blurry"] is False

def test_preprocessing_pipeline():
    """Verify end-to-end preprocessing pipeline outputs."""
    img_path = str(config.DATA_DIR / "answer_images" / "MCA001_Q2.png")
    result = ImagePreprocessor.preprocess_pipeline(img_path)
    
    assert "original_image" in result
    assert "processed_image" in result
    assert "quality_metrics" in result
    assert len(result["processed_image"].shape) == 2  # Grayscale

def test_invalid_and_corrupt_images():
    """Verify graceful handling of invalid or non-existent images."""
    with pytest.raises(FileNotFoundError):
        ImagePreprocessor.load_image("non_existent_file.png")
        
    empty_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    val = ImagePreprocessor.validate_image(empty_arr)
    assert val["valid"] is False
    assert "too small" in val["error"]
