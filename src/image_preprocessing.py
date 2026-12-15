"""
Image Preprocessing Module
Provides robust image loading, validation, filtering, enhancement, and quality assessment.
"""

import os
from typing import Tuple, Dict, Any, Optional, Union
import cv2
import numpy as np
from PIL import Image
import io

import config

class ImagePreprocessor:
    """Preprocesses student answer sheet images for optical character recognition."""

    @staticmethod
    def load_image(image_input: Union[str, bytes, np.ndarray, Image.Image]) -> np.ndarray:
        """
        Loads an image from a filepath, raw bytes, numpy array, or PIL Image.
        Returns a BGR numpy array compatible with OpenCV.
        """
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image file does not exist: {image_input}")
            img = cv2.imread(image_input)
            if img is None:
                raise ValueError(f"Failed to decode image from path: {image_input}")
            return img

        elif isinstance(image_input, bytes):
            nparr = np.frombuffer(image_input, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Failed to decode image from byte buffer.")
            return img

        elif isinstance(image_input, Image.Image):
            rgb_arr = np.array(image_input.convert("RGB"))
            return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)

        elif isinstance(image_input, np.ndarray):
            if len(image_input.shape) == 2:
                return cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR)
            elif len(image_input.shape) == 3 and image_input.shape[2] == 4:
                return cv2.cvtColor(image_input, cv2.COLOR_BGRA2BGR)
            return image_input

        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

    @staticmethod
    def validate_image(image: np.ndarray) -> Dict[str, Any]:
        """
        Validates image dimensions, channels, and integrity.
        """
        if image is None or not isinstance(image, np.ndarray):
            return {"valid": False, "error": "Image is null or not a numpy array"}

        if len(image.shape) < 2 or image.size == 0:
            return {"valid": False, "error": "Image array is empty"}

        h, w = image.shape[:2]
        if h < 50 or w < 50:
            return {"valid": False, "error": f"Image resolution too small: {w}x{h}"}

        return {
            "valid": True,
            "height": h,
            "width": w,
            "channels": image.shape[2] if len(image.shape) > 2 else 1
        }

    @staticmethod
    def assess_quality(image: np.ndarray) -> Dict[str, Any]:
        """
        Computes sharpness, mean brightness, and contrast metrics.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_intensity = float(gray.mean())
        std_contrast = float(gray.std())

        # Heuristic quality flags
        is_blurry = lap_var < 50.0
        is_underexposed = mean_intensity < 40.0
        is_overexposed = mean_intensity > 245.0 and std_contrast < 15.0

        return {
            "sharpness_score": round(lap_var, 2),
            "mean_brightness": round(mean_intensity, 2),
            "contrast_std": round(std_contrast, 2),
            "is_blurry": is_blurry,
            "is_underexposed": is_underexposed,
            "is_overexposed": is_overexposed,
            "quality_status": "POOR" if (is_blurry or is_underexposed) else "GOOD"
        }

    @staticmethod
    def resize_with_aspect_ratio(
        image: np.ndarray,
        max_width: int = config.IMAGE_MAX_WIDTH,
        max_height: int = config.IMAGE_MAX_HEIGHT
    ) -> np.ndarray:
        """Resizes the image if it exceeds maximum dimensions while preserving aspect ratio."""
        h, w = image.shape[:2]
        if w <= max_width and h <= max_height:
            return image

        scaling_factor = min(max_width / w, max_height / h)
        new_w = int(w * scaling_factor)
        new_h = int(h * scaling_factor)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    @staticmethod
    def to_grayscale(image: np.ndarray) -> np.ndarray:
        """Converts image to grayscale."""
        if len(image.shape) == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def denoise(gray: np.ndarray, kernel_size: Tuple[int, int] = config.DENOISE_KERNEL_SIZE) -> np.ndarray:
        """Applies gentle bilateral or Gaussian filtering to preserve character strokes."""
        return cv2.bilateralFilter(gray, d=5, sigmaColor=50, sigmaSpace=50)

    @staticmethod
    def enhance_contrast(
        gray: np.ndarray,
        clip_limit: float = config.CLAHE_CLIP_LIMIT,
        tile_grid_size: Tuple[int, int] = config.CLAHE_TILE_GRID_SIZE
    ) -> np.ndarray:
        """Applies Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe.apply(gray)

    @staticmethod
    def binarize(gray: np.ndarray) -> np.ndarray:
        """Applies Otsu binarization for clean high-contrast text."""
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    @classmethod
    def preprocess_pipeline(
        cls,
        image_input: Union[str, bytes, np.ndarray, Image.Image],
        apply_clahe: bool = True,
        apply_denoise: bool = True
    ) -> Dict[str, Any]:
        """
        Executes complete preprocessing pipeline:
        Validation -> Resize -> Grayscale -> Denoise -> Contrast Enhancement.
        Returns original, processed image and quality telemetry.
        """
        raw_img = cls.load_image(image_input)
        val_result = cls.validate_image(raw_img)
        if not val_result["valid"]:
            raise ValueError(f"Image validation failed: {val_result['error']}")

        quality = cls.assess_quality(raw_img)
        resized = cls.resize_with_aspect_ratio(raw_img)
        gray = cls.to_grayscale(resized)

        processed = gray
        if apply_denoise:
            processed = cls.denoise(processed)
        if apply_clahe:
            processed = cls.enhance_contrast(processed)

        return {
            "original_image": raw_img,
            "resized_image": resized,
            "grayscale_image": gray,
            "processed_image": processed,
            "quality_metrics": quality,
            "dimensions": (resized.shape[1], resized.shape[0])
        }
