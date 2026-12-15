"""
OCR Engine Module
Provides structured text extraction using EasyOCR with reading-order preservation,
confidence estimation, and model caching.
"""

import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import numpy as np

import config
from src.image_preprocessing import ImagePreprocessor

class OCREngine:
    """Manages EasyOCR inference with caching and structured output."""

    _reader_instance = None

    @classmethod
    def get_reader(cls):
        """Initializes and caches the EasyOCR Reader instance."""
        if cls._reader_instance is None:
            import easyocr
            model_dir = str(config.BASE_DIR / "models" / "easyocr")
            network_dir = str(config.BASE_DIR / "models" / "easyocr" / "user_network")
            os.makedirs(model_dir, exist_ok=True)
            os.makedirs(network_dir, exist_ok=True)

            cls._reader_instance = easyocr.Reader(
                lang_list=config.OCR_LANGUAGES,
                gpu=config.OCR_GPU,
                model_storage_directory=model_dir,
                user_network_directory=network_dir,
                download_enabled=False
            )
        return cls._reader_instance

    @classmethod
    def extract_text(
        cls,
        image_input: Union[str, bytes, np.ndarray],
        preprocess: bool = True
    ) -> Dict[str, Any]:
        """
        Extracts text from an image with bounding boxes, confidence, and reading order.
        """
        try:
            # Preprocess image
            if preprocess:
                prep = ImagePreprocessor.preprocess_pipeline(image_input)
                # EasyOCR works well with RGB or enhanced grayscale
                img_for_ocr = prep["processed_image"]
            else:
                img_for_ocr = ImagePreprocessor.load_image(image_input)

            reader = cls.get_reader()
            results = reader.readtext(img_for_ocr)

            if not results:
                # Retry with raw image if preprocessed had no results
                if preprocess:
                    raw_img = ImagePreprocessor.load_image(image_input)
                    results = reader.readtext(raw_img)

            if not results:
                return {
                    "raw_text": "",
                    "detected_lines": [],
                    "average_confidence": 0.0,
                    "success": True,
                    "warning": "No text detected in image."
                }

            # Structure detected lines
            lines = []
            confidences = []
            for item in results:
                bbox, text, conf = item
                text_clean = str(text).strip()
                if not text_clean:
                    continue

                # Get top-left coordinate for sorting: bbox is [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
                y_coord = bbox[0][1]
                x_coord = bbox[0][0]

                lines.append({
                    "text": text_clean,
                    "confidence": round(float(conf), 4),
                    "bbox": [[int(p[0]), int(p[1])] for p in bbox],
                    "_y": y_coord,
                    "_x": x_coord
                })
                confidences.append(float(conf))

            # Sort primarily by vertical position with a line-height clustering tolerance
            # Group lines that have approximately similar y coordinates (within 20px)
            lines.sort(key=lambda item: item["_y"])
            clustered_lines = []
            if lines:
                current_cluster = [lines[0]]
                for item in lines[1:]:
                    if abs(item["_y"] - current_cluster[-1]["_y"]) < 25:
                        current_cluster.append(item)
                    else:
                        # Sort cluster horizontally
                        current_cluster.sort(key=lambda it: it["_x"])
                        clustered_lines.extend(current_cluster)
                        current_cluster = [item]
                current_cluster.sort(key=lambda it: it["_x"])
                clustered_lines.extend(current_cluster)
            else:
                clustered_lines = lines

            # Clean internal sorting keys
            for l in clustered_lines:
                l.pop("_y", None)
                l.pop("_x", None)

            full_text = "\n".join([l["text"] for l in clustered_lines])
            avg_conf = float(np.mean(confidences)) if confidences else 0.0

            return {
                "raw_text": full_text,
                "detected_lines": clustered_lines,
                "average_confidence": round(avg_conf, 4),
                "success": True,
                "line_count": len(clustered_lines)
            }

        except Exception as e:
            return {
                "raw_text": "",
                "detected_lines": [],
                "average_confidence": 0.0,
                "success": False,
                "error": str(e)
            }
