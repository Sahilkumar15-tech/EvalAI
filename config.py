"""
Intelligent Student Assignment Evaluation Assistant
Global Configuration & Parameters
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# Fallback to MCA_Assignment_Evaluation_Dataset if data doesn't exist
if not DATA_DIR.exists() and (BASE_DIR / "MCA_Assignment_Evaluation_Dataset").exists():
    DATA_DIR = BASE_DIR / "MCA_Assignment_Evaluation_Dataset"

QUESTIONS_FILE = DATA_DIR / "questions.csv"
MARKING_RUBRIC_FILE = DATA_DIR / "marking_rubric.csv"
STUDENT_ANSWERS_FILE = DATA_DIR / "student_answers.csv"
ANSWER_IMAGES_DIR = DATA_DIR / "answer_images"
OUTPUTS_DIR = BASE_DIR / "outputs"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

# Ensure output directories exist
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR / "easyocr", exist_ok=True)
os.makedirs(MODELS_DIR / "sentence_transformers", exist_ok=True)

# Image Processing Configuration
IMAGE_MAX_WIDTH = 1800
IMAGE_MAX_HEIGHT = 1800
DENOISE_KERNEL_SIZE = (3, 3)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
DESKEW_MAX_ANGLE = 45.0

# OCR Configuration
DEFAULT_OCR_ENGINE = "easyocr"
OCR_LANGUAGES = ["en"]
OCR_GPU = False  # CPU compatibility for student laptops

# NLP & Semantic Similarity Configuration
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
SPACY_MODEL_NAME = "en_core_web_sm"

# Similarity Thresholds (calibrated for rubric concepts)
CONCEPT_FULL_MATCH_THRESHOLD = 0.60    # Cosine similarity for full 1.0 mark
CONCEPT_PARTIAL_MATCH_THRESHOLD = 0.40 # Cosine similarity for partial 0.5 mark
QUESTION_FUZZY_MATCH_THRESHOLD = 0.55   # Minimum similarity to match question if ID missing

# Negation & Contradiction Detection Words
NEGATION_WORDS = {
    "not", "no", "never", "cannot", "can't", "cant", "doesn't", "doesnt",
    "don't", "dont", "won't", "wont", "isn't", "isnt", "aren't", "arent",
    "wasn't", "wasnt", "weren't", "werent", "without", "hardly", "barely",
    "neither", "nor", "fails", "fail", "unable"
}

# Scoring & Rubric Configuration
DEFAULT_MAX_MARKS = 5
ENABLE_PARTIAL_CREDIT = True
PARTIAL_CREDIT_FACTOR = 0.5
