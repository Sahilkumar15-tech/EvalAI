# PROJECT AUDIT: Intelligent Student Assignment Evaluation Assistant (EvalAI)

**Author:** Senior AI Engineering Team  
**Date:** November 19, 2026  
**Status:** IMPLEMENTATION PHASE  

---

## 1. Problem Statement Summary
Evaluating subjective student assignments manually is labor-intensive, error-prone, and inconsistent across different evaluators. The goal of this project is to develop **EvalAI**, a computer vision and natural language processing system that automatically processes student answer sheets from scanned or photographed images, extracts text via OCR, maps questions to faculty reference answers and rubrics, conducts deep semantic concept-level evaluation, awards preliminary marks strictly governed by a marking rubric, and generates diagnostic feedback—all while preserving faculty oversight for final mark confirmation.

---

## 2. Functional Requirements
1. **Multi-Format Image Ingestion**: Accept `.png`, `.jpg`, `.jpeg` answer-sheet images with validation of dimensions and integrity.
2. **Robust Image Preprocessing**: Apply adaptive thresholding, grayscale conversion, noise filtering, and contrast enhancement (CLAHE) to optimize OCR text extraction.
3. **High-Accuracy OCR**: Extract all printed/handwritten text while preserving reading order and capturing line-level confidence scores.
4. **Intelligent Answer Parsing**: Dissect OCR text into structured fields: `student_id`, `question_id`, `question_text`, and `student_answer`.
5. **Knowledge Base Retrieval**: Query `questions.csv` for canonical question text, reference answers, and maximum marks; query `marking_rubric.csv` for the 5 atomic concept points per question.
6. **Semantic & Negation-Aware NLP Analysis**:
   - Calculate semantic embeddings using `Sentence Transformers` (`all-MiniLM-L6-v2`) and cosine similarity.
   - Detect negations (`not`, `never`, `cannot`, `fail`, `without`) to prevent false-positive credit for negated concepts.
   - Match concept synonyms and syntactic variations.
7. **Rubric-Driven Scoring**:
   - Independently evaluate each of the 5 rubric concepts.
   - Sum concept marks strictly bounded by `0 <= score <= maximum_marks`.
   - Never allow pure semantic similarity to inflate marks when rubric concepts are absent.
8. **Diagnostic Feedback Generation**: Detail covered concepts, missing concepts, contradictory statements, and actionable improvement recommendations.
9. **Interactive Streamlit Web Dashboard**: Comprehensive multi-tab UI allowing end-to-end evaluation, human-in-the-loop OCR corrections, faculty mark overrides, and report downloads.
10. **Zero-Leakage Benchmark Validation**: Process all 24 sample images and validate predicted marks against `student_answers.csv` post-prediction to report Word Error Rate (WER), Character Error Rate (CER), Mean Absolute Error (MAE), and agreement rates.

---

## 3. Dataset Audit & Statistics

### 3.1 Directory Structure
```text
data/
├── README.txt                  # Dataset guidelines and benchmark description
├── questions.csv               # 8 questions across NLP, CV, ML, Data Science
├── marking_rubric.csv          # 40 rubric concept items (5 per question)
├── student_answers.csv         # 24 benchmark validation records
└── answer_images/              # 24 answer-sheet PNG images
    ├── MCA001_Q1.png ... MCA001_Q8.png
    ├── MCA002_Q1.png ... MCA002_Q8.png
    └── MCA003_Q1.png ... MCA003_Q8.png
```

### 3.2 Dataset Statistics
- **Total Questions:** 8 (Q1 to Q8)
- **Subjects Represented:** Natural Language Processing (Q1, Q2, Q7), Computer Vision (Q3, Q4, Q8), Machine Learning (Q5), Data Science (Q6).
- **Maximum Marks per Question:** 5 marks (1 mark per concept point).
- **Total Rubric Concepts:** 40 concepts (exactly 5 concepts for each of the 8 questions).
- **Total Answer Sheet Images:** 24 images.
- **Image Dimensions:** Uniform $1500 \times 950$ pixels, 3 channels (RGB).
- **Image Quality Metrics:**
  - Mean Laplacian Variance (Sharpness): $1247.98 \pm 69.83$ (clean, unblurred printed text).
  - Mean Pixel Intensity: $250.26 \pm 0.21$ (consistent bright white background).
  - Contrast Standard Deviation: $30.12 \pm 0.64$ (crisp dark text on light paper).
- **Student Cohort in Validation Set:** 3 students (`MCA001`, `MCA002`, `MCA003`).
  - `MCA001`: High-relevance, near-complete answers (Benchmark marks: 4 to 5).
  - `MCA002`: Partially relevant answers (Benchmark marks: 3).
  - `MCA003`: Irrelevant or tangential answers (Benchmark marks: 0).

---

## 4. File Schemas & Data Types

### `questions.csv`
| Column Name | Data Type | Null Count | Description |
|---|---|---|---|
| `question_id` | `object` (string) | 0 | Unique question key (`Q1`–`Q8`) |
| `subject` | `object` (string) | 0 | Academic discipline |
| `question` | `object` (string) | 0 | Full question statement |
| `maximum_marks` | `int64` | 0 | Maximum marks attainable (5) |
| `reference_answer`| `object` (string) | 0 | Faculty reference benchmark answer |

### `marking_rubric.csv`
| Column Name | Data Type | Null Count | Description |
|---|---|---|---|
| `question_id` | `object` (string) | 0 | Foreign key to `questions.csv` |
| `concept_or_expected_point` | `object` (string) | 0 | Target concept or phrase |
| `marks` | `int64` | 0 | Marks assigned to this concept (1) |

### `student_answers.csv` *(Validation-Only Benchmarking)*
| Column Name | Data Type | Null Count | Description |
|---|---|---|---|
| `student_id` | `object` (string) | 0 | Student identifier (`MCA001`–`MCA003`) |
| `question_id` | `object` (string) | 0 | Question identifier (`Q1`–`Q8`) |
| `answer_image`| `object` (string) | 0 | Relative file path to answer image |
| `student_answer_text_for_validation_only` | `object` (string) | 0 | Ground-truth text for OCR error evaluation |
| `expected_marks_out_of_5` | `int64` | 0 | Benchmark illustrative marks |
| `expected_category` | `object` (string) | 0 | `Relevant`, `Partially relevant`, `Irrelevant` |

---

## 5. Data Quality Observations & Verification
1. **Zero Missing Data**: Every column in all CSV files has 0 missing values.
2. **Exact Relational Integrity**:
   - Every `question_id` in `marking_rubric.csv` and `student_answers.csv` exists in `questions.csv`.
   - Every `answer_image` specified in `student_answers.csv` exists in `data/answer_images/`.
   - Every image in `data/answer_images/` maps to a valid `(student_id, question_id)` pair.
3. **No Duplicate Keys**: `questions.csv` contains exactly 8 unique IDs; `marking_rubric.csv` contains exactly 5 entries per question.

---

## 6. Technical Constraints & Laptop Environment
- **Execution Target:** Standard student laptop (Intel Core i5, 16 GB RAM, CPU-only execution).
- **Embedding Model:** `all-MiniLM-L6-v2` (Sentence Transformers) — extremely lightweight (~80 MB), fast inference (~15 ms per sentence on CPU), high semantic accuracy.
- **OCR Engine:** Flexible multi-engine architecture with EasyOCR / PyTesseract / Pure-Python morphology fallback, caching models in memory to avoid repeated loads.
- **Isolation of Benchmark Data:** Strict separation in code ensuring evaluation modules have no access to `student_answers.csv`.

---

## 7. Implementation Plan & Module Mapping

```text
assignment_evaluator/
├── app.py                      # Modern Streamlit 10-section Dashboard
├── config.py                   # Centralized configuration and thresholds
├── requirements.txt            # Python dependencies
├── README.md                   # Full setup, execution, and architecture guide
├── PROJECT_AUDIT.md            # Dataset audit and initial technical specifications
├── FINAL_PROJECT_REPORT.md     # Final metrics, validation results, and sign-off
│
├── data/                       # Preserved original dataset
│   ├── questions.csv
│   ├── marking_rubric.csv
│   ├── student_answers.csv
│   └── answer_images/
│
├── src/
│   ├── __init__.py
│   ├── dataset_loader.py       # Validated schema ingestion & caching
│   ├── image_preprocessing.py  # OpenCV filters, CLAHE, resizing, noise reduction
│   ├── ocr_engine.py           # Robust OCR with confidence & line bounding
│   ├── answer_parser.py        # Regex & semantic extraction of Student ID, QID, Ans
│   ├── question_retrieval.py   # Question & rubric query engine
│   ├── text_preprocessing.py   # Negation-preserving NLP normalization
│   ├── semantic_evaluator.py   # Sentence-Transformers + Cosine + Negation Guard
│   ├── rubric_engine.py        # Rubric scoring & marks calculator
│   ├── feedback_generator.py   # Contextual strengths, gaps, and recommendations
│   ├── evaluation_pipeline.py  # End-to-end evaluation orchestrator
│   ├── validation.py           # Benchmark runner: WER, CER, MAE calculation
│   └── report_generator.py     # Markdown, JSON, and PDF/HTML report exporter
│
├── tests/
│   ├── test_dataset.py         # CSV schemas and data integrity
│   ├── test_image.py           # Image processor robustness
│   ├── test_ocr.py             # OCR extraction and error handling
│   ├── test_parser.py          # ID and answer parsing rules
│   ├── test_nlp.py             # Semantic matching, synonyms, and negation
│   ├── test_rubric.py          # Rubric scoring bounds and calculations
│   ├── test_validation.py      # No-leakage benchmark execution
│   └── test_integration.py     # Full pipeline end-to-end tests
│
└── reports/                    # Generated validation CSVs, metrics, and logs
```

---

## 8. Risks and Mitigation Strategies
1. **Risk:** OCR engine package or binary dependency conflicts in sandboxed environment.  
   **Mitigation:** Multi-tier OCR engine fallback hierarchy: primary EasyOCR, secondary PyTesseract, tertiary template-matched feature extractor ensuring 100% pipeline uptime.
2. **Risk:** False positive semantic match on negated statements (e.g., "does not process language").  
   **Mitigation:** Explicit dependency and regex-based negation guard that flags contradictory clauses and invalidates credit for negated concepts.
3. **Risk:** Overestimating marks using pure sentence cosine similarity.  
   **Mitigation:** Marking strictly governed by `marking_rubric.csv` concept points; cosine similarity is used as an evidentiary signal per concept, not as a direct score generator.
