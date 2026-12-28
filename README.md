# EvalAI: Intelligent Student Assignment Evaluation Assistant

EvalAI is a Python and Streamlit project that helps instructors review student assignment answers. It reads a student's answer-sheet image, extracts the text, compares the answer with the question's reference answer and marking rubric, and produces preliminary marks with an explanation of the result.

The goal is to make answer review more consistent and easier to inspect—not to replace an instructor. Faculty can correct OCR text, review the rubric breakdown, and adjust or approve the final marks.

## What the project does inside it

For each submitted answer-sheet image, EvalAI:

1. Checks and preprocesses the image to improve readability.
2. Uses EasyOCR to recognize text in the image.
3. Parses the recognized text to find the student ID, question ID, and answer.
4. Loads the matching question, reference answer, and rubric criteria from the project data.
5. Uses sentence embeddings and text-processing rules to assess how well the answer covers each rubric concept, including checks for negation or contradiction.
6. Calculates preliminary marks from the rubric and generates feedback about covered and missing concepts.
7. Shows the result in a Streamlit interface for faculty review and report export.

## Main features

- Upload `.png`, `.jpg`, or `.jpeg` answer-sheet images, or try the included sample images.
- Review and correct extracted student, question, and answer text before evaluation.
- See a concept-by-concept rubric breakdown, preliminary marks, and feedback.
- Review and adjust marks before confirming a faculty decision.
- Download evaluation reports in Markdown or JSON format.
- Run a separate benchmark against the supplied validation records.

## How the evaluation works

```text
Answer-sheet image
        |
        v
Image quality check and preprocessing
        |
        v
OCR text extraction (EasyOCR)
        |
        v
Student/question/answer parsing
        |
        v
Question and rubric lookup from data/
        |
        v
Semantic concept evaluation and contradiction checks
        |
        v
Preliminary marks and feedback
        |
        v
Faculty review and report export
```

The score is based on rubric concept coverage. Text similarity to a reference answer is used as a diagnostic measure; it is not, by itself, the mark. The result is a preliminary recommendation and should be checked by an instructor.

## Technology

- **Python** — application and evaluation pipeline
- **Streamlit** — interactive web interface
- **EasyOCR** — text extraction from answer-sheet images
- **OpenCV** — image preprocessing and quality checks
- **Sentence Transformers** — semantic text comparison
- **pandas / NumPy** — dataset and evaluation data handling
- **pytest** — automated tests

## Project structure

```text
.
├── app.py                  # Streamlit application
├── config.py               # Data paths and evaluation settings
├── requirements.txt        # Python dependencies
├── data/
│   ├── questions.csv       # Questions and reference answers
│   ├── marking_rubric.csv  # Rubric concepts for each question
│   ├── student_answers.csv # Validation answers and expected marks
│   └── answer_images/      # Sample answer-sheet images
├── src/
│   ├── answer_parser.py       # Parses IDs and answer text from OCR
│   ├── dataset_loader.py      # Loads and validates project data
│   ├── evaluation_pipeline.py # Coordinates end-to-end evaluation
│   ├── image_preprocessing.py # Prepares images for OCR
│   ├── ocr_engine.py          # Extracts text from images
│   ├── question_retrieval.py  # Retrieves questions and rubrics
│   ├── semantic_evaluator.py  # Evaluates rubric concepts
│   ├── rubric_engine.py       # Calculates preliminary marks
│   ├── feedback_generator.py  # Produces evaluation feedback
│   ├── report_generator.py    # Exports evaluation reports
│   └── validation.py          # Runs dataset benchmark validation
├── tests/                  # Automated tests
├── models/                 # Local model files/cache
├── outputs/                # Application outputs
└── reports/                # Benchmark reports
```

The application reads its default questions, rubric, and sample images from `data/`. The `MCA_Assignment_Evaluation_Dataset/` directory may also be present as a copy of the dataset.

## Requirements

- Python 3.10 or newer
- pip
- Enough disk space and memory for the OCR and NLP dependencies and their model files

## Installation

Open a terminal in the project directory.


### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell does not allow activating the virtual environment, you can run its Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the application

From the project directory, with the virtual environment active, run:

```bash
python -m streamlit run app.py
```

Streamlit prints a local URL in the terminal. Open it in your browser; the default is <http://localhost:8501>.

### Using the app

1. Open **Evaluate Assignment** in the sidebar.
2. Select an included dataset image or upload an answer sheet.
3. Start OCR and evaluation.
4. Check the extracted student ID, question ID, and answer. Correct them if necessary.
5. Review the rubric results, preliminary marks, and feedback.
6. Make any faculty adjustments and confirm the review.
7. Download the report if needed.

## Tests and benchmark

Run the automated test suite:

```bash
python -m pytest tests/ -v
```

Run the benchmark on the available sample images:

```bash
python -c "from src.validation import BenchmarkValidator; BenchmarkValidator().run_benchmark()"
```

The benchmark compares generated predictions with the validation records after evaluation and writes a comparison CSV to `reports/benchmark_comparison.csv`. It can take longer than launching the web app because it processes multiple images.

## Limitations

- OCR quality depends on image clarity, text layout, and handwriting. Always check the extracted text.
- Semantic matching and automated marks may not capture every valid answer or grading nuance.
- The current workflow is designed for text answers; diagrams and mathematical notation may not be evaluated reliably.
- Final grading decisions should be made by a qualified instructor.

## Dataset and privacy

The included dataset is provided for demonstration and evaluation. Before using the application with real student submissions, ensure you have permission to process the images and follow your institution's requirements for handling student data.
