"""
EvalAI: Intelligent Student Assignment Evaluation Assistant
Production Streamlit Application
"""

import os
import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from src.dataset_loader import DatasetLoader
from src.image_preprocessing import ImagePreprocessor
from src.ocr_engine import OCREngine
from src.answer_parser import AnswerParser
from src.question_retrieval import QuestionRetriever
from src.semantic_evaluator import SemanticEvaluator
from src.rubric_engine import RubricEngine
from src.feedback_generator import FeedbackGenerator
from src.report_generator import ReportGenerator

# Page Configuration
st.set_page_config(
    page_title="EvalAI - Assignment Evaluation Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-radius: 8px;
        padding: 16px;
        border-left: 4px solid #2563EB;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .score-badge-high {
        background-color: #DCFCE7;
        color: #15803D;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
    }
    .score-badge-med {
        background-color: #FEF9C3;
        color: #A16207;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
    }
    .score-badge-low {
        background-color: #FEE2E2;
        color: #B91C1C;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
    }
    .status-covered {
        color: #16A34A;
        font-weight: 600;
    }
    .status-missing {
        color: #DC2626;
        font-weight: 600;
    }
    .status-contradicted {
        color: #7C3AED;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

# Initialize singletons in session state
@st.cache_resource
def load_components():
    loader = DatasetLoader()
    retriever = QuestionRetriever(loader)
    rubric_engine = RubricEngine()
    stats = loader.get_dataset_statistics()
    return loader, retriever, rubric_engine, stats

loader, retriever, rubric_engine, dataset_stats = load_components()

# Session State Initialization
if "evaluation_data" not in st.session_state:
    st.session_state.evaluation_data = None
if "faculty_marks" not in st.session_state:
    st.session_state.faculty_marks = None
if "faculty_status" not in st.session_state:
    st.session_state.faculty_status = "PRELIMINARY"
if "faculty_comments" not in st.session_state:
    st.session_state.faculty_comments = ""
if "faculty_name" not in st.session_state:
    st.session_state.faculty_name = "Prof. Evaluator"

# Sidebar Navigation
st.sidebar.image("https://img.icons8.com/fluency/96/graduation-cap.png", width=64)
st.sidebar.title("EvalAI Assistant")
st.sidebar.markdown("**AI-Powered Assignment Grading**")

nav_selection = st.sidebar.radio(
    "Navigation",
    ["📊 Dashboard & Dataset", "📝 Evaluate Assignment", "📈 Benchmark & Metrics", "ℹ️ System Architecture"],
    index=1 if st.session_state.evaluation_data else 0
)

st.sidebar.markdown("---")
st.sidebar.caption("System Status: **Ready (CPU Mode)**")
st.sidebar.caption(f"Questions Loaded: **{dataset_stats['total_questions']}**")
st.sidebar.caption(f"Rubric Concepts: **{dataset_stats['total_rubric_concepts']}**")
st.sidebar.caption(f"Sample Images: **{dataset_stats['total_answer_images']}**")

# ==============================================================================
# PAGE 1: DASHBOARD & DATASET
# ==============================================================================
if nav_selection == "📊 Dashboard & Dataset":
    st.markdown('<div class="main-header">EvalAI: Dataset & System Overview</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Automated educational evaluation platform using Computer Vision & NLP</div>', unsafe_allow_html=True)

    # Top Metric Tiles
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Questions", dataset_stats["total_questions"], "4 Subjects")
    with col2:
        st.metric("Rubric Criteria", dataset_stats["total_rubric_concepts"], "5 per Question")
    with col3:
        st.metric("Answer Images", dataset_stats["total_answer_images"], "Standard 1500x950")
    with col4:
        st.metric("Max Marks / Q", "5 Marks", "1 Mark / Concept")

    st.markdown("### 📋 Faculty Reference Question Database")
    q_df = loader.load_questions()
    st.dataframe(
        q_df[["question_id", "subject", "question", "maximum_marks"]],
        use_container_width=True,
        hide_index=True
    )

    with st.expander("🔍 View Complete Marking Rubrics (40 Concept Points)"):
        r_df = loader.load_rubric()
        st.dataframe(r_df, use_container_width=True, hide_index=True)

    st.markdown("### 🛠️ Evaluation Pipeline Workflow")
    st.info("""
    1. **Upload Answer Sheet**: Input `.png`, `.jpg`, or `.jpeg` scanned student submission.
    2. **Image Preprocessing**: Grayscale filtering, noise removal, and CLAHE contrast enhancement.
    3. **OCR Text Extraction**: Reading order preservation with line-level confidence scoring.
    4. **Answer Parsing**: Extraction of Student ID (with O/0 normalization), Question ID, and Answer text.
    5. **Knowledge Base Retrieval**: Fetches faculty reference answer and exact 5 rubric concept requirements.
    6. **NLP Semantic Evaluation**: Evaluates concept coverage using Sentence Transformers and detects negations.
    7. **Rubric Scoring**: Computes preliminary marks bounded strictly between 0 and 5.
    8. **Faculty Review**: Faculty supervises results, overrides marks if desired, and signs off.
    """)

# ==============================================================================
# PAGE 2: EVALUATE ASSIGNMENT
# ==============================================================================
elif nav_selection == "📝 Evaluate Assignment":
    st.markdown('<div class="main-header">Student Assignment Evaluation</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload an answer-sheet image or select a sample image from the dataset</div>', unsafe_allow_html=True)

    upload_col, preview_col = st.columns([1, 1])

    with upload_col:
        st.markdown("#### 1. Input Image Selection")
        source_type = st.radio("Choose Input Method:", ["Select Dataset Image", "Upload Custom Image"], horizontal=True)

        selected_image_path = None
        uploaded_file = None

        if source_type == "Select Dataset Image":
            img_dir = loader.images_dir
            if img_dir.exists():
                available_images = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                chosen_filename = st.selectbox("Select a student submission image:", available_images, index=0)
                selected_image_path = str(img_dir / chosen_filename)
            else:
                st.error("Dataset answer_images directory not found.")
        else:
            uploaded_file = st.file_uploader("Upload student answer image (PNG, JPG, JPEG):", type=["png", "jpg", "jpeg"])

        run_evaluation_btn = st.button("🚀 Run OCR & Evaluate Answer", type="primary", use_container_width=True)

    with preview_col:
        st.markdown("#### 2. Image Preview & Quality Check")
        display_img = None
        if source_type == "Select Dataset Image" and selected_image_path:
            display_img = Image.open(selected_image_path)
            st.image(display_img, caption=f"Selected: {os.path.basename(selected_image_path)}", use_container_width=True)
        elif uploaded_file is not None:
            display_img = Image.open(uploaded_file)
            st.image(display_img, caption="Uploaded Image", use_container_width=True)
        else:
            st.info("Please select or upload an answer sheet image to preview.")

    # Execution Trigger
    if run_evaluation_btn:
        with st.spinner("Processing image through Computer Vision and NLP pipeline..."):
            try:
                # Load input
                img_input = selected_image_path if source_type == "Select Dataset Image" else uploaded_file.getvalue()
                
                # Step 1: Preprocess
                prep = ImagePreprocessor.preprocess_pipeline(img_input)
                quality = prep["quality_metrics"]

                # Step 2: OCR
                ocr_res = OCREngine.extract_text(prep["processed_image"], preprocess=False)
                if not ocr_res["success"]:
                    st.error(f"OCR Error: {ocr_res.get('error', 'Unknown error')}")
                else:
                    raw_text = ocr_res["raw_text"]
                    # Step 3: Parse
                    parsed = AnswerParser.parse(raw_text, ocr_res["detected_lines"])

                    # Step 4: Retrieve Question & Rubric
                    retrieval = retriever.retrieve(
                        question_id=parsed["question_id"],
                        candidate_text=parsed["extracted_question"]
                    )

                    if not retrieval["found"]:
                        st.error(f"Retrieval error: {retrieval.get('error')}")
                    else:
                        resolved_qid = retrieval["question_id"]
                        ref_answer = retrieval["reference_answer"]
                        rubric_items = retrieval["rubric_items"]
                        max_marks = retrieval["maximum_marks"]

                        # Step 5: Semantic Evaluation
                        overall_sim = SemanticEvaluator.compute_overall_similarity(parsed["student_answer"], ref_answer)
                        concept_evals = SemanticEvaluator.evaluate_all_concepts(rubric_items, parsed["student_answer"])

                        # Step 6: Rubric Scoring
                        rubric_scoring = rubric_engine.score_concepts(rubric_items, concept_evals, max_marks)

                        # Step 7: Feedback
                        feedback = FeedbackGenerator.generate(
                            rubric_scoring,
                            subject=retrieval["subject"],
                            question_text=retrieval["question"]
                        )

                        # Store in session state
                        st.session_state.evaluation_data = {
                            "student_id": parsed["student_id"],
                            "question_id": resolved_qid,
                            "subject": retrieval["subject"],
                            "question": retrieval["question"],
                            "extracted_question_ocr": parsed["extracted_question"],
                            "reference_answer": ref_answer,
                            "student_answer": parsed["student_answer"],
                            "raw_ocr_text": raw_text,
                            "ocr_confidence": ocr_res["average_confidence"],
                            "image_quality": quality,
                            "overall_similarity": overall_sim,
                            "preliminary_marks": rubric_scoring["preliminary_marks"],
                            "maximum_marks": max_marks,
                            "percentage": rubric_scoring["percentage"],
                            "rubric_breakdown": rubric_scoring["scored_breakdown"],
                            "covered_concepts": rubric_scoring["covered_concepts"],
                            "partially_covered_concepts": rubric_scoring["partially_covered_concepts"],
                            "missing_concepts": rubric_scoring["missing_concepts"],
                            "contradicted_concepts": rubric_scoring["contradicted_concepts"],
                            "uncertain_concepts": rubric_scoring["uncertain_concepts"],
                            "requires_faculty_review": rubric_scoring["requires_faculty_review"],
                            "feedback": feedback
                        }
                        st.session_state.faculty_marks = rubric_scoring["preliminary_marks"]
                        st.session_state.faculty_status = "PRELIMINARY"
                        st.rerun()

            except Exception as e:
                st.error(f"Pipeline execution encountered an error: {str(e)}")

    # Display Evaluation Report if available
    eval_data = st.session_state.evaluation_data
    if eval_data:
        st.markdown("---")
        st.markdown("## 🔍 Evaluation & Assessment Report")

        # Human-in-the-loop OCR Verification Tab
        with st.expander("✏️ OCR Extraction Details & Manual Corrections", expanded=False):
            st.info("Faculty may correct OCR parsing discrepancies below and re-evaluate if necessary.")
            corr_col1, corr_col2 = st.columns(2)
            with corr_col1:
                edit_sid = st.text_input("Verified Student ID:", value=eval_data["student_id"])
                edit_qid = st.text_input("Verified Question ID:", value=eval_data["question_id"])
            with corr_col2:
                edit_ans = st.text_area("Verified Student Answer Text:", value=eval_data["student_answer"], height=95)

            if st.button("Apply Corrections & Re-Score"):
                with st.spinner("Re-evaluating with corrected parameters..."):
                    retrieval = retriever.retrieve(question_id=edit_qid)
                    if retrieval["found"]:
                        ref_ans = retrieval["reference_answer"]
                        rub_items = retrieval["rubric_items"]
                        overall_sim = SemanticEvaluator.compute_overall_similarity(edit_ans, ref_ans)
                        c_evals = SemanticEvaluator.evaluate_all_concepts(rub_items, edit_ans)
                        r_score = rubric_engine.score_concepts(rub_items, c_evals, retrieval["maximum_marks"])
                        fb = FeedbackGenerator.generate(r_score, subject=retrieval["subject"], question_text=retrieval["question"])

                        eval_data["student_id"] = edit_sid
                        eval_data["question_id"] = edit_qid
                        eval_data["student_answer"] = edit_ans
                        eval_data["reference_answer"] = ref_ans
                        eval_data["subject"] = retrieval["subject"]
                        eval_data["question"] = retrieval["question"]
                        eval_data["overall_similarity"] = overall_sim
                        eval_data["preliminary_marks"] = r_score["preliminary_marks"]
                        eval_data["percentage"] = r_score["percentage"]
                        eval_data["rubric_breakdown"] = r_score["scored_breakdown"]
                        eval_data["covered_concepts"] = r_score["covered_concepts"]
                        eval_data["missing_concepts"] = r_score["missing_concepts"]
                        eval_data["contradicted_concepts"] = r_score["contradicted_concepts"]
                        eval_data["feedback"] = fb
                        st.session_state.faculty_marks = r_score["preliminary_marks"]
                        st.success("Corrections applied successfully!")
                        st.rerun()

            st.text_area("Raw OCR Engine Output:", value=eval_data["raw_ocr_text"], height=120, disabled=True)

        # Overview Metrics
        m1, m2, m3, m4 = st.columns(4)
        prelim = eval_data["preliminary_marks"]
        max_m = eval_data["maximum_marks"]
        pct = eval_data["percentage"]

        with m1:
            st.metric("Student ID", eval_data["student_id"])
        with m2:
            st.metric("Question ID", eval_data["question_id"], eval_data["subject"])
        with m3:
            st.metric("Preliminary Score", f"{prelim} / {max_m}", f"{pct}%")
        with m4:
            st.metric("Diagnostic Similarity", f"{eval_data['overall_similarity']:.2f}", "Informative Signal")

        st.markdown("### 📖 Question & Reference Benchmark")
        st.write(f"**Question:** {eval_data['question']}")
        st.write(f"**Faculty Reference Answer:** *{eval_data['reference_answer']}*")
        st.write(f"**Student Written Answer:** *\"{eval_data['student_answer']}\"*")

        # Rubric Breakdown Table
        st.markdown("### 🎯 Concept-by-Concept Rubric Analysis")
        rubric_rows = []
        for item in eval_data["rubric_breakdown"]:
            status = item["status"]
            status_symbol = "✅ Covered" if status == "Covered" else ("⚠️ Partial" if status == "Partially Covered" else ("⛔ Contradicted" if status == "Contradicted" else "❌ Missing"))
            rubric_rows.append({
                "Rubric Concept": item["concept"],
                "Evaluation Status": status_symbol,
                "Awarded Marks": item["marks_awarded"],
                "Allocated Marks": item["allocated_marks"],
                "Similarity": f"{item['similarity_score']:.2f}",
                "Evidence from Answer": item["evidence"] or "-",
                "Decision Reason": item["reason"]
            })

        st.dataframe(pd.DataFrame(rubric_rows), use_container_width=True, hide_index=True)

        # Actionable Feedback
        st.markdown("### 💡 Diagnostic Feedback for Student")
        fb = eval_data["feedback"]
        st.info(f"**Verdict:** {fb.get('overall_verdict', '')}")
        st.markdown(fb.get("formatted_feedback_text", ""))

        if fb.get("recommendations"):
            st.markdown("**Actionable Suggestions for Improvement:**")
            for rec in fb["recommendations"]:
                st.markdown(f"- {rec}")

        # Faculty Supervisory Sign-Off Section
        st.markdown("---")
        st.markdown("### 👨‍🏫 Faculty Supervisory Review & Sign-Off")
        st.caption("Marks generated by AI are preliminary and must be reviewed and approved by faculty.")

        fac_col1, fac_col2, fac_col3 = st.columns([1, 1, 2])
        with fac_col1:
            faculty_input_marks = st.number_input(
                "Final Approved Marks (out of 5):",
                min_value=0.0,
                max_value=float(max_m),
                value=float(st.session_state.faculty_marks),
                step=0.5
            )
        with fac_col2:
            faculty_decision = st.selectbox(
                "Assessment Decision:",
                ["APPROVED", "MODIFIED", "REJECTED"],
                index=0 if faculty_input_marks == prelim else 1
            )
        with fac_col3:
            faculty_notes = st.text_input("Faculty Notes / Remarks:", value=st.session_state.faculty_comments, placeholder="Optional remarks on assessment...")

        sign_col1, sign_col2 = st.columns(2)
        with sign_col1:
            if st.button("💾 Confirm Faculty Approval", type="primary", use_container_width=True):
                st.session_state.faculty_marks = faculty_input_marks
                st.session_state.faculty_status = faculty_decision
                st.session_state.faculty_comments = faculty_notes
                st.success(f"Evaluation marked as {faculty_decision} with {faculty_input_marks}/{max_m} marks.")

        with sign_col2:
            if st.button("🔄 Evaluate Another Answer Sheet", use_container_width=True):
                st.session_state.evaluation_data = None
                st.rerun()

        # Download Section
        st.markdown("### 📥 Export Evaluation Report")
        down_col1, down_col2 = st.columns(2)

        md_report = ReportGenerator.generate_markdown(
            eval_data,
            faculty_name=st.session_state.faculty_name,
            faculty_marks=st.session_state.faculty_marks,
            faculty_comments=st.session_state.faculty_comments,
            status=st.session_state.faculty_status
        )
        json_report = ReportGenerator.generate_json(
            eval_data,
            faculty_marks=st.session_state.faculty_marks,
            faculty_comments=st.session_state.faculty_comments,
            status=st.session_state.faculty_status
        )

        with down_col1:
            st.download_button(
                "📄 Download Markdown Report (.md)",
                data=md_report,
                file_name=f"eval_report_{eval_data['student_id']}_{eval_data['question_id']}.md",
                mime="text/markdown",
                use_container_width=True
            )
        with down_col2:
            st.download_button(
                "📦 Download JSON Summary (.json)",
                data=json_report,
                file_name=f"eval_report_{eval_data['student_id']}_{eval_data['question_id']}.json",
                mime="application/json",
                use_container_width=True
            )

# ==============================================================================
# PAGE 3: BENCHMARK & METRICS
# ==============================================================================
elif nav_selection == "📈 Benchmark & Metrics":
    st.markdown('<div class="main-header">Dataset Validation & Performance Benchmark</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Post-prediction evaluation across all 24 dataset images compared against ground-truth benchmarks</div>', unsafe_allow_html=True)

    benchmark_csv_path = config.REPORTS_DIR / "benchmark_comparison.csv"
    
    if benchmark_csv_path.exists():
        comp_df = pd.read_csv(benchmark_csv_path)
        
        # Metrics summary
        mae = comp_df["absolute_error"].mean()
        exact_rate = (comp_df["benchmark_expected_marks"] == comp_df["predicted_preliminary_marks"]).mean() * 100
        within_one = (comp_df["absolute_error"] <= 1.0).mean() * 100
        mean_cer = comp_df["ocr_cer"].mean()
        mean_wer = comp_df["ocr_wer"].mean()
        id_acc = comp_df["id_extraction_correct"].mean() * 100

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Mean Absolute Error (MAE)", f"{mae:.2f} Marks", "Scoring Error")
        with c2:
            st.metric("Within ±1 Mark Agreement", f"{within_one:.1f}%", f"{int(within_one*24/100)} / 24 correct")
        with c3:
            st.metric("Exact Mark Agreement", f"{exact_rate:.1f}%", f"{int(exact_rate*24/100)} / 24 matches")
        with c4:
            st.metric("Student & QID Accuracy", f"{id_acc:.1f}%", "OCR Parsing")

        st.markdown("### 📊 Comprehensive 24-Image Benchmark Comparison Table")
        st.dataframe(
            comp_df[[
                "image", "benchmark_student_id", "predicted_student_id",
                "benchmark_question_id", "benchmark_expected_marks",
                "predicted_preliminary_marks", "absolute_error",
                "benchmark_category", "ocr_cer", "ocr_wer"
            ]],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "📥 Download Full Benchmark Comparison CSV",
            data=comp_df.to_csv(index=False),
            file_name="benchmark_comparison_results.csv",
            mime="text/csv"
        )
    else:
        st.info("Benchmark report not yet generated. Running validation will populate this view.")

# ==============================================================================
# PAGE 4: SYSTEM ARCHITECTURE
# ==============================================================================
elif nav_selection == "ℹ️ System Architecture":
    st.markdown('<div class="main-header">System Architecture & Technical Design</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Modular, CPU-optimized, zero-leakage pipeline design</div>', unsafe_allow_html=True)

    st.markdown("""
    ### 🏗️ Complete Component Architecture
    ```text
    STUDENT ANSWER SHEET (PNG / JPG)
                 │
                 ▼
      [ ImagePreprocessor ]  ──> Grayscale, Denoising, CLAHE, Laplacian Sharpness Check
                 │
                 ▼
         [ OCREngine ]        ──> EasyOCR (CRAFT + BiLSTM English Model, CPU Mode)
                 │
                 ▼
       [ AnswerParser ]       ──> Regex Extraction, 'O'/'0' Normalization, QID & Answer Split
                 │
                 ▼
     [ QuestionRetriever ]    ──> Query questions.csv & marking_rubric.csv
                 │
                 ▼
    [ SemanticEvaluator ]     ──> Sentence-Transformers (all-MiniLM-L6-v2), Cosine Sim,
                                  and Negation Guard ('not', 'never', 'cannot')
                 │
                 ▼
       [ RubricEngine ]       ──> Independent Concept Scoring, Bound enforcement [0, 5]
                 │
                 ▼
    [ FeedbackGenerator ]     ──> Actionable diagnostic strengths, gaps, and suggestions
                 │
                 ▼
      [ Streamlit App ]       ──> Interactive Dashboard, Human Corrections & Faculty Sign-Off
    ```

    ### 🔒 Data Governance & Zero Leakage Compliance
    - **Isolation Rule:** `student_answers.csv` is completely isolated from all prediction code.
    - **Execution Path:** Uploaded Image $\\rightarrow$ OCR $\\rightarrow$ Extracted Answer $\\rightarrow$ NLP Evaluation $\\rightarrow$ Predicted Marks.
    - **Validation:** Benchmark comparisons take place purely *post-prediction* for measuring CER, WER, and MAE.
    """)
