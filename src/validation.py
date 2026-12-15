"""
Validation and Benchmarking Module
Evaluates all 24 dataset images in zero-leakage workflow:
Image -> Preprocessing -> OCR -> Parsing -> NLP Rubric Evaluation -> Prediction.
Only after prediction is generated is student_answers.csv accessed for verification.
"""

import os
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

import config
from src.dataset_loader import DatasetLoader
from src.evaluation_pipeline import EvaluationPipeline

def levenshtein_distance(s1: str, s2: str) -> int:
    """Calculates Levenshtein edit distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]

def calculate_cer(reference: str, hypothesis: str) -> float:
    """Calculates Character Error Rate (CER)."""
    ref_clean = reference.strip()
    if not ref_clean:
        return 0.0 if not hypothesis.strip() else 1.0
    dist = levenshtein_distance(ref_clean, hypothesis.strip())
    return min(1.0, dist / len(ref_clean))

def calculate_wer(reference: str, hypothesis: str) -> float:
    """Calculates Word Error Rate (WER)."""
    ref_words = reference.strip().split()
    hyp_words = hypothesis.strip().split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    dist = levenshtein_distance(ref_words, hyp_words)
    return min(1.0, dist / len(ref_words))

class BenchmarkValidator:
    """Automates independent prediction generation and subsequent benchmark validation."""

    def __init__(self, data_dir: Optional[Path] = None):
        self.loader = DatasetLoader(data_dir=data_dir)
        self.pipeline = EvaluationPipeline()

    def run_benchmark(self, max_samples: Optional[int] = None) -> Dict[str, Any]:
        """
        Executes end-to-end evaluation across all available dataset answer images,
        then benchmarks predictions against student_answers.csv.
        """
        benchmark_df = self.loader.load_benchmark_data()
        images_dir = self.loader.images_dir

        if not images_dir.exists():
            raise FileNotFoundError(f"Answer images directory not found: {images_dir}")

        image_files = sorted([f for f in os.listdir(images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        if max_samples:
            image_files = image_files[:max_samples]

        predictions = []

        print(f"Beginning benchmark evaluation on {len(image_files)} student answer images...")

        # Phase 1: Pure Image -> Prediction (Zero Access to Benchmark CSV Answers)
        for idx, img_name in enumerate(image_files, 1):
            img_path = images_dir / img_name
            print(f"[{idx}/{len(image_files)}] Evaluating {img_name}...")
            
            try:
                eval_res = self.pipeline.evaluate_image(str(img_path))
                predictions.append({
                    "image_filename": img_name,
                    "image_path": str(img_path),
                    "pred_student_id": eval_res.get("student_id", ""),
                    "pred_question_id": eval_res.get("question_id", ""),
                    "pred_student_answer": eval_res.get("student_answer", ""),
                    "pred_preliminary_marks": eval_res.get("preliminary_marks", 0.0),
                    "pred_covered_concepts": eval_res.get("covered_concepts", []),
                    "pred_missing_concepts": eval_res.get("missing_concepts", []),
                    "pred_overall_similarity": eval_res.get("overall_similarity", 0.0),
                    "ocr_confidence": eval_res.get("ocr_confidence", 0.0),
                    "success": eval_res.get("success", False),
                    "eval_payload": eval_res
                })
            except Exception as e:
                print(f"Error evaluating {img_name}: {e}")
                predictions.append({
                    "image_filename": img_name,
                    "image_path": str(img_path),
                    "pred_student_id": "",
                    "pred_question_id": "",
                    "pred_student_answer": "",
                    "pred_preliminary_marks": 0.0,
                    "pred_covered_concepts": [],
                    "pred_missing_concepts": [],
                    "pred_overall_similarity": 0.0,
                    "ocr_confidence": 0.0,
                    "success": False,
                    "error": str(e)
                })

        # Phase 2: Post-Prediction Verification (Comparison with Benchmark)
        comparison_records = []
        cer_list = []
        wer_list = []
        abs_errors = []
        exact_matches = 0
        within_one_matches = 0

        for pred in predictions:
            img_file = pred["image_filename"]
            # Look up corresponding ground truth row by answer_image filename
            match = benchmark_df[benchmark_df["answer_image"].str.endswith(img_file)]
            if match.empty:
                # Try matching by student_id and question_id parsed from filename
                parts = img_file.replace(".png", "").split("_")
                if len(parts) == 2:
                    match = benchmark_df[(benchmark_df["student_id"] == parts[0]) & (benchmark_df["question_id"] == parts[1])]

            if not match.empty:
                gt_row = match.iloc[0]
                gt_answer = str(gt_row["student_answer_text_for_validation_only"]).strip()
                gt_marks = float(gt_row["expected_marks_out_of_5"])
                gt_category = str(gt_row["expected_category"]).strip()
                gt_sid = str(gt_row["student_id"]).strip()
                gt_qid = str(gt_row["question_id"]).strip()

                pred_ans = pred["pred_student_answer"].strip()
                pred_marks = float(pred["pred_preliminary_marks"])

                # OCR Metrics
                cer = calculate_cer(gt_answer, pred_ans)
                wer = calculate_wer(gt_answer, pred_ans)
                cer_list.append(cer)
                wer_list.append(wer)

                # Scoring Metrics
                err = abs(pred_marks - gt_marks)
                abs_errors.append(err)
                if pred_marks == gt_marks:
                    exact_matches += 1
                if err <= 1.0:
                    within_one_matches += 1

                id_match = (pred["pred_student_id"] == gt_sid) and (pred["pred_question_id"] == gt_qid)

                comparison_records.append({
                    "image": img_file,
                    "benchmark_student_id": gt_sid,
                    "predicted_student_id": pred["pred_student_id"],
                    "benchmark_question_id": gt_qid,
                    "predicted_question_id": pred["pred_question_id"],
                    "id_extraction_correct": id_match,
                    "benchmark_expected_marks": gt_marks,
                    "predicted_preliminary_marks": pred_marks,
                    "absolute_error": round(err, 2),
                    "benchmark_category": gt_category,
                    "predicted_overall_similarity": pred["pred_overall_similarity"],
                    "ocr_cer": round(cer, 4),
                    "ocr_wer": round(wer, 4),
                    "ocr_confidence": round(pred["ocr_confidence"], 4),
                    "covered_concept_count": len(pred["pred_covered_concepts"]),
                    "missing_concept_count": len(pred["pred_missing_concepts"]),
                    "ocr_extracted_answer": pred_ans,
                    "benchmark_answer_text": gt_answer
                })

        # Summary Telemetry
        total_eval = len(comparison_records)
        mae = float(np.mean(abs_errors)) if abs_errors else 0.0
        mean_cer = float(np.mean(cer_list)) if cer_list else 0.0
        mean_wer = float(np.mean(wer_list)) if wer_list else 0.0
        exact_acc = (exact_matches / total_eval) * 100 if total_eval else 0.0
        within_one_acc = (within_one_matches / total_eval) * 100 if total_eval else 0.0

        comp_df = pd.DataFrame(comparison_records)
        
        # Save validation artifacts
        out_csv = config.REPORTS_DIR / "benchmark_comparison.csv"
        comp_df.to_csv(out_csv, index=False)

        summary_metrics = {
            "total_samples_evaluated": total_eval,
            "mean_absolute_error_mae": round(mae, 3),
            "exact_mark_agreement_rate_pct": round(exact_acc, 2),
            "within_one_mark_agreement_rate_pct": round(within_one_acc, 2),
            "mean_ocr_cer": round(mean_cer, 4),
            "mean_ocr_wer": round(mean_wer, 4),
            "average_predicted_marks": round(float(comp_df["predicted_preliminary_marks"].mean()), 2) if not comp_df.empty else 0.0,
            "average_benchmark_marks": round(float(comp_df["benchmark_expected_marks"].mean()), 2) if not comp_df.empty else 0.0,
            "id_accuracy_pct": round((comp_df["id_extraction_correct"].sum() / max(total_eval, 1)) * 100, 2) if not comp_df.empty else 0.0,
            "output_csv_path": str(out_csv)
        }

        return {
            "summary_metrics": summary_metrics,
            "comparison_dataframe": comp_df,
            "predictions": predictions
        }
