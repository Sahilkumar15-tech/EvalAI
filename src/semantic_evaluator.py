"""
Semantic Evaluator Module
Evaluates student answers against rubric concepts using Sentence Transformers,
cosine similarity, negation/contradiction detection, and fallback NLP matching.
"""

import os
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

import config
from src.text_preprocessing import TextPreprocessor

class SemanticEvaluator:
    """Evaluates semantic concept coverage with negation guards and sentence-level evidence extraction."""

    _model_instance = None
    _spacy_instance = None

    @classmethod
    def get_embedding_model(cls):
        """Initializes and caches the SentenceTransformer model with local fallback."""
        if cls._model_instance is not None:
            return cls._model_instance

        local_path = config.BASE_DIR / "models" / "sentence_transformers" / "all-MiniLM-L6-v2"
        from sentence_transformers import SentenceTransformer

        if local_path.exists():
            try:
                cls._model_instance = SentenceTransformer(str(local_path))
                return cls._model_instance
            except Exception:
                pass

        try:
            cls._model_instance = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
        except Exception:
            # Fallback will be handled gracefully in encoding
            cls._model_instance = None

        return cls._model_instance

    @classmethod
    def get_spacy_nlp(cls):
        """Initializes and caches spaCy en_core_web_sm."""
        if cls._spacy_instance is None:
            try:
                import spacy
                cls._spacy_instance = spacy.load(config.SPACY_MODEL_NAME)
            except Exception:
                cls._spacy_instance = None
        return cls._spacy_instance

    @classmethod
    def compute_embedding(cls, text: str) -> np.ndarray:
        """Computes semantic embedding for a text string."""
        model = cls.get_embedding_model()
        if model is not None:
            return model.encode(text, convert_to_numpy=True, normalize_embeddings=True)

        # Fallback: bag-of-words / SpaCy vector
        nlp = cls.get_spacy_nlp()
        if nlp is not None:
            doc = nlp(text)
            if doc.has_vector and np.linalg.norm(doc.vector) > 0:
                vec = doc.vector
                return vec / np.linalg.norm(vec)

        # Lexical token one-hot fallback
        tokens = TextPreprocessor.tokenize(text)
        hashed = np.zeros(128, dtype=np.float32)
        for t in tokens:
            hashed[hash(t) % 128] += 1.0
        norm = np.linalg.norm(hashed)
        return hashed / (norm if norm > 0 else 1.0)

    @classmethod
    def cosine_similarity(cls, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Calculates cosine similarity between two unit vectors."""
        dot = float(np.dot(vec_a, vec_b))
        return max(0.0, min(1.0, dot))

    @classmethod
    def compute_overall_similarity(cls, student_answer: str, reference_answer: str) -> float:
        """
        Computes overall semantic similarity between student answer and reference answer.
        NOTE: This is a diagnostic signal, not the scoring authority.
        """
        if not student_answer or not reference_answer:
            return 0.0

        clean_student = TextPreprocessor.remove_stopwords_safe(student_answer)
        clean_ref = TextPreprocessor.remove_stopwords_safe(reference_answer)

        emb_student = cls.compute_embedding(clean_student)
        emb_ref = cls.compute_embedding(clean_ref)

        return round(cls.cosine_similarity(emb_student, emb_ref), 4)

    @classmethod
    def evaluate_concept(
        cls,
        concept: str,
        student_answer: str
    ) -> Dict[str, Any]:
        """
        Evaluates a single rubric concept against the student's answer.
        - Expands concept synonyms
        - Evaluates sentence/clause evidence
        - Detects negation/contradictions
        """
        if not student_answer or not student_answer.strip():
            return {
                "concept": concept,
                "covered": False,
                "status": "Missing",
                "similarity_score": 0.0,
                "matched_evidence": "",
                "reason": "Student answer is empty.",
                "is_negated": False
            }

        # Expand concept variants
        variants = TextPreprocessor.normalize_concept_string(concept)
        sentences = TextPreprocessor.split_into_sentences(student_answer)

        best_score = 0.0
        best_evidence = ""
        best_variant = ""
        is_negated_match = False

        concept_tokens = set(TextPreprocessor.tokenize(concept))

        # Test each sentence in student answer
        for sentence in sentences:
            sentence_clean = TextPreprocessor.clean_whitespace(sentence)
            if not sentence_clean:
                continue

            sentence_tokens = set(TextPreprocessor.tokenize(sentence_clean))
            has_negation = TextPreprocessor.detect_negation(sentence_clean)

            # Check exact keyword containment boost
            keyword_overlap = len(concept_tokens & sentence_tokens) / max(len(concept_tokens), 1)

            # Compare against each concept variant
            for variant in variants:
                emb_var = cls.compute_embedding(variant)
                emb_sent = cls.compute_embedding(sentence_clean)
                sim = cls.cosine_similarity(emb_var, emb_sent)

                # Keyword boost if high overlap
                if keyword_overlap >= 0.7:
                    sim = max(sim, 0.85)
                elif keyword_overlap >= 0.5:
                    sim = max(sim, 0.70)

                # Check if this sentence contains negation that directly affects the concept
                if has_negation and (keyword_overlap >= 0.4 or sim >= 0.6):
                    is_negated_match = True
                    best_evidence = sentence_clean
                    best_score = sim
                    best_variant = variant
                    break

                if sim > best_score:
                    best_score = sim
                    best_evidence = sentence_clean
                    best_variant = variant

            if is_negated_match:
                break

        # Handle Negation / Contradiction
        if is_negated_match:
            return {
                "concept": concept,
                "covered": False,
                "status": "Contradicted",
                "similarity_score": round(best_score, 4),
                "matched_evidence": best_evidence,
                "reason": f"Concept '{concept}' appeared in a negated or contradictory statement.",
                "is_negated": True
            }

        # Determine decision based on calibrated thresholds
        if best_score >= config.CONCEPT_FULL_MATCH_THRESHOLD:
            status = "Covered"
            covered = True
            reason = f"Concept clearly addressed (matched '{best_variant}' with {best_score:.2f} similarity)."
        elif best_score >= config.CONCEPT_PARTIAL_MATCH_THRESHOLD:
            status = "Partially Covered"
            covered = False
            reason = f"Concept partially addressed ({best_score:.2f} similarity). Needs elaboration."
        else:
            status = "Missing"
            covered = False
            reason = f"Concept not sufficiently covered (max similarity: {best_score:.2f})."

        return {
            "concept": concept,
            "covered": covered,
            "status": status,
            "similarity_score": round(best_score, 4),
            "matched_evidence": best_evidence,
            "reason": reason,
            "is_negated": False
        }

    @classmethod
    def evaluate_all_concepts(
        cls,
        rubric_items: List[Dict[str, Any]],
        student_answer: str
    ) -> List[Dict[str, Any]]:
        """Evaluates every concept in the rubric against the student answer."""
        results = []
        for item in rubric_items:
            concept_name = item["concept"]
            res = cls.evaluate_concept(concept_name, student_answer)
            results.append(res)
        return results
