"""
Text Preprocessing Module
Implements negation-preserving text normalization, contraction expansion,
tokenization, and sentence segmenting.
"""

import re
from typing import List, Dict, Set, Optional

import config

CONTRACTIONS = {
    "can't": "cannot",
    "won't": "will not",
    "n't": " not",
    "'re": " are",
    "'s": " is",
    "'d": " would",
    "'ll": " will",
    "'t": " not",
    "'ve": " have",
    "'m": " am"
}

STANDARD_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "because", "as", "what",
    "which", "this", "that", "these", "those", "then", "just", "so", "than",
    "such", "both", "through", "about", "for", "is", "of", "while", "during",
    "to", "from", "in", "out", "on", "off", "over", "under", "again", "further",
    "then", "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "each", "few", "more", "most", "other", "some", "it", "its", "at", "by", "with"
}

# Ensure NEGATION_WORDS are NEVER stripped as stopwords
SAFE_STOPWORDS = STANDARD_STOPWORDS - config.NEGATION_WORDS

OCR_CONFUSABLES = {
    r"\bAl\b": "AI",
    r"\bcl\b": "ci",
    r"\b1D\b": "ID",
}

class TextPreprocessor:
    """Preprocesses text for NLP evaluation while strictly preserving semantic negations."""

    @classmethod
    def normalize_ocr_confusables(cls, text: str) -> str:
        """Fixes common OCR character confusions like 'Al' for 'AI'."""
        cleaned = text
        for pat, repl in OCR_CONFUSABLES.items():
            cleaned = re.sub(pat, repl, cleaned)
        return cleaned

    @staticmethod
    def expand_contractions(text: str) -> str:
        """Expands common English contractions."""
        lower_text = text
        for contraction, expansion in CONTRACTIONS.items():
            pattern = re.compile(re.escape(contraction), re.IGNORECASE)
            lower_text = pattern.sub(expansion, lower_text)
        return lower_text

    @classmethod
    def clean_whitespace(cls, text: str) -> str:
        """Collapses multiple spaces, tabs, and newlines."""
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def split_into_sentences(cls, text: str) -> List[str]:
        """
        Splits text into clauses and sentences based on punctuation and conjunctions.
        Useful for granular rubric concept matching.
        """
        if not text:
            return []
        # Split on period, semicolon, exclamation, question mark, or newlines
        raw_parts = re.split(r"[.;!?\n]+", text)
        sentences = [cls.clean_whitespace(p) for p in raw_parts if cls.clean_whitespace(p)]
        return sentences if sentences else [text.strip()]

    @classmethod
    def tokenize(cls, text: str) -> List[str]:
        """Tokenizes text into alphanumeric tokens."""
        clean = cls.expand_contractions(text).lower()
        tokens = re.findall(r"\b[a-z0-9_-]+\b", clean)
        return tokens

    @classmethod
    def remove_stopwords_safe(cls, text: str, preserve_negations: bool = True) -> str:
        """
        Removes filler stopwords while strictly keeping negation words 
        to reduce the vocabulary size we are removing the common repeataed words
        ('not', 'never', 'cannot', 'without') to preserve polarity.
        """
        tokens = cls.tokenize(text)
        stopwords_to_use = SAFE_STOPWORDS if preserve_negations else STANDARD_STOPWORDS
        filtered = [t for t in tokens if t not in stopwords_to_use]
        return " ".join(filtered)

    @classmethod
    def detect_negation(cls, text: str) -> bool:
        """
        Detects if a sentence or clause contains an explicit negation word.
        """
        tokens = set(cls.tokenize(text))
        return bool(tokens & config.NEGATION_WORDS)

    @classmethod
    def normalize_concept_string(cls, concept: str) -> List[str]:
        """
        Splits concept string containing slash alternatives into distinct synonym targets.
        E.g. 'Artificial Intelligence / AI' -> ['Artificial Intelligence', 'AI']
        'unseen / new inputs' -> ['unseen inputs', 'new inputs']
        """
        parts = [p.strip() for p in concept.split("/") if p.strip()]
        if not parts:
            return [concept]

        # If simple slash like 'Artificial Intelligence / AI'
        if len(parts) == 2 and (" " not in parts[1] or " " not in parts[0]):
            return [parts[0], parts[1], concept.replace("/", " ")]

        return parts + [concept.replace("/", " ")]
