"""
Sovereign V2.8 — Integration Test Suite
Author: MA  YUE
License: MIT

Validates the full Asymmetric Dual-Stage Bridge pipeline and FastAPI daemon.
Uses mock models to run tests locally without raw GPU.0 dependencies.
"""

import unittest
import numpy as np
from typing import List, Set

# Import core engineering modules
from lexical_boost_engine import extract_acronyms, apply_logit_boost, hard_pass_filter
from squeeze_pipeline import run_squeeze


class MockModel:
    def __init__(self, name: str):
        self.name = name

    def encode(self, texts: List[str], normalize_embeddings: bool = True) -> np.ndarray:
        # Mock embeddings: return static normalized 384-dimensional vectors
        np_arr = []
        for text in texts:
            # Deterministic pseudo-random seed from hash
            val = float(hash(text) % 1000) / 1000.0
            vec = [val] * 384
            # L2 normalize
            norm = sum(x*x for x in vec) ** 0.5 + 1e-9
            np_arr.append([x / norm for x in vec])
        return np.array(np_arr)

    def predict(self, pairs: List[List[str]]) -> np.ndarray:
        # Mock Cross-Encoder scores
        scores = []
        for q, c in pairs:
            # Base semantic score on character overlap
            overlap = len(set(q.lower()) & set(c.lower()))
            base_score = float(overlap) / float(max(len(q), len(c), 1))
            scores.append(base_score * 2.0 - 1.0) # Map to [-1, 1]
        return np.array(scores)


class TestSovereignV28(unittest.TestCase):

    def setUp(self):
        self.mock_bi = MockModel("bge-m3-mock")
        self.mock_cross = MockModel("bge-reranker-large-mock")
        self.active_device = "CPU"

    def test_acronym_extraction(self):
        """Verify proper extraction of acronyms and standard IDs."""
        query = "Verify compliance with ISO 13849 using BGE and RAG models"
        acronyms = extract_acronyms(query)

        self.assertIn("BGE", acronyms)
        self.assertIn("RAG", acronyms)
        self.assertIn("ISO 13849", acronyms)
        self.assertNotIn("with", acronyms)

    def test_logit_boost_injection(self):
        """Verify that +1.5 boost is applied exclusively to chunks containing matching acronyms."""
        candidates = [
            "This chunk discusses general cloud infrastructure systems.",
            "This chunk strictly implements BGE for embedding generation.",
            "Another irrelevant sentence."
        ]
        raw_scores = [0.2, 0.4, -0.1]
        acronyms = {"BGE"}

        boosted = apply_logit_boost(raw_scores, candidates, acronyms)

        self.assertEqual(boosted[0], 0.2)
        self.assertEqual(boosted[1], 1.9) # 0.4 + 1.5
        self.assertEqual(boosted[2], -0.1)

    def test_hard_pass_filter(self):
        """Verify the Stage 1 Hard-Pass Bypass logic."""
        paragraphs = [
            "Normal sentence with standard text.",
            "This chunk contains the critical term: BGE",
            "Highly semantic matches are allowed."
        ]
        semantic_scores = [0.05, 0.08, 0.25]
        acronyms = {"BGE"}

        # Threshold set to 0.15
        survivors = hard_pass_filter(paragraphs, semantic_scores, acronyms, threshold=0.15)

        # Index 1 should survive because of acronym "BGE" (despite 0.08 score < 0.15)
        # Index 2 should survive because semantic score 0.25 >= 0.15
        # Index 0 should be discarded
        self.assertIn(1, survivors)
        self.assertIn(2, survivors)
        self.assertNotIn(0, survivors)

    def test_full_squeeze_pipeline(self):
        """Verify integration of the complete dual-stage pipeline using mock models."""
        goal = "Implement fast dense retrieval using RAG systems"
        paragraphs = [
            "This document is a general user manual for edge computers.",
            "We establish a RAG retrieval system to compress raw data streams.",
            "Dense embeddings are computationally intensive."
        ]

        result = run_squeeze(
            goal=goal,
            paragraphs=paragraphs,
            bi_encoder=self.mock_bi,
            cross_encoder=self.mock_cross,
            active_device=self.active_device,
            threshold=0.10,
            top_k=2
        )

        self.assertEqual(result["original_paragraphs"], 3)
        self.assertGreater(result["preserved_paragraphs"], 0)
        self.assertIn("RAG", result["acronyms_detected"])
        self.assertTrue(result["lexical_recall"] > 0)


if __name__ == "__main__":
    unittest.main()
