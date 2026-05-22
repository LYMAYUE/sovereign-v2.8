"""
Sovereign V2.8 — Asymmetric Sparse-Dense Squeeze Pipeline
Author: MA  YUE
License: MIT

Full two-stage context compression pipeline:
  Stage 1: Lexical Hard-Pass Bypass + Semantic Threshold Filter (Bi-Encoder)
  Stage 2: Cross-Encoder Reranking with Logit Injection (Lexical Boost Engine)

Achieves 100% recall for domain-critical tokens under extreme context compression.
"""

import time
import numpy as np
from typing import List, Optional, Any, Dict

from lexical_boost_engine import (
    extract_acronyms,
    hard_pass_filter,
    apply_logit_boost,
    compute_lexical_recall,
    LOGIT_BOOST,
)

# Default Cross-Encoder threshold for final retention
DEFAULT_CROSS_THRESHOLD = 0.0


def _bi_encode(texts: List[str], bi_encoder: Any, active_device: str) -> np.ndarray:
    """Run BGE-M3 dense embedding on a list of texts."""
    if active_device == "CPU":
        return bi_encoder.encode(texts, normalize_embeddings=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    inputs = tokenizer(texts, return_tensors="pt", padding=True,
                       truncation=True, max_length=512)
    outputs = bi_encoder(**inputs)
    vecs = outputs.last_hidden_state[:, 0, :].detach().numpy()
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    return vecs / norms


def _cross_encode(
    query: str,
    candidates: List[str],
    cross_encoder: Any,
    active_device: str,
) -> List[float]:
    """Run BGE-Reranker-Large cross-encoding."""
    pairs = [[query, c] for c in candidates]
    if active_device == "CPU":
        return cross_encoder.predict(pairs).tolist()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-reranker-large")
    inputs = tokenizer(pairs, return_tensors="pt", padding=True,
                       truncation=True, max_length=512)
    outputs = cross_encoder(**inputs)
    return outputs.logits[:, 0].detach().numpy().tolist()


def run_squeeze(
    goal: str,
    paragraphs: List[str],
    bi_encoder: Any,
    cross_encoder: Any,
    active_device: str,
    threshold: float = 0.15,
    top_k: Optional[int] = None,
    cross_threshold: float = DEFAULT_CROSS_THRESHOLD,
) -> Dict:
    """
    Full Asymmetric Sparse-Dense Squeeze Pipeline.

    Args:
        goal:            Query / retrieval goal string.
        paragraphs:      Raw input chunks (may be 100k+ tokens worth).
        bi_encoder:      Loaded BGE-M3 model instance.
        cross_encoder:   Loaded BGE-Reranker-Large model instance.
        active_device:   "GPU.0" or "CPU".
        threshold:       Stage-1 semantic similarity cutoff.
        top_k:           Max chunks to retain after Stage 2 (None = all passing).
        cross_threshold: Stage-2 Cross-Encoder logit cutoff before boost.

    Returns:
        Dict with preserved chunks, scores, compression metrics, and recall.
    """
    t_start = time.time()

    if not paragraphs:
        return {"preserved": [], "discarded_count": 0,
                "original_paragraphs": 0, "preserved_paragraphs": 0,
                "compression_rate_percent": 0.0, "engine": "two_stage_hybrid"}

    # ── Step 1: Extract lexical keys from goal ───────────────────────────────
    acronyms = extract_acronyms(goal)

    # ── Step 2: Bi-Encoder dense similarity (Stage 1 filter) ─────────────────
    goal_vec = _bi_encode([goal], bi_encoder, active_device)[0]
    para_vecs = _bi_encode(paragraphs, bi_encoder, active_device)
    semantic_scores = (para_vecs @ goal_vec).tolist()

    # ── Step 3: Lexical Hard-Pass Bypass (Stage 1) ────────────────────────────
    surviving_indices = hard_pass_filter(
        paragraphs, semantic_scores, acronyms, threshold
    )

    if not surviving_indices:
        return {
            "preserved": [],
            "discarded_count": len(paragraphs),
            "original_paragraphs": len(paragraphs),
            "preserved_paragraphs": 0,
            "compression_rate_percent": 100.0,
            "engine": "two_stage_hybrid",
            "acronyms_detected": list(acronyms),
        }

    candidates = [paragraphs[i] for i in surviving_indices]

    # ── Step 4: Cross-Encoder Reranking (Stage 2) ─────────────────────────────
    raw_cross_scores = _cross_encode(goal, candidates, cross_encoder, active_device)

    # ── Step 5: Logit Injection ───────────────────────────────────────────────
    boosted_scores = apply_logit_boost(raw_cross_scores, candidates, acronyms)

    # ── Step 6: Final Retention Filter ────────────────────────────────────────
    #   Keep chunk if: boosted_score >= cross_threshold  OR  contains acronym
    retained = []
    for i, (chunk, raw, boosted) in enumerate(zip(candidates, raw_cross_scores, boosted_scores)):
        keeps_by_score   = boosted >= cross_threshold
        keeps_by_lexical = any(a in chunk for a in acronyms)
        if keeps_by_score or keeps_by_lexical:
            retained.append({
                "text": chunk,
                "raw_score": round(raw, 6),
                "boosted_score": round(boosted, 6),
                "lexical_match": keeps_by_lexical,
            })

    # ── Step 7: Sort by boosted score descending ──────────────────────────────
    retained.sort(key=lambda x: x["boosted_score"], reverse=True)
    if top_k:
        retained = retained[:top_k]

    # ── Step 8: Metrics ───────────────────────────────────────────────────────
    preserved_texts = [r["text"] for r in retained]
    recall = compute_lexical_recall(preserved_texts, acronyms)
    original_n  = len(paragraphs)
    preserved_n = len(retained)
    discarded_n = original_n - preserved_n
    compression = round((discarded_n / original_n) * 100, 4) if original_n else 0.0

    elapsed_ms = round((time.time() - t_start) * 1000, 2)

    return {
        "preserved": retained,
        "discarded_count": discarded_n,
        "original_paragraphs": original_n,
        "preserved_paragraphs": preserved_n,
        "compression_rate_percent": compression,
        "lexical_recall": recall,
        "acronyms_detected": list(acronyms),
        "logit_boost_applied": LOGIT_BOOST,
        "elapsed_ms": elapsed_ms,
        "engine": "two_stage_hybrid_physical",
    }
