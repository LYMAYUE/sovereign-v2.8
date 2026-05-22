"""
Sovereign V2.8 — Lexical Acronym Boost Engine
Author: MA  YUE
License: MIT

Implements the Asymmetric Sparse-Dense Logit Intervention mechanism:
- Extracts uppercase acronyms and standard identifiers from query
- Hard-pass bypass: forces matched chunks through semantic threshold
- Logit injection: +1.5 confidence boost at Cross-Encoder scoring stage
"""

import re
from typing import List, Set

# Boost magnitude injected into Cross-Encoder logit scores
LOGIT_BOOST = 1.5

# Minimum character length for a token to qualify as an acronym
MIN_ACRONYM_LEN = 3

# Regex for standard identifiers (e.g. ISO-13849, GB/T-33000, IEC-61508)
STANDARD_ID_PATTERN = re.compile(
    r'\b(?:ISO|IEC|IEEE|ANSI|NIST|GB/T|DIN|BS|AS/NZS|CSA)\s*[-/]?\s*\d[\d\-\.]*\b',
    re.IGNORECASE
)


def extract_acronyms(query: str) -> Set[str]:
    """
    Extract lexical keys from a query string.

    Rules:
      1. All-uppercase tokens with length >= MIN_ACRONYM_LEN
         (e.g. "BGE", "BERT", "RAG")
      2. Standard identifiers matching STANDARD_ID_PATTERN
         (e.g. "ISO 13849", "IEC-61508")

    Args:
        query: Input query or goal string.

    Returns:
        Set of extracted lexical key strings.
    """
    tokens = query.split()

    # Rule 1: pure uppercase acronyms
    acronyms: Set[str] = {
        tok.strip(".,;:()[]\"'")
        for tok in tokens
        if tok.strip(".,;:()[]\"'").isupper()
        and len(tok.strip(".,;:()[]\"'")) >= MIN_ACRONYM_LEN
    }

    # Rule 2: standard identifiers
    for match in STANDARD_ID_PATTERN.finditer(query):
        acronyms.add(match.group().strip())

    return acronyms


def hard_pass_filter(
    paragraphs: List[str],
    semantic_scores: List[float],
    acronyms: Set[str],
    threshold: float = 0.15,
) -> List[int]:
    """
    Stage 1 — Lexical Hard-Pass Bypass.

    A paragraph passes to Stage 2 if EITHER:
      (a) its semantic similarity score >= threshold, OR
      (b) it contains at least one detected acronym/standard ID

    Args:
        paragraphs:      List of candidate text chunks.
        semantic_scores: Bi-encoder similarity scores for each chunk.
        acronyms:        Lexical keys extracted from the query.
        threshold:       Semantic score threshold for standard pass.

    Returns:
        List of indices that survive Stage 1 filtering.
    """
    survivors = []
    for i, (para, score) in enumerate(zip(paragraphs, semantic_scores)):
        passes_semantic = score >= threshold
        passes_lexical  = any(a in para for a in acronyms)
        if passes_semantic or passes_lexical:
            survivors.append(i)
    return survivors


def apply_logit_boost(
    raw_scores: List[float],
    candidates: List[str],
    acronyms: Set[str],
) -> List[float]:
    """
    Stage 2 — Cross-Encoder Logit Injection.

    For each candidate chunk containing a matched acronym,
    inject +LOGIT_BOOST into its raw Cross-Encoder score:

        S'(c_j, G) = S(c_j, G) + 1.5 * I(∃ a ∈ A, a ⊆ c_j)

    Args:
        raw_scores: Raw Cross-Encoder output logits.
        candidates: Candidate text chunks.
        acronyms:   Lexical keys extracted from the query.

    Returns:
        List of boosted scores (same length as raw_scores).
    """
    boosted = []
    for score, chunk in zip(raw_scores, candidates):
        if any(a in chunk for a in acronyms):
            boosted.append(score + LOGIT_BOOST)
        else:
            boosted.append(score)
    return boosted


def compute_lexical_recall(
    preserved_chunks: List[str],
    acronyms: Set[str],
) -> float:
    """
    Compute recall rate of domain-critical acronyms in preserved output.

    Args:
        preserved_chunks: Final chunks retained after full squeeze pipeline.
        acronyms:         Target lexical keys to measure.

    Returns:
        Recall rate in [0.0, 1.0]. 1.0 = all acronyms present.
    """
    if not acronyms:
        return 1.0
    combined = " ".join(preserved_chunks)
    found = sum(1 for a in acronyms if a in combined)
    return round(found / len(acronyms), 4)
