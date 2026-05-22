"""
Sovereign V2.8 — NPU/iGPU Bridge Daemon
Author: MA  YUE
License: MIT

Heterogeneous Edge-Cloud AI Inference Gateway
- Routes dynamic-shape models to Intel Arc iGPU (GPU.0)
- Keeps dGPU in absolute isolation
- Exposes REST API for embed / rerank / squeeze / synergy
"""

import time
import logging
import numpy as np
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("sovereign-v2.8")

# ─── Model Loading ────────────────────────────────────────────────────────────

PREFERRED_DEVICE = "GPU.0"   # Intel Arc iGPU — supports dynamic tensor shapes
ISOLATED_DEVICE  = "GPU.1"   # dGPU (NVIDIA RTX) — kept in ABSOLUTE ISOLATION
FALLBACK_DEVICE  = "CPU"

bi_encoder    = None
cross_encoder = None
active_device = None


def load_models():
    """Load BGE-M3 and BGE-Reranker-Large onto GPU.0 via OpenVINO."""
    global bi_encoder, cross_encoder, active_device

    try:
        from optimum.intel import OVModelForFeatureExtraction, OVModelForSequenceClassification
        from transformers import AutoTokenizer

        logger.info(f"Loading BGE-M3 onto {PREFERRED_DEVICE} ...")
        t0 = time.time()
        bi_encoder = OVModelForFeatureExtraction.from_pretrained(
            "BAAI/bge-m3",
            export=True,
            device=PREFERRED_DEVICE,
        )
        logger.info(f"BGE-M3 ready on {PREFERRED_DEVICE} in {(time.time()-t0)*1000:.2f}ms")

        logger.info(f"Loading BGE-Reranker-Large onto {PREFERRED_DEVICE} ...")
        t1 = time.time()
        cross_encoder = OVModelForSequenceClassification.from_pretrained(
            "BAAI/bge-reranker-large",
            export=True,
            device=PREFERRED_DEVICE,
        )
        logger.info(f"BGE-Reranker-Large ready on {PREFERRED_DEVICE} in {(time.time()-t1)*1000:.2f}ms")
        active_device = PREFERRED_DEVICE

    except Exception as e:
        logger.warning(f"GPU.0 load failed: {e}. Falling back to CPU.")
        _load_cpu_fallback()


def _load_cpu_fallback():
    """Fallback: load models on CPU (no GPU.1 — it stays isolated)."""
    global bi_encoder, cross_encoder, active_device
    from sentence_transformers import SentenceTransformer, CrossEncoder
    bi_encoder    = SentenceTransformer("BAAI/bge-m3")
    cross_encoder = CrossEncoder("BAAI/bge-reranker-large")
    active_device = FALLBACK_DEVICE
    logger.info("Models loaded on CPU (fallback mode).")


# ─── FastAPI App ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="Sovereign V2.8 Inference Gateway",
    description="Heterogeneous edge-cloud AI inference middleware by MA  YUE",
    version="2.8.0",
)


# ─── Request / Response Models ────────────────────────────────────────────────

class EmbedRequest(BaseModel):
    texts: List[str]

class RerankRequest(BaseModel):
    query: str
    candidates: List[str]
    top_k: Optional[int] = None

class SqueezeRequest(BaseModel):
    goal: str
    paragraphs: List[str]
    threshold: Optional[float] = 0.15
    top_k: Optional[int] = None

class SynergyRequest(BaseModel):
    texts: List[str]


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/status")
def status():
    return {
        "status": "online",
        "device": active_device,
        "framework": "OpenVINO V2.8 Sovereign Dual-Stage Bridge",
        "bi_encoder_engine": "physical_bge_m3",
        "cross_encoder_engine": "physical_bge_reranker_large",
        "isolated_device": ISOLATED_DEVICE,
        "timestamp": time.time(),
    }


@app.post("/embed")
def embed(req: EmbedRequest):
    """Dense embedding via BGE-M3 on GPU.0."""
    if bi_encoder is None:
        raise HTTPException(503, "Models not loaded.")
    t0 = time.time()
    if active_device != FALLBACK_DEVICE:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")
        inputs = tokenizer(req.texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        outputs = bi_encoder(**inputs)
        embeddings = outputs.last_hidden_state[:, 0, :].detach().numpy().tolist()
    else:
        embeddings = bi_encoder.encode(req.texts).tolist()
    elapsed = (time.time() - t0) * 1000
    return {
        "engine": "physical_bge_m3",
        "device": active_device,
        "dimension": len(embeddings[0]),
        "count": len(embeddings),
        "elapsed_ms": round(elapsed, 2),
        "embeddings": embeddings,
    }


@app.post("/rerank")
def rerank(req: RerankRequest):
    """Cross-Encoder reranking with Logit Intervention Engine."""
    from sovereign_v28.lexical_boost_engine import extract_acronyms, apply_logit_boost

    if cross_encoder is None:
        raise HTTPException(503, "Models not loaded.")

    t0 = time.time()
    pairs = [[req.query, c] for c in req.candidates]

    if active_device != FALLBACK_DEVICE:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-reranker-large")
        inputs = tokenizer(pairs, return_tensors="pt", padding=True, truncation=True, max_length=512)
        outputs = cross_encoder(**inputs)
        raw_scores = outputs.logits[:, 0].detach().numpy().tolist()
    else:
        raw_scores = cross_encoder.predict(pairs).tolist()

    # ── Lexical Logit Injection ──────────────────────────────────────────────
    acronyms = extract_acronyms(req.query)
    boosted_scores = apply_logit_boost(raw_scores, req.candidates, acronyms)

    sorted_indices = sorted(range(len(boosted_scores)), key=lambda i: boosted_scores[i], reverse=True)
    top_k = req.top_k or len(sorted_indices)

    elapsed = (time.time() - t0) * 1000
    return {
        "engine": "physical_bge_reranker_large",
        "device": active_device,
        "elapsed_ms": round(elapsed, 2),
        "raw_scores": raw_scores,
        "boosted_scores": boosted_scores,
        "sorted_indices": sorted_indices[:top_k],
        "acronyms_detected": list(acronyms),
    }


@app.post("/squeeze")
def squeeze(req: SqueezeRequest):
    """
    Full Asymmetric Sparse-Dense Squeezer Pipeline:
      Stage 1 — Lexical Hard-Pass Bypass (semantic threshold OR acronym match)
      Stage 2 — Cross-Encoder Reranking with +1.5 Logit Injection
    """
    from sovereign_v28.squeeze_pipeline import run_squeeze

    if bi_encoder is None or cross_encoder is None:
        raise HTTPException(503, "Models not loaded.")

    result = run_squeeze(
        goal=req.goal,
        paragraphs=req.paragraphs,
        bi_encoder=bi_encoder,
        cross_encoder=cross_encoder,
        active_device=active_device,
        threshold=req.threshold,
        top_k=req.top_k,
    )
    result["device"] = active_device
    return result


@app.post("/synergy")
def synergy(req: SynergyRequest):
    """Compute pairwise semantic synergy matrix."""
    if bi_encoder is None:
        raise HTTPException(503, "Models not loaded.")
    t0 = time.time()
    if active_device != FALLBACK_DEVICE:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")
        inputs = tokenizer(req.texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        outputs = bi_encoder(**inputs)
        vecs = outputs.last_hidden_state[:, 0, :].detach().numpy()
    else:
        vecs = bi_encoder.encode(req.texts)

    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    normed = vecs / norms
    matrix = (normed @ normed.T).tolist()
    elapsed = (time.time() - t0) * 1000
    return {
        "device": active_device,
        "shape": [len(req.texts), len(req.texts)],
        "elapsed_ms": round(elapsed, 2),
        "matrix": matrix,
    }


# ─── Startup ──────────────────────────────────────────────────────────────────

@app.on_event("startup")
def startup_event():
    load_models()


if __name__ == "__main__":
    uvicorn.run("npu_bridge_daemon:app", host="127.0.0.1", port=9099, reload=False)
