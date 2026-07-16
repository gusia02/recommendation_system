"""
Build FAISS indices over the cleaned product catalogue.

Two indices are written to data/processed/:
  faiss_struct_534.index     — IndexFlatL2, 17-dim structured vectors
  faiss_text_534.index       — IndexFlatIP, 384-dim L2-normalised text vectors
  index_product_ids_534.json — ordered list of product_ids matching index row order

Usage
-----
from Phase2.retrieval.index_builder import build_index

summary = build_index(
    catalogue_path="data/clean/amanda_products_clean.xlsx",
    enriched_path="data/processed/enriched_products_534.json",
    out_dir="data/processed",
)
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from Phase1.encoders.item_encoder import STRUCT_AXES, product_struct_vec, product_text_repr

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_index(
    catalogue_path: str,
    enriched_path: str,
    out_dir: str,
    model_name: str = _DEFAULT_MODEL,
) -> dict:
    """Build struct and text FAISS indices, save them, and return a summary dict."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Catalogue ─────────────────────────────────────────────────────────────
    df = pd.read_excel(catalogue_path)
    if "product_id" not in df.columns:
        df.insert(0, "product_id", [f"P{i + 1:04d}" for i in range(len(df))])
    df = df.reset_index(drop=True)
    n = len(df)
    logger.info("Loaded %d products from %s.", n, os.path.basename(catalogue_path))

    # ── Enriched text lookup (case-insensitive, stripped) ─────────────────────
    enriched_lookup: dict[str, str] = {}
    ep = Path(enriched_path)
    if ep.exists():
        with open(ep, encoding="utf-8") as fh:
            enriched_lookup = {k.strip().lower(): v for k, v in json.load(fh).items()}
        logger.info("Loaded %d enriched product texts.", len(enriched_lookup))
    else:
        logger.warning("enriched_products_534.json not found — text fallback for all products.")

    # ── Structured vectors ────────────────────────────────────────────────────
    logger.info("Building structured vectors (%d-dim)...", len(STRUCT_AXES))
    raw = np.stack([product_struct_vec(row) for _, row in df.iterrows()])  # (n, 17)

    nan_counts = np.isnan(raw).sum(axis=0)
    for axis, nc in zip(STRUCT_AXES, nan_counts):
        if nc > 0:
            logger.info("  NaN in '%s': %d/%d → imputing with column median.", axis, nc, n)

    medians = np.nanmedian(raw, axis=0)
    for c in range(raw.shape[1]):
        mask = np.isnan(raw[:, c])
        if mask.any():
            raw[mask, c] = medians[c] if not np.isnan(medians[c]) else 0.0

    struct_vecs = raw.astype(np.float32)
    struct_dim = struct_vecs.shape[1]
    logger.info("Struct vectors: shape=%s.", struct_vecs.shape)

    # ── Text vectors ─────────────────────────────────────────────────────────
    texts: list[str] = []
    n_enriched = 0
    n_fallback = 0
    for _, row in df.iterrows():
        key = str(row.get("title", "")).strip().lower()
        if key in enriched_lookup:
            texts.append(enriched_lookup[key])
            n_enriched += 1
        else:
            texts.append(product_text_repr(row))
            n_fallback += 1
    logger.info("Text source: %d enriched, %d fallback (text_repr).", n_enriched, n_fallback)

    logger.info("Loading encoder: %s", model_name)
    encoder = SentenceTransformer(model_name)
    text_vecs = encoder.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,   # L2-normalise for IndexFlatIP = cosine similarity
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    text_dim = text_vecs.shape[1]
    logger.info("Text vectors: shape=%s (L2-normalised).", text_vecs.shape)

    # ── FAISS indices ─────────────────────────────────────────────────────────
    index_struct = faiss.IndexFlatL2(struct_dim)
    index_struct.add(struct_vecs)

    index_text = faiss.IndexFlatIP(text_dim)
    index_text.add(text_vecs)

    # ── Save ──────────────────────────────────────────────────────────────────
    struct_path = out / "faiss_struct_534.index"
    text_path   = out / "faiss_text_534.index"
    ids_path    = out / "index_product_ids_534.json"

    faiss.write_index(index_struct, str(struct_path))
    faiss.write_index(index_text,   str(text_path))

    with open(ids_path, "w", encoding="utf-8") as fh:
        json.dump(df["product_id"].astype(str).tolist(), fh, ensure_ascii=False, indent=2)

    logger.info(
        "Saved: %s (%d vectors), %s (%d vectors), %s.",
        struct_path.name, index_struct.ntotal,
        text_path.name,   index_text.ntotal,
        ids_path.name,
    )

    return {
        "n_products": n,
        "struct_dim": struct_dim,
        "text_dim":   text_dim,
        "n_enriched": n_enriched,
        "n_fallback": n_fallback,
    }
