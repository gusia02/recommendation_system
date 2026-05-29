"""
build/04_index.py — Step 4
Encode all products and save vectors to data/processed/.

Steps:
  1. Load amanda_products_clean.xlsx
  2. Build struct_vecs (11-dim) — impute NaN, invert CO2, min-max scale
  3. Build text_vecs (384-dim) — from enriched text or raw text_repr
  4. Save to data/processed/

Run from project root:
    python Phase1/build/04_index.py

Requires:
    pip install sentence-transformers pandas numpy openpyxl
"""

import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from Phase1.encoders.item_encoder import (
    load_products, product_struct_vec, product_text_repr,
    load_enriched_products, STRUCT_AXES
)

PRODUCTS_PATH = ROOT / "data" / "clean" / "amanda_products_clean.xlsx"
ENRICHED_PATH = ROOT / "data" / "processed" / "enriched_products.json"
OUTPUT_DIR    = ROOT / "data" / "processed"
MODEL_NAME    = "paraphrase-multilingual-MiniLM-L12-v2"


def build_index():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading products...")
    df = load_products(PRODUCTS_PATH)

    print("\nBuilding structured vectors...")
    raw = np.stack([product_struct_vec(row) for _, row in df.iterrows()])

    nan_counts = np.isnan(raw).sum(axis=0)
    for axis, n in zip(STRUCT_AXES, nan_counts):
        if n > 0:
            print(f"  NaN in '{axis}': {n}/{len(df)} → imputing with median")

    medians = np.nanmedian(raw, axis=0)
    for c in range(raw.shape[1]):
        raw[np.isnan(raw[:, c]), c] = medians[c]

    # Lower CO2 = better, so invert before scaling
    co2_idx = STRUCT_AXES.index("co2_kg_per_kg")
    raw[:, co2_idx] = raw[:, co2_idx].max() - raw[:, co2_idx]

    mn  = raw.min(axis=0)
    mx  = raw.max(axis=0)
    den = np.where(mx - mn == 0, 1, mx - mn)
    struct_vecs = (raw - mn) / den

    print(f"  Struct vecs shape: {struct_vecs.shape}")

    # Save scaling params — needed to scale user vec at request time
    np.save(OUTPUT_DIR / "struct_scale_min.npy", mn)
    np.save(OUTPUT_DIR / "struct_scale_max.npy", mx)
    np.save(OUTPUT_DIR / "product_struct_vecs.npy", struct_vecs)
    print(f"  Saved → data/processed/product_struct_vecs.npy")

    print("\nBuilding text vectors...")
    try:
        enriched = load_enriched_products(ENRICHED_PATH)
        texts = [
            enriched.get(str(row.get("title", "")), product_text_repr(row))
            for _, row in df.iterrows()
        ]
        print(f"  Using enriched text for {sum(1 for t in texts if t)} products")
    except FileNotFoundError:
        print("  No enriched text found — using raw text_repr")
        print("  (run Phase1/build/02_enrich.py for better quality)")
        texts = [product_text_repr(row) for _, row in df.iterrows()]

    from sentence_transformers import SentenceTransformer
    print(f"  Loading encoder: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    text_vecs = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    np.save(OUTPUT_DIR / "product_text_vecs.npy", text_vecs)
    print(f"  Text vecs shape: {text_vecs.shape}")
    print(f"  Saved → data/processed/product_text_vecs.npy")

    titles = df["title"].tolist()
    with open(OUTPUT_DIR / "product_ids.json", "w", encoding="utf-8") as f:
        json.dump({"ids": titles, "titles": titles}, f, ensure_ascii=False, indent=2)
    print(f"  Saved → data/processed/product_ids.json")

    print(f"\nIndex built. {len(df)} products encoded.")
    print(f"  struct_vecs : {struct_vecs.shape}")
    print(f"  text_vecs   : {text_vecs.shape}")


if __name__ == "__main__":
    build_index()
