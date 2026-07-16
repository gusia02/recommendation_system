"""
Phase 2, Step 1 — build FAISS indices.

Reads:
  data/clean/amanda_products_clean.xlsx
  data/processed/enriched_products_534.json

Writes:
  data/processed/faiss_struct_534.index
  data/processed/faiss_text_534.index
  data/processed/index_product_ids_534.json

Requires:
  conda install -c conda-forge faiss-cpu   (sentence-transformers already installed)

Run from project root:
  python Phase2/build/01_build_index.py
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(ROOT))

from Phase2.retrieval.index_builder import build_index

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

CATALOGUE = ROOT / "data" / "clean"     / "amanda_products_clean.xlsx"
ENRICHED  = ROOT / "data" / "processed" / "enriched_products_534.json"
OUT_DIR   = ROOT / "data" / "processed"


def _size_str(path: Path) -> str:
    """Return human-readable file size, or 'not found' if the file is absent."""
    try:
        kb = path.stat().st_size / 1024
        return f"{kb:.1f} KB" if kb < 1024 else f"{kb / 1024:.2f} MB"
    except FileNotFoundError:
        return "not found"


def main() -> None:
    t0 = time.perf_counter()

    s = build_index(
        catalogue_path=str(CATALOGUE),
        enriched_path=str(ENRICHED),
        out_dir=str(OUT_DIR),
    )

    elapsed = time.perf_counter() - t0
    pct = s["n_enriched"] / s["n_products"] * 100 if s["n_products"] else 0

    print(f"\n{'=' * 56}")
    print("  PHASE 2 — FAISS INDEX BUILD COMPLETE")
    print(f"{'=' * 56}")
    print(f"  Products indexed  : {s['n_products']}")
    print(f"  Struct dim        : {s['struct_dim']}")
    print(f"  Text dim          : {s['text_dim']}")
    print(f"  Enriched texts    : {s['n_enriched']}  ({pct:.0f}%)")
    print(f"  Fallback texts    : {s['n_fallback']}")
    print(f"  Time              : {elapsed:.1f}s")
    print(f"{'=' * 56}")
    print("  Output files:")
    for name in ("faiss_struct_534.index", "faiss_text_534.index", "index_product_ids_534.json"):
        p = OUT_DIR / name
        print(f"    {name:<32}  {_size_str(p)}")
    print(f"{'=' * 56}")


if __name__ == "__main__":
    main()
