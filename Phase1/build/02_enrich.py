"""
build/02_enrich.py — Step 2
Call LLM once per product to produce embedding-friendly text,
then cache to data/processed/enriched_products_534.json.

Why enrich?
  product_text_repr() concatenates raw fields (title, type, allergens, etc.).
  The LLM rewrites this into a clean, consistent summary describing sensory
  characteristics, nutritional profile, suitable diets, and use cases.
  Dense encoders produce significantly better vectors from consistent natural
  language than from raw structured field dumps.

Cache key: product title (must match what build_index.py looks up).
Incremental: products already in the cache are skipped unless --force.

Run from project root:
    $env:OPENAI_API_KEY = "sk-..."
    python Phase1/build/02_enrich.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

import pandas as pd

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from Phase1.encoders.item_encoder import load_products, product_text_repr, enrich_product_text

PRODUCTS_PATH = ROOT / "data" / "clean" / "amanda_products_clean.xlsx"
CACHE_PATH    = ROOT / "data" / "processed" / "enriched_products_534.json"

CHECKPOINT_INTERVAL = 10   # save cache to disk every N enriched products
TITLE_PREVIEW_LEN   = 50   # chars of product title shown in progress line
TEXT_PREVIEW_LEN    = 300  # chars of raw/enriched text shown in the sample printout


def enrich_all_products(
    products_df: pd.DataFrame,
    client,
    cache_path: str = CACHE_PATH,
    model: str = "claude-haiku-4-5-20251001",
    force: bool = False,
) -> dict[str, str]:
    """
    Enrich all products and persist to cache.
    Incremental: skips products already cached unless force=True.
    Cache key: product title (matches the lookup in build_index.py).
    Returns {title: enriched_text}.
    """
    cache_file = Path(cache_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, str] = {}
    if cache_file.exists() and not force:
        with open(cache_file, encoding="utf-8") as f:
            existing = json.load(f)
        print(f"  Loaded {len(existing)} cached enrichments from {cache_path}")

    results = dict(existing)
    to_process = [
        row for _, row in products_df.iterrows()
        if force or str(row.get("title", "")) not in existing
    ]

    if not to_process:
        print("  All products already enriched — nothing to do.")
        return results

    print(f"  Enriching {len(to_process)} products with {model}...")
    for i, row in enumerate(to_process):
        title    = str(row.get("title", f"product_{i}"))
        raw_text = product_text_repr(row)
        print(f"  [{i+1}/{len(to_process)}] {title[:TITLE_PREVIEW_LEN]}", end=" ... ", flush=True)
        results[title] = enrich_product_text(raw_text, client, model=model)
        print("done")

        # Save every CHECKPOINT_INTERVAL products so a crash doesn't lose work
        if (i + 1) % CHECKPOINT_INTERVAL == 0:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"    (checkpoint saved — {len(results)} total)")

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n  Saved → {cache_path}  ({len(results)} products)")

    return results


def print_sample(enriched: dict[str, str], products_df: pd.DataFrame, n: int = 3) -> None:
    """Print raw vs enriched text for n products."""
    print("\n" + "═" * 70)
    print("SAMPLE — raw product_text_repr() vs LLM enrichment")
    print("═" * 70)
    for _, row in products_df.head(n).iterrows():
        title = str(row.get("title", ""))
        raw   = product_text_repr(row)
        enr   = enriched.get(title, "(not in cache)")
        print(f"\n{'─' * 70}")
        print(f"  Product : {title}")
        print(f"\n  RAW     : {raw[:TEXT_PREVIEW_LEN]}{'...' if len(raw) > TEXT_PREVIEW_LEN else ''}")
        print(f"\n  ENRICHED: {enr[:TEXT_PREVIEW_LEN]}{'...' if len(enr) > TEXT_PREVIEW_LEN else ''}")
    print()


if __name__ == "__main__":
    from openai import OpenAI

    force = "--force" in sys.argv

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("Set OPENAI_API_KEY before running.")

    client = OpenAI(api_key=api_key)

    print("Loading products...")
    products_df = load_products(PRODUCTS_PATH)

    enriched = enrich_all_products(
        products_df, client,
        cache_path=CACHE_PATH,
        model="gpt-4o-mini",
        force=force,
    )
    print_sample(enriched, products_df, n=3)
