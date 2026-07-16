"""
LLM-powered flavour pairing matrix, generated once offline per product.

Follows the same pattern as Phase1/constraints/expander.py.

How it works:
  1. Loads the cleaned product catalogue (product_id column must be pre-assigned)
  2. For each product, asks the LLM which catalogue products pair best with it and why
  3. Caches results to data/processed/flavour_pairings.json
  4. Incremental: skips products already in cache unless force=True

Offline run (once, or when catalogue changes):
    python Phase1/build/03_expand.py   # runs as part of the full pipeline
    python Phase1/build/04_pairings.py # pairings only

In pipeline:
    from Phase1.pairings.pairing_filter import load_pairings, get_complements
    pairings = load_pairings("data/processed/flavour_pairings.json")
    complements = get_complements(basket_ids, pairings, catalogue_df, k=5)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

TOP_N_PAIRINGS = 5          # max flavour pairings kept per product
MAX_PAIRING_TOKENS = 600    # LLM response length cap for build_product_pairings()


_PAIRING_PROMPT = """\
You are an expert grocer and flavour specialist.

Given this product: {product_name} ({product_type})

And this catalogue of available products:
{catalogue_list}

Identify the top 5 products from the catalogue that pair best with {product_name}.
Focus on:
  1. Flavour affinity (sweet+sour, fresh+earthy, aromatic+mild, bitter+sweet)
  2. Culinary use (commonly used together in the same dish or meal)

Return ONLY valid JSON. No explanation outside the JSON. Format:
{{
  "pairings": [
    {{
      "product_id": "...",
      "product_name": "...",
      "reason": "one sentence explaining why they pair well, naming the flavour or culinary connection"
    }}
  ]
}}

Return at most 5 pairings. Only include products from the catalogue list above.
"""


def _build_catalogue_list(catalogue_df: pd.DataFrame) -> str:
    """Compact per-line catalogue representation for the LLM prompt."""
    lines = []
    for _, row in catalogue_df.iterrows():
        pid   = str(row.get("product_id", ""))
        title = str(row.get("title", ""))
        ptype = str(row.get("type", ""))
        lines.append(f"{pid}: {title} ({ptype})")
    return "\n".join(lines)


def build_product_pairings(
    product_id: str,
    product_name: str,
    product_type: str,
    catalogue_list: str,
    valid_ids: set[str],
    client,
    model: str = "llama-3.3-70b-versatile",
    max_retries: int = 3,
) -> list[dict]:
    """
    Ask the LLM for the top 5 flavour pairings for one product.

    Args:
        product_id   : product_id string of the product being analyzed
        product_name : human-readable title
        product_type : product type / category
        catalogue_list : compact string listing all catalogue products
        valid_ids    : set of all product_id strings in the catalogue
        client       : openai.OpenAI() instance (Groq, Mistral, Ollama, etc.)
        model        : model name for the chosen provider
        max_retries  : retry on transient errors

    Returns:
        Validated list of up to 5 {product_id, product_name, reason} dicts.
    """
    prompt = _PAIRING_PROMPT.format(
        product_name=product_name,
        product_type=product_type,
        catalogue_list=catalogue_list,
    )

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                max_tokens=MAX_PAIRING_TOKENS,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.choices[0].message.content.strip()

            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]

            parsed = json.loads(raw)
            pairings = [
                p for p in parsed.get("pairings", [])
                if p.get("product_id") in valid_ids
                and p.get("product_id") != product_id
                and str(p.get("reason", "")).strip()
            ]
            return pairings[:TOP_N_PAIRINGS]

        except (json.JSONDecodeError, KeyError) as e:
            print(f"    Parse error on attempt {attempt + 1}: {e}")
            if attempt == max_retries - 1:
                return []
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"    API error, retrying in {wait}s: {e}")
                time.sleep(wait)
            else:
                print(f"    Failed after {max_retries} attempts: {e}")
                return []

    return []


def build_all_pairings(
    catalogue_df: pd.DataFrame,
    client,
    cache_path: str = "data/processed/flavour_pairings.json",
    model: str = "llama-3.3-70b-versatile",
    force: bool = False,
) -> dict[str, dict]:
    """
    Build and cache flavour pairings for all products in the catalogue.
    Incremental: products already in the cache are skipped unless force=True.

    catalogue_df must have a 'product_id' column (as added by the baseline loaders).
    Returns {product_id: {"product_name": str, "pairings": [...]}}
    """
    cache_file = Path(cache_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, dict] = {}
    if cache_file.exists() and not force:
        with open(cache_file, encoding="utf-8") as f:
            existing = json.load(f)
        print(f"  Loaded {len(existing)} cached entries from {cache_path}")

    results        = dict(existing)
    valid_ids      = set(catalogue_df["product_id"].astype(str))
    catalogue_list = _build_catalogue_list(catalogue_df)

    to_process = [
        row for _, row in catalogue_df.iterrows()
        if force or str(row.get("product_id", "")) not in existing
    ]

    if not to_process:
        print("  All products already cached — nothing to do.")
        return results

    print(f"  Building pairings for {len(to_process)}/{len(catalogue_df)} products...")
    for i, row in enumerate(to_process):
        pid   = str(row.get("product_id", f"P{i:04d}"))
        name  = str(row.get("title", pid))
        ptype = str(row.get("type", ""))
        print(f"  [{i+1}/{len(to_process)}] {name}...", end=" ", flush=True)

        pairings = build_product_pairings(
            pid, name, ptype, catalogue_list, valid_ids, client, model=model
        )
        results[pid] = {"product_name": name, "pairings": pairings}
        print(f"+{len(pairings)} pairings")

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n  Saved -> {cache_path}")

    return results
