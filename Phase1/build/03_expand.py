"""
build/03_expand.py — Step 3
LLM constraint expansion for all users → data/processed/expanded_constraints.json.
Incremental: skips users already in cache. Use --force to reprocess all.

Run from project root:
    $env:GROQ_API_KEY = "gsk_..."
    python Phase1/build/03_expand.py
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from openai import OpenAI
import pandas as pd
from Phase1.constraints.expander import expand_all_users

USERS_PATH = ROOT / "data" / "clean" / "amanda_users_clean.xlsx"
CACHE_PATH = ROOT / "data" / "processed" / "expanded_constraints.json"

api_key = os.environ.get("GROQ_API_KEY")
if not api_key:
    raise EnvironmentError("Set GROQ_API_KEY before running.")

client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

users_df = pd.read_excel(USERS_PATH)
print(f"Loaded {len(users_df)} users")

force = "--force" in sys.argv
expand_all_users(users_df, client, cache_path=str(CACHE_PATH),
                 model="llama-3.3-70b-versatile", force=force)

# ── Step 2: flavour pairing matrix (runs only if cache absent, or --force) ──
from Phase1.pairings.pairing_builder import build_all_pairings

CATALOGUE_PATH  = ROOT / "data" / "clean" / "amanda_products_clean.xlsx"
PAIRINGS_CACHE  = ROOT / "data" / "processed" / "flavour_pairings.json"

if not PAIRINGS_CACHE.exists() or force:
    print("\nBuilding flavour pairing matrix...")
    import pandas as _pd
    catalogue_df = _pd.read_excel(CATALOGUE_PATH)
    catalogue_df.insert(0, "product_id", [f"P{i+1:04d}" for i in range(len(catalogue_df))])
    build_all_pairings(catalogue_df, client, cache_path=str(PAIRINGS_CACHE),
                       model="llama-3.3-70b-versatile", force=force)
else:
    print(f"\nFlavour pairings already cached at {PAIRINGS_CACHE} — skipping.")
    print("  Use --force to regenerate.")
