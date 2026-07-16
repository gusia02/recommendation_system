"""
build/04_pairings.py — Step 4
Build the offline flavour pairing matrix → data/processed/flavour_pairings_534.json.
Incremental: skips products already in cache. Use --force to reprocess all.

Run from project root:
    $env:OPENAI_API_KEY = "sk-..."
    python Phase1/build/04_pairings.py
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from openai import OpenAI
import pandas as pd
from Phase1.pairings.pairing_builder import build_all_pairings

CATALOGUE_PATH = ROOT / "data" / "clean" / "amanda_products_clean.xlsx"
PAIRINGS_CACHE = ROOT / "data" / "processed" / "flavour_pairings_534.json"

api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    raise EnvironmentError("Set OPENAI_API_KEY before running.")

client = OpenAI(api_key=api_key)

catalogue_df = pd.read_excel(CATALOGUE_PATH)
catalogue_df.insert(0, "product_id", [f"P{i+1:04d}" for i in range(len(catalogue_df))])
print(f"Loaded {len(catalogue_df)} products from catalogue.")

force = "--force" in sys.argv
build_all_pairings(
    catalogue_df, client,
    cache_path=str(PAIRINGS_CACHE),
    model="gpt-4o-mini",
    force=force,
)
