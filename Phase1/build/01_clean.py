"""
build/01_clean.py — Step 1
Clean raw xlsx files and save to data/clean/.

Run from project root:
    python Phase1/build/01_clean.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from Phase1.cleaners.catalogue_cleaner import clean_products
from Phase1.cleaners.user_cleaner import clean_users

RAW   = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
CLEAN.mkdir(parents=True, exist_ok=True)

print("Cleaning products...")
products = clean_products(pd.read_excel(RAW / "amanda_products.xlsx"))
products.to_excel(CLEAN / "amanda_products_clean.xlsx", index=False)
print(f"  {len(products)} products -> data/clean/amanda_products_clean.xlsx")

MICRO_COLS = [
    "vitamin_c_mg_per_100g", "potassium_mg_per_100g", "folate_ug_per_100g",
    "beta_carotene_ug_per_100g", "magnesium_mg_per_100g", "iron_mg_per_100g",
]
present = [c for c in MICRO_COLS if c in products.columns]
if present:
    print("\nFirst 3 rows of new micronutrient columns:")
    print(products[present].head(3).to_string())
else:
    print("  [INFO] No micronutrient columns found in output.")

print("Cleaning users...")
users = clean_users(pd.read_excel(RAW / "amanda_user_profiles.xlsx"))
users.to_excel(CLEAN / "amanda_users_clean.xlsx", index=False)
print(f"  {len(users)} users -> data/clean/amanda_users_clean.xlsx")
