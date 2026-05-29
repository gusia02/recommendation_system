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
print(f"  {len(products)} products → data/clean/amanda_products_clean.xlsx")

print("Cleaning users...")
users = clean_users(pd.read_excel(RAW / "amanda_user_profiles.xlsx"))
users.to_excel(CLEAN / "amanda_users_clean.xlsx", index=False)
print(f"  {len(users)} users → data/clean/amanda_users_clean.xlsx")
