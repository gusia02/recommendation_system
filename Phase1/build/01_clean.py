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

RAW_PRODUCTS = RAW / "amanda_catalogue_correct_subset.xlsx"

TOP_N_DISPLAY = 3  # number of top products shown per nutrient in the stats printout

print("Cleaning products...")
products = clean_products(pd.read_excel(RAW_PRODUCTS))
products.to_excel(CLEAN / "amanda_products_clean.xlsx", index=False)
print(f"  {len(products)} products -> data/clean/amanda_products_clean.xlsx")

BASKET_NUTRIENTS = [
    "vitamin_c_mg_per_100g",
    "potassium_mg_per_100g",
    "folate_ug_per_100g",
    "beta_carotene_ug_per_100g",
    "fiber_per_100g",
]

UNIT = {
    "vitamin_c_mg_per_100g":     "mg",
    "potassium_mg_per_100g":     "mg",
    "folate_ug_per_100g":        "ug",
    "beta_carotene_ug_per_100g": "ug",
    "fiber_per_100g":            "g",
}

print("\n-- Basket coverage nutrients --")
for col in BASKET_NUTRIENTS:
    if col not in products.columns:
        print(f"  {col}: MISSING from cleaned output")
        continue
    s = pd.to_numeric(products[col], errors="coerce")
    non_nan = int(s.notna().sum())
    print(
        f"\n  {col} ({UNIT[col]}/100g)"
        f"\n    count={non_nan}/{len(products)}"
        f"  mean={s.mean():.2f}"
        f"  median={s.median():.2f}"
        f"  min={s.min():.2f}"
        f"  max={s.max():.2f}"
    )
    if "title" in products.columns:
        top3 = (
            products[["title", col]]
            .assign(_v=pd.to_numeric(products[col], errors="coerce"))
            .nlargest(TOP_N_DISPLAY, "_v")[["title", col]]
        )
        print("    Top 3:")
        for _, row in top3.iterrows():
            print(f"      {row['title']:<45}  {row[col]:.2f}")

print("\n-- End nutrient stats --")

print("\nCleaning users...")
users = clean_users(pd.read_excel(RAW / "amanda_user_profiles_expanded.xlsx"))
users.to_excel(CLEAN / "amanda_users_clean.xlsx", index=False)
print(f"  {len(users)} users -> data/clean/amanda_users_clean.xlsx")
