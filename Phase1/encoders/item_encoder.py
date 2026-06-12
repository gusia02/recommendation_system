"""
Two vectors per product:

  struct_vec  (17-dim, scaled [0,1])
    7 nutritional axes:    energy, proteins, carbs, sugars, fat, fiber, salt
    4 quality axes:        co2_kg_per_kg (inverted), env_score_mpt, is_bio, is_local
    6 micronutrient axes:  vitamin_c (mg), potassium (mg), folate (µg),
                           beta_carotene (µg), magnesium (mg), iron (mg)

  text_vec  (384-dim, dense)
    Built from: title, type, tags, short_description, nutritional_benefits,
                consumption_text, allergens, seasonality, meal_role, meal_occasions
    Optionally enriched by LLM before encoding (see enrich_product_text())
"""

import json
import logging
import time
import numpy as np
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)


# ORDER must match user_encoder.py
NUTRITION_AXES = [
    "energy_kcal_per_100g",
    "proteins_per_100g",
    "carbohydrates_per_100g",
    "sugars_per_100g",
    "fat_per_100g",
    "fiber_per_100g",
    "salt_per_100g",
]

QUALITY_AXES = [
    "co2_kg_per_kg",  # inverted in build_index.py: lower CO2 = higher score
    "env_score_mpt",  # higher = more environmentally friendly
    "is_bio",         # 1.0 if bio=True, else 0.0
    "is_local",       # 1.0 if is_local=True, else 0.0
]

MICRONUTRIENT_AXES = [
    "vitamin_c_mg_per_100g",      # mg/100g
    "potassium_mg_per_100g",      # mg/100g
    "folate_ug_per_100g",         # µg/100g  (raw CIQUAL g/100g × 1e6)
    "beta_carotene_ug_per_100g",  # µg/100g  (raw CIQUAL g/100g × 1e6)
    "magnesium_mg_per_100g",      # mg/100g
    "iron_mg_per_100g",           # mg/100g
]

STRUCT_AXES = NUTRITION_AXES + QUALITY_AXES + MICRONUTRIENT_AXES  # 17-dim total


def _safe_float(val, default: float = np.nan) -> float:
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def product_struct_vec(row: pd.Series) -> np.ndarray:
    """
    Extract the 17-dim structured vector from a product row.
    Returns raw float32 — NaNs imputed with dataset medians in build_index.py.
    CO2 is stored raw here and inverted during scaling in build_index.py.
    """
    vec = [_safe_float(row.get(axis)) for axis in NUTRITION_AXES]
    vec.append(_safe_float(row.get("co2_kg_per_kg")))
    vec.append(_safe_float(row.get("env_score_mpt")))
    vec.append(1.0 if str(row.get("bio", "")).lower() in ("true", "1", "yes") else 0.0)
    vec.append(_safe_float(row.get("is_local", 0.0), default=0.0))
    for axis in MICRONUTRIENT_AXES:
        vec.append(_safe_float(row.get(axis)))
    return np.array(vec, dtype=np.float32)


def product_text_repr(row: pd.Series) -> str:
    """
    Build a rich text string from all available product fields.
    This is the input to the LLM enrichment step, or directly to the
    dense encoder if you skip enrichment.
    """
    parts = []

    for field, label in [
        ("title",                None),
        ("type",                 "Catégorie"),
        ("tags",                 "Tags"),
        ("allergens",            "Allergènes"),
        ("seasonality",          "Saisonnalité"),
        ("meal_role",            "Rôle"),
        ("meal_occasions",       "Occasions"),
        ("short_description",    None),
        ("nutritional_benefits", None),
        ("consumption_text",     None),
    ]:
        val = str(row.get(field, ""))
        if val and val not in ("nan", "[]", ""):
            parts.append(f"{label}: {val}" if label else val)

    if str(row.get("bio", "")).lower() in ("true", "1"):
        parts.append("Certifié Bio")
    if str(row.get("is_local", "")).lower() in ("true", "1", "1.0"):
        parts.append("Produit local")
    if str(row.get("no_pesticides", "")).lower() in ("true", "1"):
        parts.append("Sans pesticides")

    nutri = []
    for axis in NUTRITION_AXES:
        val = row.get(axis, None)
        try:
            nutri.append(f"{axis.replace('_per_100g','').replace('_',' ')}={float(val):.1f}")
        except (ValueError, TypeError):
            pass
    if nutri:
        parts.append("Nutrition/100g: " + ", ".join(nutri))

    return ". ".join(parts)


_ENRICHMENT_PROMPT = """You are a food data assistant. Given a product description, write a concise structured summary in English (4-6 sentences) covering:
- What the product is and its key sensory characteristics (taste, texture, aroma)
- Nutritional profile: state explicitly if high or low in protein, carbs, sugar, fat, fiber
- Suitable diets: vegan, vegetarian, halal, gluten-free, low-sugar, high-fiber, etc.
- Typical use cases (snack, cooking, smoothie, dessert, breakfast, etc.)
- Quality signals: organic (bio), local, seasonal, environmental footprint if available

Be factual. Do not invent. Write only the summary, no preamble.

Product:
{raw_text}
"""


def enrich_product_text(
    raw_text: str,
    client,
    model: str = "llama-3.3-70b-versatile",
    max_retries: int = 3,
) -> str:
    """
    Call LLM once per product to generate an embedding-friendly summary.
    client must be an openai.OpenAI() instance (works with Groq, Mistral, Ollama, etc.).
    """
    prompt = _ENRICHMENT_PROMPT.format(raw_text=raw_text)
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                logger.warning("LLM failed — using raw text: %s", e)
                return raw_text


def load_enriched_products(path: str) -> dict[str, str]:
    """Load the JSON file of LLM-enriched product texts keyed by product title."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Run scripts/enrich_products.py first. Not found: {path}")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_products(path: str) -> pd.DataFrame:
    """Load and return the cleaned products Excel file, dropping rows without a title."""
    df = pd.read_excel(path).dropna(subset=["title"]).reset_index(drop=True)
    logger.info("Loaded %d products from %s.", len(df), path)
    return df
