"""
catalogue_cleaner.py
────────────────────
Cleans the raw product catalogue for the recommendation system.

Usage:
    from Phase1.cleaners.catalogue_cleaner import clean_products_from_file
    df = clean_products_from_file("amanda_products.xlsx")
"""

from __future__ import annotations
import html
import logging
import re
import unicodedata
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


################# FIELD MAP ##################################3

FIELD_MAP: dict[str, str] = {
    "Handle":                                                                                        "handle",
    "Title":                                                                                         "title",
    "Type":                                                                                          "type",
    "Tags":                                                                                          "tags",
    "Metafield: custom.ciqual_name [single_line_text_field]":                                        "ciqual_name",
    "Metafield: custom.origin_country [single_line_text_field]":                                     "origin_country",
    "Metafield: custom.labels [list.single_line_text_field]":                                        "labels",
    "Metafield: custom.short_description [multi_line_text_field]":                                   "short_description",
    "Metafield: custom.consumption_text [multi_line_text_field]":                                    "consumption_text",
    "Metafield: custom.nutritional_benefits [multi_line_text_field]":                                "nutritional_benefits",
    "Metafield: custom.allergens [list.single_line_text_field]":                                     "allergens",
    "Metafield: custom.energy_kcal_100g [number_decimal]":                                           "energy_kcal_per_100g",
    "Metafield: custom.proteins_100g [number_decimal]":                                              "proteins_per_100g",
    "Metafield: custom.carbohydrates_100g [number_decimal]":                                         "carbohydrates_per_100g",
    "Metafield: custom.sugars_100g [number_decimal]":                                                "sugars_per_100g",
    "Metafield: custom.fat_100g [number_decimal]":                                                   "fat_per_100g",
    "Metafield: custom.fiber_100g [number_decimal]":                                                 "fiber_per_100g",
    "Metafield: custom.salt_100g [number_decimal]":                                                  "salt_per_100g",
    "Metafield: custom.co2_kg_per_kg [number_decimal]":                                              "co2_kg_per_kg",
    "Metafield: custom.environmental_score_mpt [number_decimal]":                                    "env_score_mpt",
    "Metafield: agribalyse.code_saison_0_hors_saison_1_de_saison_2_mix_de_consommation_ [single_line_text_field]": "seasonality",
    "Variant Price":                                                                                  "price",
    "Metafield: ciqual.alim_grp_nom_fr [single_line_text_field]":                                    "ciqual_group",
    "Metafield: ciqual.alim_ssgrp_nom_fr [single_line_text_field]":                                  "ciqual_subgroup",
    "Metafield: custom.ciqual_code [single_line_text_field]":                                        "ciqual_code",
    "Metafield: custom.ciqual_match_confidence [number_decimal]":                                    "ciqual_confidence",
    # CIQUAL micronutrient metafields
    "Metafield: ciqual.vitamine_c_mg_100_g [single_line_text_field]":                               "vitamin_c_mg_per_100g",
    "Metafield: ciqual.potassium_mg_100_g [single_line_text_field]":                                "potassium_mg_per_100g",
    "Metafield: ciqual.vitamine_b9_ou_folates_totaux_g_100_g [single_line_text_field]":             "folate_ug_per_100g",
    "Metafield: ciqual.beta_carotene_g_100_g [single_line_text_field]":                             "beta_carotene_ug_per_100g",
    "Metafield: ciqual.magnesium_mg_100_g [single_line_text_field]":                                "magnesium_mg_per_100g",
    "Metafield: ciqual.fer_mg_100_g [single_line_text_field]":                                      "iron_mg_per_100g",
}

# ── field buckets ─────────────────────────────────────────────────────────────

HTML_FIELDS = {"short_description", "consumption_text", "nutritional_benefits"}
TEXT_FIELDS = {"title", "type", "tags", "ciqual_name", "origin_country",
               "allergens", "ciqual_group", "ciqual_subgroup", "ciqual_code"}

# ── lookup tables ─────────────────────────────────────────────────────────────

SEASONALITY_MAP = {
    "0": "out_of_season", "0.0": "out_of_season",
    "1": "in_season",     "1.0": "in_season",
    "2": "mixed",         "2.0": "mixed",
}

SUBGROUP_TO_ROLE: dict[str, str] = {
    "fruits":                               "fruit",
    "algues":                               "vegetable",
    "pommes de terre et autres tubercules": "carb",
    "epices":                               "other",
    "legumes":                              "vegetable",
    "viandes":                              "protein",
    "poissons":                             "protein",
    "oeufs":                                "protein",
    "legumineuses":                         "protein",
    "cereales et derives":                  "carb",
    "pains et viennoiseries":               "carb",
    "laits":                                "dairy",
    "fromages":                             "dairy",
    "yaourts":                              "dairy",
    "huiles et graisses":                   "fat",
    "beurres":                              "fat",
}

TYPE_TO_ROLE: dict[str, str] = {
    "agrumes":           "fruit",
    "bananes & avocats": "fruit",
    "fruits exotiques":  "fruit",
    "fruits a noyau":    "fruit",
    "melons":            "fruit",
    "pommes & poires":   "fruit",
    "tomates":           "vegetable",
    "legumes":           "vegetable",
    "legumes exotiques": "vegetable",
    "epicerie exotique": "other",
}

ROLE_TO_OCCASIONS: dict[str, list[str]] = {
    "fruit":     ["breakfast", "dessert", "snack"],
    "vegetable": ["lunch", "dinner"],
    "carb":      ["breakfast", "lunch", "dinner"],
    "protein":   ["lunch", "dinner"],
    "dairy":     ["breakfast", "snack"],
    "fat":       ["lunch", "dinner"],
    "other":     ["lunch", "dinner"],
}

# manual overrides for specific types
TYPE_OCCASION_OVERRIDE: dict[str, list[str]] = {
    "melons": ["breakfast", "dessert", "snack"],
}

# ── type normalisation → must match CATEGORY_BLOCKLIST keys exactly ──────────
_TYPE_NORMALISE: dict[str, str] = {
    "viande":                "viandes",
    "viandes & charcuterie": "viandes",
    "poisson":               "poissons & fruits de mer",
    "poissons":              "poissons & fruits de mer",
    "fruits de mer":         "poissons & fruits de mer",
    "produit laitier":       "produits laitiers",
    "alcool":                "alcools & vins",
    "alcools":               "alcools & vins",
    "vins":                  "alcools & vins",
    "oeuf":                  "oeufs",
}

# ── nutritional value valid ranges ───────────────────────────────────────────
# Values outside these ranges are data errors → set to NaN for median imputation
_NUTRITION_CLAMPS: dict[str, tuple[float, float]] = {
    "energy_kcal_per_100g":   (0.0, 900.0),
    "proteins_per_100g":      (0.0, 100.0),
    "carbohydrates_per_100g": (0.0, 100.0),
    "sugars_per_100g":        (0.0, 100.0),
    "fat_per_100g":           (0.0, 100.0),
    "fiber_per_100g":         (0.0, 100.0),
    "salt_per_100g":          (0.0, 100.0),
}

# ── CIQUAL micronutrient columns ──────────────────────────────────────────────
# Maps cleaned column name → unit conversion factor applied after parsing.
# Folate and beta-carotene are stored in g/100g in CIQUAL → multiply by 1e6 to get µg/100g.
_MICRO_COLUMNS: dict[str, float] = {
    "vitamin_c_mg_per_100g":     1.0,
    "potassium_mg_per_100g":     1.0,
    "folate_ug_per_100g":        1.0,   # CIQUAL stores µg/100g despite _g_100_g suffix
    "beta_carotene_ug_per_100g": 1.0,   # CIQUAL stores µg/100g despite _g_100_g suffix
    "magnesium_mg_per_100g":     1.0,
    "iron_mg_per_100g":          1.0,
}

_LT_RE = re.compile(r"^<\s*")   # strip leading "< " from CIQUAL trace values


def _parse_ciqual_float(val: object) -> float:
    """Parse a CIQUAL cell: '-' or empty → NaN; '< N' → N; comma decimals handled."""
    if val is None:
        return float("nan")
    s = str(val).strip()
    if s in ("-", "", "nan"):
        return float("nan")
    s = _LT_RE.sub("", s)
    s = s.replace(",", ".")   # French decimal separator
    try:
        return float(s)
    except (ValueError, TypeError):
        return float("nan")


# ── helpers ───────────────────────────────────────────────────────────────────

_HTML_TAG   = re.compile(r"<[^>]+>")
_WHITESPACE = re.compile(r"\s+")


def _remove_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    )


def _clean_text(val: object) -> str:
    if val is None or (isinstance(val, float) and str(val) == "nan"):
        return ""
    s = _remove_accents(str(val).strip()).lower()
    return _WHITESPACE.sub(" ", s).strip()


def _clean_html(val: object) -> str:
    if val is None or (isinstance(val, float) and str(val) == "nan"):
        return ""
    s = html.unescape(str(val))
    s = _HTML_TAG.sub(" ", s)
    s = _remove_accents(s).lower()
    return _WHITESPACE.sub(" ", s).strip()


def _parse_labels(val: object) -> tuple[bool, bool]:
    """Return (is_bio, is_no_pesticides) from raw labels cell."""
    s = str(val).lower() if val is not None else ""
    return ("bio" in s, "sans pesticide" in s or "pesticide" in s)


def _assign_meal_role(ciqual_subgroup: str, item_type: str) -> str:
    role = SUBGROUP_TO_ROLE.get(ciqual_subgroup.strip())
    if role:
        return role
    return TYPE_TO_ROLE.get(item_type.strip(), "other")


def _assign_occasions(meal_role: str, item_type: str) -> str:
    """Returns a comma-separated string of occasions."""
    occasions = TYPE_OCCASION_OVERRIDE.get(item_type.strip())
    if not occasions:
        occasions = ROLE_TO_OCCASIONS.get(meal_role, ["lunch", "dinner"])
    return ", ".join(occasions)


def _clamp_nutrition(val: object, lo: float, hi: float) -> float | None:
    try:
        v = float(val)
        return v if lo <= v <= hi else None
    except (ValueError, TypeError):
        return None



# ── main ──────────────────────────────────────────────────────────────────────

def clean_products(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and normalise a raw products DataFrame using FIELD_MAP column mappings."""
    available = {k: v for k, v in FIELD_MAP.items() if k in df.columns}
    missing = set(FIELD_MAP.keys()) - set(available.keys())
    if missing:
        logger.warning("%d source columns not found (skipped): %s", len(missing), sorted(missing))

    clean = df[list(available.keys())].copy().rename(columns=available)

    # drop rows with no handle, deduplicate
    clean = clean[clean["handle"].notna() & (clean["handle"].astype(str).str.strip() != "")]
    clean = clean.drop_duplicates(subset="handle", keep="first")

    # active only
    if "status" in clean.columns:
        clean = clean[clean["status"].str.lower() == "active"].drop(columns=["status"])

    # clean text & html fields
    for col in HTML_FIELDS:
        if col in clean.columns:
            clean[col] = clean[col].apply(_clean_html)
    for col in TEXT_FIELDS:
        if col in clean.columns:
            clean[col] = clean[col].apply(_clean_text)

    # split labels → bio + no_pesticides
    if "labels" in clean.columns:
        clean[["bio", "no_pesticides"]] = pd.DataFrame(
            clean["labels"].apply(_parse_labels).tolist(), index=clean.index
        )
        clean = clean.drop(columns=["labels"])

    # seasonality codes → labels
    if "seasonality" in clean.columns:
        clean["seasonality"] = clean["seasonality"].apply(
            lambda x: SEASONALITY_MAP.get(str(x).strip(), "unknown")
        )

    # meal_role + meal_occasions
    subgroups = clean["ciqual_subgroup"].fillna("") if "ciqual_subgroup" in clean.columns else ""
    types     = clean["type"].fillna("")            if "type"            in clean.columns else ""
    clean["meal_role"]      = [_assign_meal_role(sg, t) for sg, t in zip(subgroups, types)]
    clean["meal_occasions"] = [_assign_occasions(r, t)  for r, t  in zip(clean["meal_role"], types)]

    # drop handle (not needed downstream)
    clean = clean.drop(columns=["handle"], errors="ignore")

    if "allergens" in clean.columns:
        clean["allergens"] = clean["allergens"].fillna("").astype(str).replace("nan", "")

    if "type" in clean.columns:
        clean["type"] = clean["type"].apply(lambda v: _TYPE_NORMALISE.get(str(v).strip(), str(v).strip()))

    for col, (lo, hi) in _NUTRITION_CLAMPS.items():
        if col in clean.columns:
            clean[col] = clean[col].apply(lambda v, lo=lo, hi=hi: _clamp_nutrition(v, lo, hi))

    # ── CIQUAL micronutrient columns ───────────────────────────────────────────
    _micro_missing: dict[str, int] = {}
    _micro_parsed:  dict[str, pd.Series] = {}
    for col, factor in _MICRO_COLUMNS.items():
        if col not in clean.columns:
            logger.warning("Micronutrient column '%s' absent from source — skipping.", col)
            continue
        parsed = clean[col].apply(_parse_ciqual_float)
        if factor != 1.0:
            parsed = parsed * factor
        _micro_missing[col] = int(parsed.isna().sum())
        _micro_parsed[col]  = parsed

    if _micro_missing:
        for col, n in _micro_missing.items():
            logger.info("Micronutrient %s: %d/%d missing (will be median-imputed).", col, n, len(clean))

    for col, parsed in _micro_parsed.items():
        median = parsed.median()
        clean[col] = parsed.fillna(median if not pd.isna(median) else 0.0)

    if "tags" in clean.columns:
        clean["tags"] = clean["tags"].apply(
            lambda v: "" if str(v) in ("nan", "") else re.sub(r"[;|/]", ",", str(v)).strip()
        )

    # final sweep: lowercase + remove accents on ALL remaining string columns
    for col in clean.select_dtypes(include="object").columns:
        clean[col] = clean[col].apply(_clean_text)

    clean = clean.reset_index(drop=True)
    return clean


def clean_products_from_file(path: str) -> pd.DataFrame:
    """Load a raw products Excel file and return the cleaned DataFrame."""
    return clean_products(pd.read_excel(path))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _ROOT = Path(__file__).parent.parent.parent
    clean = clean_products(pd.read_excel(_ROOT / "data" / "raw" / "amanda_products.xlsx"))
    clean.to_excel(_ROOT / "data" / "clean" / "amanda_products_clean.xlsx", index=False)