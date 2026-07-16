"""
ANSES daily nutritional reference values and basket coverage computation.

Serving size assumption: when no explicit quantity_g is provided for a basket
product, get_serving_size_g() is called.  It first does a partial match on the
product title against SERVING_SIZES_G (longest key wins), then falls back to
CATEGORY_DEFAULTS_G keyed on the product 'type' column, then 150 g.
"""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# ANSES adult daily reference values for nutrients meaningful in a fruit/vegetable catalogue.
DAILY_TARGETS_ADULT: dict[str, dict] = {
    "fiber_per_100g":            {"unit": "g",  "male": 30.0,   "female": 25.0},
    "vitamin_c_mg_per_100g":     {"unit": "mg", "male": 110.0,  "female": 110.0},
    "potassium_mg_per_100g":     {"unit": "mg", "male": 3500.0, "female": 3500.0},
    "folate_ug_per_100g":        {"unit": "µg", "male": 330.0,  "female": 330.0},
    "beta_carotene_ug_per_100g": {"unit": "µg", "male": 4200.0, "female": 4200.0},
    "magnesium_mg_per_100g":     {"unit": "mg", "male": 420.0,  "female": 360.0},
    "iron_mg_per_100g":          {"unit": "mg", "male": 11.0,   "female": 16.0},
}

# Fraction of each daily nutrient target that fruit and vegetables are expected
# to contribute in a balanced mixed diet, based on INCA3 (ANSES, 2017) dietary
# survey data for the French population.
# Source: Etude Individuelle Nationale des Consommations Alimentaires 3 (INCA3),
# ANSES, 2017.
FRUIT_VEG_CONTRIBUTION: dict[str, float] = {
    "vitamin_c_mg_per_100g":     0.95,  # ~95% from fruit/veg
    "beta_carotene_ug_per_100g": 0.95,  # ~95% from fruit/veg
    "potassium_mg_per_100g":     0.60,  # ~60% from fruit/veg
    "folate_ug_per_100g":        0.55,  # ~55% from fruit/veg
    "fiber_per_100g":            0.50,  # ~50% (rest from grains/legumes)
}

# French display names used in the UI.
NUTRIENT_DISPLAY: dict[str, str] = {
    "fiber_per_100g":            "Fibres",
    "vitamin_c_mg_per_100g":     "Vitamine C",
    "potassium_mg_per_100g":     "Potassium",
    "folate_ug_per_100g":        "Folates",
    "beta_carotene_ug_per_100g": "Bêta-carotène",
    "magnesium_mg_per_100g":     "Magnésium",
    "iron_mg_per_100g":          "Fer",
}

# Short keys used in the days_covered dict returned to callers.
NUTRIENT_SHORT: dict[str, str] = {
    "fiber_per_100g":            "fiber",
    "vitamin_c_mg_per_100g":     "vitamin_c",
    "potassium_mg_per_100g":     "potassium",
    "folate_ug_per_100g":        "folate",
    "beta_carotene_ug_per_100g": "beta_carotene",
    "magnesium_mg_per_100g":     "magnesium",
    "iron_mg_per_100g":          "iron",
}

# English display names for the 5 basket-coverage nutrients.
# Used in compute_nutritional_range() covered/missing/per_nutrient keys.
NUTRIENT_DISPLAY_NAMES: dict[str, str] = {
    "vitamin_c_mg_per_100g":      "Vitamin C",
    "beta_carotene_ug_per_100g":  "Beta-carotene",
    "folate_ug_per_100g":         "Folate",
    "potassium_mg_per_100g":      "Potassium",
    "fiber_per_100g":             "Fiber",
}

# Nutrients shown in basket coverage display and used for basket gap-filling.
# Magnesium and iron are excluded: a fruit/veg catalogue cannot realistically
# cover daily targets for these minerals, so displaying near-zero values would
# mislead users into thinking the basket is nutritionally deficient when these
# nutrients are simply not the purpose of a fruit/veg shop.
# Iron and magnesium remain in STRUCT_AXES and goal_weights_cache so they still
# influence item-level recommendations — only removed from basket display/gaps.
BASKET_COVERAGE_NUTRIENTS: list[str] = [
    "fiber_per_100g",
    "vitamin_c_mg_per_100g",
    "potassium_mg_per_100g",
    "folate_ug_per_100g",
    "beta_carotene_ug_per_100g",
]

# Per-product title serving sizes (g per one unit).
# Matched case-insensitively as a substring of the product title.
# _SERVING_SIZES_G_SORTED is sorted longest-key-first so "citron vert" beats "citron".
SERVING_SIZES_G: dict[str, float] = {
    # Multi-word keys first (ensure correct sort)
    "fruit de la passion": 50,
    "citron vert":         60,
    "noix de coco":       100,
    "fruit à pain":       150,
    "patate douce":       150,
    "pomme de terre":     150,
    "chou-fleur":         150,
    # Large fruits — one piece
    "pastèque":   250,
    "pamplemousse": 200,
    "mangue":     200,
    "melon":      200,
    "papaye":     150,
    "ananas":     150,
    "grenade":    150,
    "avocat":     100,
    "pomme":      150,
    "poire":      150,
    "orange":     150,
    "banane":     120,
    "figue":       60,
    "raisin":     100,
    "fraise":     100,
    "framboise":   80,
    "myrtille":    80,
    "cerise":      80,
    "citron":      80,
    "kiwi":        80,
    # Root vegetables and tubers
    "igname":     150,
    "manioc":     150,
    "dachine":    150,
    "carotte":    100,
    "betterave":  100,
    "navet":      100,
    "radis":       80,
    # Leafy greens and brassicas
    "épinard":    100,
    "salade":     100,
    "roquette":    60,
    "brocoli":    150,
    "chou":       150,
    # Bulb vegetables
    "oignon":      80,
    "échalote":    30,
    "ail":         10,
    # Fruiting vegetables
    "tomate":     150,
    "aubergine":  200,
    "courgette":  200,
    "poivron":    150,
    "piment":      10,
    # Spices, aromatics — small amounts
    "gingembre":   20,
    "curcuma":     10,
    "herbe":       20,
    "menthe":      20,
    "basilic":     20,
    "coriandre":   20,
    "persil":      20,
    "thym":        10,
    "romarin":     10,
    # Exotic / special items
    "gombo":      100,
    "arachide":    30,
}

_SERVING_SIZES_G_SORTED = sorted(SERVING_SIZES_G.items(), key=lambda kv: -len(kv[0]))

# Fallback by broad category when no title match is found
CATEGORY_DEFAULTS_G: dict[str, float] = {
    "fruits":      150.0,
    "légumes":     150.0,
    "aromates":     20.0,
    "épices":       10.0,
    "condiments":   15.0,
    "champignons": 100.0,
}
_CATEGORY_DEFAULT_G = 150.0

# Common French male first names — used when sex column is absent.
_MALE_NAME_HINTS = frozenset({
    "marc", "jean", "pierre", "paul", "nicolas", "thomas", "david", "simon",
    "julien", "alexandre", "antoine", "romain", "mathieu", "hugo", "guillaume",
    "kevin", "maxime", "adrien", "baptiste", "clement", "olivier", "xavier",
    "sebastien", "christophe", "patrick", "francois", "yann", "stephane",
})


def _detect_sex(user_row: pd.Series) -> str:
    """Return 'male' or 'female'. Defaults to 'female' (conservative) when unknown."""
    for col in ("sex", "genre", "gender"):
        if col not in user_row.index:
            continue
        val = str(user_row[col] or "").strip().lower()
        if val in ("m", "male", "homme", "masculin", "h"):
            return "male"
        if val in ("f", "female", "femme", "féminin"):
            return "female"

    if "first_name" in user_row.index:
        first = str(user_row["first_name"] or "").strip().lower().split()[0] if str(user_row.get("first_name", "") or "").strip() else ""
        if first in _MALE_NAME_HINTS:
            return "male"

    return "female"


def get_user_daily_targets(user_row: pd.Series) -> dict[str, float]:
    """
    Returns {axis: daily_target_float} personalised for this user.

    Applies adjustments on top of the adult baseline:
      - Pregnancy (grossesse/enceinte keywords in medical_conditions):
          iron → 25 mg, folate → 600 µg
      - Sport / very active (activity_level contains sport/actif/active):
          magnesium × 1.2, iron × 1.2
      - Elderly (age > 65):
          vitamin_c → 120 mg, magnesium × 0.9
    """
    sex = _detect_sex(user_row)
    targets: dict[str, float] = {
        axis: float(vals[sex])
        for axis, vals in DAILY_TARGETS_ADULT.items()
    }

    medical  = str(user_row.get("medical_conditions", "") or "").lower()
    activity = str(user_row.get("activity_level", "") or "").lower()
    age_raw  = user_row.get("age", None)
    try:
        age = float(age_raw) if age_raw is not None and str(age_raw) not in ("nan", "none", "") else None
    except (ValueError, TypeError):
        age = None

    if any(kw in medical for kw in ("grossesse", "enceinte", "pregnant")):
        targets["iron_mg_per_100g"]   = 25.0
        targets["folate_ug_per_100g"] = 600.0

    if any(kw in activity for kw in ("sport", "actif", "active", "très actif", "tres actif")):
        targets["magnesium_mg_per_100g"] = round(targets["magnesium_mg_per_100g"] * ACTIVE_MICRONUTRIENT_BOOST, 2)
        targets["iron_mg_per_100g"]      = round(targets["iron_mg_per_100g"]      * ACTIVE_MICRONUTRIENT_BOOST, 2)

    if age is not None and age > ELDERLY_AGE_THRESHOLD:
        targets["vitamin_c_mg_per_100g"]  = 120.0
        targets["magnesium_mg_per_100g"]  = round(targets["magnesium_mg_per_100g"] * ELDERLY_MAGNESIUM_REDUCTION, 2)

    return {k: round(v, 2) for k, v in targets.items() if k in BASKET_COVERAGE_NUTRIENTS}


def get_basket_daily_targets(user_row: pd.Series) -> dict[str, float]:
    """
    Returns adjusted daily targets representing only the fraction of each
    nutrient that fruit and vegetables are expected to contribute in a
    balanced mixed diet.

    These are lower than the full ANSES daily targets returned by
    get_user_daily_targets(), reflecting the realistic contribution of a
    fruit/veg basket within a complete diet that also includes grains,
    legumes, dairy, and meat.

    Source: Etude Individuelle Nationale des Consommations Alimentaires 3
    (INCA3), ANSES, 2017.

    Returns: {axis: adjusted_target_float}
    """
    full_targets = get_user_daily_targets(user_row)
    return {
        axis: round(full_targets[axis] * FRUIT_VEG_CONTRIBUTION.get(axis, 1.0), 2)
        for axis in full_targets
        if axis in BASKET_COVERAGE_NUTRIENTS
    }


# Dried/concentrated products with unrealistic per-100g values — see is_nutrition_excluded().
NUTRITION_EXCLUDED_FAMILIES: frozenset[str] = frozenset({
    "thym", "laurier", "curcuma", "paprika", "cannelle",
    "muscade", "cardamome", "clou", "girofle", "poivre",
    "piment", "epice", "aromate", "herbe", "safran",
    "vanille", "anis", "carvi", "fenugrec", "cumin",
    "coriandre", "menthe", "basilic", "romarin", "origan",
    "estragon", "aneth", "persil", "ciboulette",
    "soumbala", "netetou",
})

# Known CIQUAL data issue: speciality carrot variants (carotte blanche, noire,
# multicouleur) have beta_carotene = 13200 µg/100g, likely a measurement error.
# Standard carrot is 8285 µg/100g. Cap at 9000 µg/100g for scoring and coverage.
BETA_CAROTENE_CAP: float = 9000.0  # µg/100g

ELDERLY_AGE_THRESHOLD: int = 65
ACTIVE_MICRONUTRIENT_BOOST: float = 1.2   # magnesium/iron multiplier for sport/active users
ELDERLY_MAGNESIUM_REDUCTION: float = 0.9  # magnesium multiplier for users over ELDERLY_AGE_THRESHOLD

COVERAGE_RATING_EXCELLENT: float = 3.0
COVERAGE_RATING_GOOD: float = 1.0
OVERALL_RATING_EXCELLENT: float = 2.0
OVERALL_RATING_GOOD: float = 0.75

GAP_FILL_TARGET_FLOOR: float = 0.9  # fraction of target_days a basket must reach before stopping
MAX_GAP_FILL_ITERATIONS: int = 10


def get_capped_nutrient_value(product_row, axis: str) -> float:
    """Return the nutrient value for scoring, with beta-carotene capped at BETA_CAROTENE_CAP.

    All other values returned as-is.
    """
    val = float(product_row.get(axis, 0.0) or 0.0)
    if axis == "beta_carotene_ug_per_100g":
        val = min(val, BETA_CAROTENE_CAP)
    return val


def is_nutrition_excluded(product_row) -> bool:
    """Return True for products with extreme per-100g values due to tiny serving sizes.

    Dried herbs, spices and condiments score unrealistically high on per-100g
    nutritional axes (e.g. thyme has 37 g fibre/100 g) because they are consumed in
    5–20 g servings, not 150–200 g portions like regular fruit and vegetables.
    These products are excluded from nutritional scoring so their fibre or micronutrient
    density does not dominate recommendations over genuinely nutrient-dense produce.
    They can still appear in results via taste or environmental signals.
    """
    title = str(product_row.get("title", "")).lower()
    return any(fam in title for fam in NUTRITION_EXCLUDED_FAMILIES)


def get_serving_size_g(product_row) -> float:
    """Return serving size in grams for one unit of this product.

    1. Partial match on product title against SERVING_SIZES_G (longest key wins).
    2. Partial match on product 'type' against CATEGORY_DEFAULTS_G.
    3. Fallback: 150 g.
    """
    title = str(product_row.get("title", "") or "").lower().strip()
    for key, grams in _SERVING_SIZES_G_SORTED:
        if key in title:
            return float(grams)

    product_type = str(product_row.get("type", "") or "").lower().strip()
    for key, grams in CATEGORY_DEFAULTS_G.items():
        if key in product_type:
            return float(grams)

    return _CATEGORY_DEFAULT_G


def get_price_per_serving(product_row, catalogue_df: pd.DataFrame) -> float:
    """Price per serving = (price_per_kg / 1000) × serving_size_g.

    price_per_kg comes from the catalogue price column (€/kg).
    Returns 0.0 if the price column is absent or NaN.
    """
    price_col = next(
        (c for c in ("price", "prix", "unit_price", "Price", "Prix", "price_eur")
         if c in catalogue_df.columns),
        None,
    )
    if price_col is None or price_col not in product_row.index:
        return 0.0
    raw = pd.to_numeric(product_row.get(price_col), errors="coerce")
    if pd.isna(raw) or float(raw) <= 0:
        return 0.0
    serving_g = get_serving_size_g(product_row)
    return round((float(raw) / 1000.0) * serving_g, 2)


def compute_basket_coverage(
    basket_products: list[dict],
    catalogue_df: pd.DataFrame,
    user_row: pd.Series,
    quantities: "dict[str, int] | None" = None,
) -> dict:
    """
    Compute how many days this basket covers for each ANSES nutrient target.

    Parameters
    ----------
    basket_products : list of dicts, each must contain at least 'product_id'.
                      Optional 'quantity_g' overrides the default serving size.
    catalogue_df    : products catalogue with nutritional columns (needs product_id + type).
    user_row        : user profile Series for personalised daily targets.

    Returns
    -------
    {
      "days_covered": {"fiber": 2.3, "vitamin_c": 4.1, ...},
      "coverage_summary": [
        {
          "nutrient":      "vitamin_c",
          "display_name":  "Vitamine C",
          "days_covered":  4.1,
          "total_amount":  451.0,
          "daily_target":  110.0,
          "unit":          "mg",
          "rating":        "excellent"
        },
        ...
      ],
      "overall_rating":    "good",
      "strongest_nutrient": "vitamin_c",
      "weakest_nutrient":  "iron",
      "daily_targets":     {"fiber": 25.0, ...},
    }
    """
    if "product_id" not in catalogue_df.columns:
        logger.warning("compute_basket_coverage: catalogue_df missing product_id column")
        return {}

    daily_targets = get_basket_daily_targets(user_row)
    lookup = catalogue_df.set_index("product_id")
    nutrient_totals: dict[str, float] = {axis: 0.0 for axis in daily_targets}

    for product in basket_products:
        pid = str(product.get("product_id", "") or "").strip()
        if not pid:
            continue
        if pid not in lookup.index:
            logger.warning("compute_basket_coverage: product_id %r not found in catalogue", pid)
            continue

        row = lookup.loc[pid]
        qty_units = 1 if quantities is None else int(quantities.get(pid, 1) or 1)
        quantity_g = float(
            product.get("quantity_g") or get_serving_size_g(row)
        ) * qty_units

        for axis in daily_targets:
            if axis not in row.index:
                continue
            val = pd.to_numeric(row[axis], errors="coerce")
            if pd.isna(val):
                continue
            nutrient_totals[axis] += (quantity_g / 100.0) * get_capped_nutrient_value(row, axis)

    days_covered: dict[str, float] = {
        axis: round(nutrient_totals[axis] / daily_targets[axis], 2)
        if daily_targets[axis] > 0 else 0.0
        for axis in daily_targets
    }

    summary: list[dict] = []
    for axis in daily_targets:
        days  = days_covered[axis]
        total = nutrient_totals[axis]
        unit  = DAILY_TARGETS_ADULT[axis]["unit"]
        if days >= COVERAGE_RATING_EXCELLENT:
            rating = "excellent"
        elif days >= COVERAGE_RATING_GOOD:
            rating = "good"
        else:
            rating = "low"

        summary.append({
            "nutrient":     NUTRIENT_SHORT[axis],
            "display_name": NUTRIENT_DISPLAY[axis],
            "days_covered": days,
            "total_amount": round(total, 1),
            "daily_target": daily_targets[axis],
            "unit":         unit,
            "rating":       rating,
        })

    # Sort best → worst for display; preserve original axis order as tiebreak.
    summary.sort(key=lambda x: -x["days_covered"])

    strongest = summary[0]["nutrient"]  if summary else ""
    weakest   = summary[-1]["nutrient"] if summary else ""

    if days_covered:
        avg_days = sum(days_covered.values()) / len(days_covered)
        if avg_days >= OVERALL_RATING_EXCELLENT:
            overall = "excellent"
        elif avg_days >= OVERALL_RATING_GOOD:
            overall = "good"
        else:
            overall = "low"
    else:
        overall = "low"

    return {
        "days_covered":       {NUTRIENT_SHORT[k]: v for k, v in days_covered.items()},
        "coverage_summary":   summary,
        "overall_rating":     overall,
        "strongest_nutrient": strongest,
        "weakest_nutrient":   weakest,
        "daily_targets":      {NUTRIENT_SHORT[k]: v for k, v in daily_targets.items()},
    }


NUTRIENT_REPRESENTATION_THRESHOLD: float = 0.20
"""A nutrient is 'represented' if at least one item provides >= 20% of the
adjusted daily target in one serving (EU 'source of' threshold)."""

NUTRIENT_GOOD_THRESHOLD:  float = 0.20  # ≥20% — "good source"
NUTRIENT_GREAT_THRESHOLD: float = 0.50  # ≥50% — "great source"


def compute_nutritional_range(
    recommendation_items: list[dict],
    products_df: pd.DataFrame,
    user_row: pd.Series,
) -> dict:
    """
    Counts how many of the 5 key nutrients are meaningfully represented.

    A nutrient is represented if at least one item provides >= 20% of the
    adjusted daily target in one serving (EU 'source of' threshold).

    Returns
    -------
    {
      "score":        int,        # 0-5 nutrients covered
      "covered":      list[str],  # short nutrient names covered
      "missing":      list[str],  # short nutrient names missing
      "per_nutrient": {           # max fraction of adjusted target across all items
          "vitamin_c": float, ...
      }
    }
    """
    daily_targets = get_basket_daily_targets(user_row)
    covered: set[str] = set()
    per_nutrient_max: dict[str, float] = {
        NUTRIENT_DISPLAY_NAMES[axis]: 0.0 for axis in BASKET_COVERAGE_NUTRIENTS
    }

    pid_lookup = (
        products_df.set_index("product_id") if "product_id" in products_df.columns
        else None
    )

    for item in recommendation_items:
        pid = str(item.get("product_id", "") or "").strip()
        if not pid or pid_lookup is None or pid not in pid_lookup.index:
            continue
        row = pid_lookup.loc[pid]
        if is_nutrition_excluded(row):
            continue
        serving_g = get_serving_size_g(row)
        for axis in BASKET_COVERAGE_NUTRIENTS:
            val = get_capped_nutrient_value(row, axis)
            if pd.isna(val) or val <= 0:
                continue
            target = daily_targets.get(axis, 0.0)
            if target <= 0:
                continue
            fraction = (serving_g / 100.0) * val / target
            display_name = NUTRIENT_DISPLAY_NAMES[axis]
            per_nutrient_max[display_name] = max(per_nutrient_max[display_name], fraction)
            if fraction >= NUTRIENT_REPRESENTATION_THRESHOLD:
                covered.add(display_name)

    all_display_names = [NUTRIENT_DISPLAY_NAMES[a] for a in BASKET_COVERAGE_NUTRIENTS]
    missing = [d for d in all_display_names if d not in covered]
    return {
        "score":        len(covered),
        "covered":      list(covered),
        "missing":      missing,
        "per_nutrient": {k: round(v, 3) for k, v in per_nutrient_max.items()},
    }


def get_item_nutrient_tiers(
    product_row: pd.Series,
    user_row: pd.Series,
) -> dict:
    """
    Returns which nutrients this product is great in (≥50%) and good in (20-50%)
    relative to the adjusted daily fruit/veg target per serving.

    Returns
    -------
    {
      "great":        list[str],   # display names with fraction >= 50%
      "good":         list[str],   # display names with 20% <= fraction < 50%
      "per_nutrient": dict[str, float],  # raw fraction per display name
    }
    """
    if is_nutrition_excluded(product_row):
        return {"great": [], "good": [], "per_nutrient": {}}

    daily_targets = get_basket_daily_targets(user_row)
    serving_g     = get_serving_size_g(product_row)

    great: list[str] = []
    good:  list[str] = []
    per_nutrient: dict[str, float] = {}

    for nutrient in BASKET_COVERAGE_NUTRIENTS:
        val = get_capped_nutrient_value(product_row, nutrient)
        if pd.isna(val) or val <= 0:
            continue
        target = daily_targets.get(nutrient, 0.0)
        if target <= 0:
            continue
        fraction = (serving_g / 100.0) * val / target
        display  = NUTRIENT_DISPLAY_NAMES[nutrient]
        per_nutrient[display] = round(fraction, 3)
        if fraction >= NUTRIENT_GREAT_THRESHOLD:
            great.append(display)
        elif fraction >= NUTRIENT_GOOD_THRESHOLD:
            good.append(display)

    return {"great": great, "good": good, "per_nutrient": per_nutrient}


def compute_incremental_nutritional_range(
    recommendation_items: list[dict],
    basket_items: list[dict],
    products_df: pd.DataFrame,
    user_row: pd.Series,
) -> dict:
    """
    Computes which nutrients the recommendations ADD that the basket does not cover.

    Returns
    -------
    {
      "basket_score":   int,
      "rec_score":      int,
      "combined_score": int,
      "added_score":    int,
      "basket_covered": list[str],
      "rec_adds":       list[str],
      "still_missing":  list[str],
    }
    """
    basket_range   = compute_nutritional_range(basket_items,  products_df, user_row)
    combined_range = compute_nutritional_range(
        basket_items + recommendation_items, products_df, user_row
    )
    rec_range = compute_nutritional_range(recommendation_items, products_df, user_row)

    basket_covered   = set(basket_range["covered"])
    combined_covered = set(combined_range["covered"])
    rec_adds         = combined_covered - basket_covered
    all_display_names = [NUTRIENT_DISPLAY_NAMES[a] for a in BASKET_COVERAGE_NUTRIENTS]
    still_missing     = set(all_display_names) - combined_covered

    return {
        "basket_score":   basket_range["score"],
        "rec_score":      rec_range["score"],
        "combined_score": combined_range["score"],
        "added_score":    len(rec_adds),
        "basket_covered": list(basket_covered),
        "rec_adds":       list(rec_adds),
        "still_missing":  list(still_missing),
    }


# Product families classified as fruits (matched as a substring of the product title).
FRUIT_FAMILIES: frozenset[str] = frozenset({
    "pomme", "poire", "peche", "nectarine", "abricot",
    "prune", "cerise", "fraise", "framboise", "myrtille",
    "groseille", "mure", "cassis", "figue", "raisin",
    "melon", "pasteque", "ananas", "mangue", "papaye",
    "banane", "kiwi", "citron", "orange", "pamplemousse",
    "mandarine", "clementine", "grenade", "fruit",
    "avocat", "goyave", "litchi", "mangoustan", "carambole",
    "maracuja", "passion", "grenadille", "datte",
    "coco", "anone", "corossol", "sapote", "quetsche",
    "mirabelle", "brugnon", "reineclaude",
})

# Product families classified as vegetables (matched as a substring of the product title).
VEGETABLE_FAMILIES: frozenset[str] = frozenset({
    "tomate", "carotte", "courgette", "aubergine",
    "poivron", "concombre", "salade", "epinard",
    "brocoli", "chou", "haricot", "petit", "pois",
    "artichaut", "asperge", "celeri", "fenouil",
    "poireau", "oignon", "echalote", "ail", "radis",
    "betterave", "navet", "panais", "patate", "manioc",
    "igname", "topinambour", "rutabaga", "salsifi",
    "blette", "oseille", "mache", "roquette", "endive",
    "chichoree", "laitue", "frisee", "radicchio",
    "cresson", "pourpier", "pissenlit", "persil",
    "mais", "courge", "potiron", "butternut",
    "lentille", "pois chiche", "haricot lingot",
})

# Soft nutritional guideline enforced by fill_nutritional_gaps() — not a hard
# dietary constraint, does not override allergies/exclusions/dislikes.
MIN_FRUITS: int = 2
MIN_VEGETABLES: int = 2


def classify_product(product_row) -> str:
    """Return 'fruit', 'vegetable', or 'other' based on the product title."""
    title = str(product_row.get("title", "")).lower()
    if any(f in title for f in FRUIT_FAMILIES):
        return "fruit"
    if any(v in title for v in VEGETABLE_FAMILIES):
        return "vegetable"
    return "other"


def count_fruit_veg(products: list[dict], products_df: pd.DataFrame) -> dict:
    """Count fruits/vegetables/other in a basket. Returns {'fruit': int, 'vegetable': int, 'other': int}."""
    counts = {"fruit": 0, "vegetable": 0, "other": 0}
    for item in products:
        pid = item.get("product_id", "")
        rows = products_df[products_df["product_id"] == pid]
        if len(rows) == 0:
            continue
        counts[classify_product(rows.iloc[0])] += 1
    return counts


_DISLIKED_EMPTY = {"", "none", "aucun", "aucune", "nan", "n/a", "no"}


def is_disliked(product_row, user_row) -> bool:
    """
    Returns True if this product matches any of the user's disliked foods.
    Checks product title against the disliked_foods field (comma-separated)
    in the user profile. Soft check — never overrides hard constraints.
    """
    disliked_val = user_row.get("disliked_foods", "")
    if pd.isna(disliked_val):
        return False
    disliked = str(disliked_val).strip().lower()
    if disliked in _DISLIKED_EMPTY:
        return False
    dislike_words = [
        w.strip() for w in disliked.replace(",", " ").split() if len(w.strip()) > 2
    ]
    title = str(product_row.get("title", "")).lower()
    return any(dw in title for dw in dislike_words)


# High glycaemic index product families to avoid for users with diabetes.
HIGH_GI_FAMILIES: frozenset[str] = frozenset({
    "datte", "raisin sec", "figue seche", "abricot sec",
    "mangue sechee", "banane sechee", "fruit sec",
    "confiture", "sirop", "miel",
})

# Medical-profile keywords that trigger glycaemic-index awareness.
DIABETES_CONDITIONS: frozenset[str] = frozenset({
    "diabete", "diabète", "diabetes", "diabetique",
    "diabétique", "insuline", "glycemie", "glycémie",
})


def has_diabetes(user_row) -> bool:
    """Returns True if the user's medical profile mentions diabetes."""
    medical     = str(user_row.get("medical_conditions", "") or "").lower()
    precautions = str(user_row.get("dietary_precautions", "") or "").lower()
    combined = medical + " " + precautions
    return any(d in combined for d in DIABETES_CONDITIONS)


def is_high_gi(product_row) -> bool:
    """Returns True if the product title matches a known high-GI family (dried fruit, honey, syrup, jam)."""
    title = str(product_row.get("title", "")).lower()
    return any(f in title for f in HIGH_GI_FAMILIES)


def _best_balance_candidates(
    products: list[dict],
    catalogue_df: "pd.DataFrame",
    category: str,
    n_needed: int,
    user_row: "pd.Series",
    sort_key,
) -> list:
    """Return up to n_needed catalogue rows of `category` not already in the basket,
    excluding nutrition-excluded items (herbs/spices), disliked foods, and — for
    diabetic users — high-GI products, ranked by sort_key descending."""
    basket_pids = {p["product_id"] for p in products}
    candidates = []
    for _, row in catalogue_df.iterrows():
        if row["product_id"] in basket_pids:
            continue
        if classify_product(row) != category:
            continue
        if is_nutrition_excluded(row):
            continue
        if is_disliked(row, user_row):
            logger.info("[Basket] Skipping %s — disliked by user", row.get("title", ""))
            continue
        if has_diabetes(user_row) and is_high_gi(row):
            logger.info("[Basket] Skipping %s — high GI, user has diabetes", row.get("title", ""))
            continue
        candidates.append(row)
    candidates.sort(key=sort_key, reverse=True)
    return candidates[:n_needed]


def _balance_fruit_veg(products: list[dict], catalogue_df: "pd.DataFrame", user_row: "pd.Series") -> None:
    """
    Top up the basket in-place so it contains at least MIN_FRUITS fruits and
    MIN_VEGETABLES vegetables. Soft guideline — only draws from catalogue_df,
    so any prior dislike/constraint filtering the caller applied still holds;
    herbs/spices (is_nutrition_excluded), the user's disliked foods, and —
    for diabetic users — high-GI products are never added.
    """
    counts = count_fruit_veg(products, catalogue_df)

    if counts["fruit"] < MIN_FRUITS:
        n_needed = MIN_FRUITS - counts["fruit"]
        logger.info("[Balance] Only %d fruit(s) in basket - adding %d more", counts["fruit"], n_needed)
        for row in _best_balance_candidates(
            products, catalogue_df, "fruit", n_needed, user_row,
            sort_key=lambda r: get_capped_nutrient_value(r, "vitamin_c_mg_per_100g") * get_serving_size_g(r),
        ):
            serving_g = int(get_serving_size_g(row))
            products.append({
                "product_id":           row["product_id"],
                "product_name":         row["title"],
                "quantity_g":           serving_g,
                "quantity_description": f"1 portion ({serving_g}g)",
                "gap_fill":             True,
                "gap_nutrient":         "Balance (fruit)",
            })
            logger.info("[Balance] Added fruit: %s", row["title"])

    if counts["vegetable"] < MIN_VEGETABLES:
        n_needed = MIN_VEGETABLES - counts["vegetable"]
        logger.info("[Balance] Only %d vegetable(s) in basket - adding %d more", counts["vegetable"], n_needed)
        for row in _best_balance_candidates(
            products, catalogue_df, "vegetable", n_needed, user_row,
            sort_key=lambda r: (
                get_capped_nutrient_value(r, "folate_ug_per_100g")
                + get_capped_nutrient_value(r, "potassium_mg_per_100g") / 100
            ) * get_serving_size_g(r),
        ):
            serving_g = int(get_serving_size_g(row))
            products.append({
                "product_id":           row["product_id"],
                "product_name":         row["title"],
                "quantity_g":           serving_g,
                "quantity_description": f"1 portion ({serving_g}g)",
                "gap_fill":             True,
                "gap_nutrient":         "Balance (vegetable)",
            })
            logger.info("[Balance] Added vegetable: %s", row["title"])


def fill_nutritional_gaps(
    products: list[dict],
    catalogue_df: "pd.DataFrame",
    user_row: "pd.Series",
    target_days: float,
    max_products: int = 15,
) -> list[dict]:
    """
    Append products to the basket until every BASKET_COVERAGE_NUTRIENTS axis reaches
    target_days * 0.9, or max_products is reached.

    Products already in the basket (matched by product_id) and nutrition-excluded
    products (dried herbs/spices) are never added.

    After nutrient gaps are filled, tops up the basket to MIN_FRUITS/MIN_VEGETABLES
    (soft balance guideline — see _balance_fruit_veg) — this may push the basket up
    to 2 items past max_products.

    Returns the updated products list (mutated in-place and returned).
    """
    min_days       = target_days * GAP_FILL_TARGET_FLOOR
    max_iterations = MAX_GAP_FILL_ITERATIONS
    basket_targets = get_basket_daily_targets(user_row)

    if not basket_targets or "product_id" not in catalogue_df.columns:
        return products

    # Reverse map: short key → axis column name (for gap lookup)
    _short_to_axis: dict[str, str] = {
        v: k for k, v in NUTRIENT_SHORT.items() if k in BASKET_COVERAGE_NUTRIENTS
    }

    prod_lookup = catalogue_df.set_index("product_id")

    for iteration in range(max_iterations):
        if len(products) >= max_products:
            break

        cov         = compute_basket_coverage(products, catalogue_df, user_row)
        days_short  = cov.get("days_covered", {})
        days_by_axis = {
            _short_to_axis[k]: v
            for k, v in days_short.items()
            if k in _short_to_axis
        }

        gaps = {
            axis: min_days - days_by_axis.get(axis, 0.0)
            for axis in BASKET_COVERAGE_NUTRIENTS
            if days_by_axis.get(axis, 0.0) < min_days
            and basket_targets.get(axis, 0) > 0
        }
        if not gaps:
            break

        worst_axis = max(gaps, key=gaps.get)
        worst_gap  = gaps[worst_axis]

        basket_pids = {str(p.get("product_id", "")) for p in products}

        best_pid          = None
        best_row_data     = None
        best_serving_g    = 0.0
        best_contribution = 0.0

        for pid, row in prod_lookup.iterrows():
            if str(pid) in basket_pids:
                continue
            if is_nutrition_excluded(row):
                continue
            if is_disliked(row, user_row):
                logger.info("[Basket] Skipping %s — disliked by user", row.get("title", ""))
                continue
            if has_diabetes(user_row) and is_high_gi(row):
                logger.info("[Basket] Skipping %s — high GI, user has diabetes", row.get("title", ""))
                continue
            if worst_axis not in row.index:
                continue
            val = get_capped_nutrient_value(row, worst_axis)
            if val <= 0:
                continue
            serving_g    = get_serving_size_g(row)
            contribution = (serving_g / 100.0) * val / basket_targets[worst_axis]
            if contribution > best_contribution:
                best_contribution = contribution
                best_pid          = str(pid)
                best_row_data     = row
                best_serving_g    = serving_g

        if best_row_data is None:
            logger.warning(
                "fill_nutritional_gaps: no suitable product found for %s (iter %d)",
                worst_axis, iteration + 1,
            )
            break

        title = str(best_row_data.get("title", best_pid))
        products.append({
            "product_id":           best_pid,
            "product_name":         title,
            "quantity_g":           int(best_serving_g),
            "quantity_description": f"1 portion ({int(best_serving_g)}g)",
        })
        logger.info(
            "[gap-fill] iter=%d: added '%s' for %s (gap=%.2fd, adds ~%.2fd)",
            iteration + 1, title, worst_axis, worst_gap, best_contribution,
        )

    _balance_fruit_veg(products, catalogue_df, user_row)

    return products


def get_gap_filling_products(
    basket_items: "list[dict]",
    catalogue: "pd.DataFrame",
    user_row: "pd.Series",
    already_selected_pids: "set[str]",
    n_gap: int,
    exclude_pids: "set[str] | None" = None,
) -> list[dict]:
    """
    Return up to n_gap products that fill the weakest unrepresented basket nutrients.

    For each nutrient whose basket fraction is below NUTRIENT_REPRESENTATION_THRESHOLD
    (20%), finds the single best available product ordered from weakest gap first.

    Parameters
    ----------
    basket_items          : [{product_id, quantity_g?}, ...]
    catalogue             : full products DataFrame with "product_id" column
    user_row              : user pd.Series for personalised basket daily targets
    already_selected_pids : product IDs already chosen by the recommender
    n_gap                 : number of gap-filling slots to fill (max)
    exclude_pids          : additional product IDs to exclude

    Returns
    -------
    list of dicts with: product_id, product_name, gap_nutrient (display name),
                        gap_fraction, reason, gap_fill=True
    """
    if n_gap <= 0 or "product_id" not in catalogue.columns:
        return []

    exclude: set[str] = set(already_selected_pids)
    if exclude_pids:
        exclude.update(exclude_pids)

    basket_pids = {
        str(item.get("product_id", ""))
        for item in basket_items
        if item.get("product_id")
    }
    exclude.update(basket_pids)

    daily_targets = get_basket_daily_targets(user_row)
    if not daily_targets:
        return []

    # Step 1 — sum per-nutrient fraction already in basket
    per_fraction: dict[str, float] = {
        NUTRIENT_DISPLAY_NAMES[axis]: 0.0 for axis in BASKET_COVERAGE_NUTRIENTS
    }
    if basket_pids:
        pid_lookup = catalogue.set_index("product_id")
        for item in basket_items:
            pid = str(item.get("product_id", ""))
            if not pid or pid not in pid_lookup.index:
                continue
            row = pid_lookup.loc[pid]
            if is_nutrition_excluded(row):
                continue
            serving_g = float(item.get("quantity_g") or 0) or get_serving_size_g(row)
            for axis in BASKET_COVERAGE_NUTRIENTS:
                target = daily_targets.get(axis, 0.0)
                if target <= 0:
                    continue
                val = get_capped_nutrient_value(row, axis)
                if pd.isna(val) or val <= 0:
                    continue
                per_fraction[NUTRIENT_DISPLAY_NAMES[axis]] += (serving_g / 100.0) * val / target

    # Step 2 — gaps sorted weakest first
    unrepresented = sorted(
        [(d, f) for d, f in per_fraction.items() if f < NUTRIENT_REPRESENTATION_THRESHOLD],
        key=lambda x: x[1],
    )
    if not unrepresented:
        return []

    # Step 3 — best product per gap nutrient
    display_to_axis: dict[str, str] = {v: k for k, v in NUTRIENT_DISPLAY_NAMES.items()}
    results: list[dict] = []
    used_gap_pids: set[str] = set()

    for gap_display, _ in unrepresented:
        if len(results) >= n_gap:
            break
        axis = display_to_axis.get(gap_display)
        if axis is None:
            continue
        target = daily_targets.get(axis, 0.0)
        if target <= 0:
            continue

        best_pid: "str | None" = None
        best_name = ""
        best_fraction = 0.0

        for _, row in catalogue.iterrows():
            pid = str(row.get("product_id", ""))
            if not pid or pid in exclude or pid in used_gap_pids:
                continue
            if is_nutrition_excluded(row):
                continue
            val = get_capped_nutrient_value(row, axis)
            if pd.isna(val) or val <= 0:
                continue
            serving_g = get_serving_size_g(row)
            fraction = (serving_g / 100.0) * val / target
            if fraction > best_fraction:
                best_fraction = fraction
                best_pid = pid
                best_name = str(row.get("title", pid))

        if best_pid is None:
            continue

        used_gap_pids.add(best_pid)
        pct = int(round(best_fraction * 100))
        results.append({
            "product_id":   best_pid,
            "product_name": best_name,
            "gap_nutrient": gap_display,
            "gap_fraction": round(best_fraction, 3),
            "gap_fill":     True,
            "reason": (
                f"Added to fill a gap in your basket: provides {pct}% of your daily "
                f"fruit & vegetable {gap_display} target per serving."
            ),
        })

    return results
