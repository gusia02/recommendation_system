"""
Per-user goal weight cache for nutritional scoring.

Covers the 4 legacy axes (proteins, fiber, sugars, salt) plus 6 micronutrient
axes introduced in Phase 2 (vitamin C, potassium, folate, beta-carotene,
magnesium, iron).

Usage
-----
from baselines import goal_weights_cache as _gwc

cache = _gwc.load_or_rebuild(cache_path, users_df)
weights = cache.get("user_001") or _gwc.default_weights()
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# ── Default weights for each axis ────────────────────────────────────────────
_DEFAULT: dict[str, float] = {
    # Legacy axes
    "proteins_per_100g":           0.30,
    "fiber_per_100g":              0.40,
    "sugars_per_100g":            -0.15,
    "salt_per_100g":              -0.15,
    # Micronutrient axes (base weight before profile-based overrides)
    "vitamin_c_mg_per_100g":       0.50,
    "potassium_mg_per_100g":       0.50,
    "folate_ug_per_100g":          0.50,
    "beta_carotene_ug_per_100g":   0.50,
    "magnesium_mg_per_100g":       0.50,
    "iron_mg_per_100g":            0.50,
}

# All 10 axes in canonical order
ALL_AXES: list[str] = list(_DEFAULT.keys())

# Human-readable display names
DISPLAY_NAMES: dict[str, str] = {
    "proteins_per_100g":           "Protein",
    "fiber_per_100g":              "Fibre",
    "sugars_per_100g":             "Sugars",
    "salt_per_100g":               "Salt",
    "energy_kcal_per_100g":        "Energy",
    "vitamin_c_mg_per_100g":       "Vitamin C",
    "potassium_mg_per_100g":       "Potassium",
    "folate_ug_per_100g":          "Folate",
    "beta_carotene_ug_per_100g":   "Beta-carotene",
    "magnesium_mg_per_100g":       "Magnesium",
    "iron_mg_per_100g":            "Iron",
}

# Units for each axis (used in reason strings)
UNITS: dict[str, str] = {
    "proteins_per_100g":           "g",
    "fiber_per_100g":              "g",
    "sugars_per_100g":             "g",
    "salt_per_100g":               "g",
    "energy_kcal_per_100g":        "kcal",
    "vitamin_c_mg_per_100g":       "mg",
    "potassium_mg_per_100g":       "mg",
    "folate_ug_per_100g":          "µg",
    "beta_carotene_ug_per_100g":   "µg",
    "magnesium_mg_per_100g":       "mg",
    "iron_mg_per_100g":            "mg",
}

# Friendly goal labels for reason strings (French goal codes → English)
GOAL_LABELS: dict[str, str] = {
    "manger_plus_equilibre":    "balanced nutrition",
    "perdre_du_poids":          "weight management",
    "manger_halal_equilibre":   "balanced diet",
    "gagner_du_temps":          "healthy eating",
    "menus_famille_sains":      "healthy family meals",
    "reduire_sucre":            "low-sugar diet",
    "manger_vegetal":           "plant-based diet",
    "sport_performance":        "sport performance",
    "grossesse_equilibre":      "pregnancy nutrition",
    "budget_serre":             "budget nutrition",
    "menus_famille_halal":      "family health",
    "manger_moins_sale":        "low-sodium diet",
    "repas_rapides_sains":      "healthy eating",
    "prise_muscle":             "muscle building",
    "alimentation_enfant":      "children's nutrition",
    "cholesterol_prudence":     "heart health",
    "casher_equilibre":         "balanced diet",
    "decouvrir_produits":       "nutritional variety",
    "bio_local":                "organic & local nutrition",
    "diabete_type2_prudence":   "blood sugar management",
}


# ── Core computation ──────────────────────────────────────────────────────────

def _profile_text(user_row: pd.Series) -> str:
    """Concatenate all goal/health/diet fields into one lowercase string."""
    fields = [
        "main_goal", "secondary_goals", "diet_type", "medical_conditions",
        "dietary_precautions", "sport_goal", "intolerances",
    ]
    parts = []
    for f in fields:
        v = user_row.get(f, "")
        if pd.notna(v) and str(v).strip():
            parts.append(str(v).lower())
    return " ".join(parts)


def compute_weights_for_user(user_row: pd.Series) -> dict[str, float]:
    """
    Return the full 10-axis weight dict for a single user row.
    Applies legacy axis rules first, then micronutrient axis rules.
    """
    weights: dict[str, float] = dict(_DEFAULT)
    goal = _profile_text(user_row)
    diet_type = str(user_row.get("diet_type", "") or "").lower().strip()

    # ── Legacy axis overrides ─────────────────────────────────────────────────
    if any(k in goal for k in ("protein", "muscle", "strength", "muscl")):
        weights["proteins_per_100g"] = 0.50
    if any(k in goal for k in ("fibre", "fiber", "digest", "gut")):
        weights["fiber_per_100g"] = 0.55
    if any(k in goal for k in ("weight loss", "calorie", "low cal", "minceur", "perdre")):
        weights["fiber_per_100g"] = max(weights["fiber_per_100g"], 0.35)
        weights["energy_kcal_per_100g"] = -0.20
    if any(k in goal for k in ("low sugar", "sugar", "diabet", "sucre")):
        weights["sugars_per_100g"] = -0.30
    if any(k in goal for k in ("low salt", "sodium", "blood pressure", "hypertension", "sale", "salé")):
        weights["salt_per_100g"] = -0.30

    # ── Micronutrient axis rules ──────────────────────────────────────────────
    # Vitamin C: immunity or general health goal
    if any(k in goal for k in ("immun", "health", "sain", "equilibre", "santé", "general")):
        weights["vitamin_c_mg_per_100g"] = 0.80

    # Potassium: cardiovascular or hypertension
    if any(k in goal for k in ("cardio", "hypertension", "blood pressure", "pression", "cholesterol", "coeur", "heart")):
        weights["potassium_mg_per_100g"] = 0.85

    # Folate: pregnancy or general health
    pregnancy = user_row.get("pregnancy", False)
    is_pregnant = (
        pregnancy is True
        or str(pregnancy).lower() in ("true", "1", "yes", "oui")
    )
    if is_pregnant or any(k in goal for k in ("health", "sain", "equilibre", "general", "grossesse")):
        weights["folate_ug_per_100g"] = 0.90

    # Beta-carotene: antioxidant or eye health
    if any(k in goal for k in ("antioxyd", "antioxid", "yeux", "vue", "vision", "oculaire")):
        weights["beta_carotene_ug_per_100g"] = 0.80

    # Magnesium: sport, muscle goal, or high stress
    stress = str(user_row.get("stress_level", "") or "").lower().strip()
    if (any(k in goal for k in ("sport", "muscl", "muscle", "performance", "entrainement", "force", "masse"))
            or stress == "eleve"):
        weights["magnesium_mg_per_100g"] = 0.85

    # Iron: vegan/vegetarian diet or anaemia
    if diet_type in ("vegan", "vegetarien", "végétarien", "végétalien", "vegetarian"):
        weights["iron_mg_per_100g"] = 0.90
    elif any(k in goal for k in ("anémie", "anemie", "anaemia", "anemia")):
        weights["iron_mg_per_100g"] = 0.85

    return weights


# ── Cache build & persistence ─────────────────────────────────────────────────

def _uid_column(users_df: pd.DataFrame) -> str | None:
    """Return the name of the user-ID column in users_df, or None if absent."""
    for c in ("user_id", "id", "ID", "User_id", "userId"):
        if c in users_df.columns:
            return c
    return None


def build_cache(users_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Build the full goal weights cache for every row in users_df."""
    cache: dict[str, dict[str, float]] = {}
    uid_col = _uid_column(users_df)
    for i, (_, row) in enumerate(users_df.iterrows()):
        uid = str(row[uid_col]) if uid_col else str(i)
        cache[uid] = compute_weights_for_user(row)
    return cache


def _is_complete(cache: dict[str, Any]) -> bool:
    """True if at least one entry contains all 10 expected axes."""
    expected = set(ALL_AXES)
    return any(expected.issubset(v.keys()) for v in cache.values())


def load_or_rebuild(cache_path: str, users_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """
    Load the JSON cache from disk.  If it is missing, unreadable, or lacks the
    micronutrient axes, rebuild it from users_df and write it back to disk.
    """
    path = Path(cache_path)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as fh:
                cache = json.load(fh)
            if _is_complete(cache):
                logger.info("Loaded cache from %s (%d users).", path.name, len(cache))
                return cache
            logger.info("Cache at %s is missing micronutrient axes — regenerating.", path.name)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not read cache (%s) — regenerating.", exc)

    logger.info("Building goal weights cache for %d users...", len(users_df))
    cache = build_cache(users_df)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(cache, fh, indent=2, ensure_ascii=False)
        logger.info("Saved goal weights cache to %s.", path.name)
    except OSError as exc:
        logger.warning("Could not save cache: %s", exc)
    return cache


def default_weights() -> dict[str, float]:
    """Return a copy of the default weight dict (used for users without a profile)."""
    return dict(_DEFAULT)


def goal_label(user_row: pd.Series | None) -> str:
    """Return a human-readable goal description for use in reason strings."""
    if user_row is None:
        return "nutritional goals"
    mg = user_row.get("main_goal", "")
    if pd.notna(mg) and str(mg).strip():
        return GOAL_LABELS.get(str(mg).strip(), str(mg).replace("_", " ").strip())
    return "nutritional goals"


_MAXIMISE_GOALS = {
    "sport_performance", "prise_muscle",
    "menus_famille_sains", "menus_famille_halal", "budget_serre",
}
_MINIMISE_GOALS = {
    "perdre_du_poids", "reduire_sucre",
    "diabete_type2_prudence", "cholesterol_prudence",
}


def basket_strategy(user_row: pd.Series | None) -> str:
    """
    Return the basket-filling strategy for this user.

    'maximise' — as many items as possible (sport, muscle, family, budget goals)
    'minimise' — top 3 high-quality items (weight loss, sugar/cholesterol goals)
    'fixed_6'  — target 6 items (default for all other goals)
    """
    if user_row is None:
        return "fixed_6"
    goal = str(user_row.get("main_goal", "")).strip().lower()
    if goal in _MAXIMISE_GOALS:
        return "maximise"
    if goal in _MINIMISE_GOALS:
        return "minimise"
    return "fixed_6"
