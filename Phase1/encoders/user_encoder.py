"""
Two vectors per user on the same axes as item_encoder.py:

  struct_vec  (17-dim, [0,1])
    7 nutritional preference axes   — derived from goal, medical, activity
    4 quality preference axes       — from organic_preference, local_preference,
                                      environmental_importance, animal_welfare_importance
    6 micronutrient preference axes — derived from goal, diet, medical conditions

  text_vec  (384-dim, dense)
    Built from: goals, liked/disliked foods, cuisines, taste, diet, medical,
                activity, events — passed directly to DenseEncoder, no LLM needed
"""

import logging

import numpy as np
import pandas as pd
from Phase1.encoders.item_encoder import NUTRITION_AXES, QUALITY_AXES, MICRONUTRIENT_AXES, STRUCT_AXES

logger = logging.getLogger(__name__)


_IMPORTANCE = {
    "très élevée": 1.0, "très fort": 1.0, "très élevé": 1.0,
    "élevée": 0.8,      "fort": 0.8,      "élevé": 0.8,
    "moyenne": 0.6,     "moyen": 0.6,     "modéré": 0.6,
    "faible": 0.3,      "bas": 0.3,
    "très faible": 0.1, "très bas": 0.1,
    "oui": 0.9,         "non": 0.1,
    "toujours": 1.0,    "souvent": 0.75,  "parfois": 0.5, "jamais": 0.0,
}

def _imp(val: object, default: float = 0.5) -> float:
    return _IMPORTANCE.get(str(val).strip().lower(), default)


def user_struct_vec(row: pd.Series) -> np.ndarray:
    """
    17-dim preference vector on the same axes as product_struct_vec().
    All values in [0,1]. 0.5 = no strong preference.

    These are SOFT signals — they nudge ranking within candidates, never block
    a product category. Hard constraints live in constraint_filter.py.
    """
    goal     = str(row.get("main_goal",          "")).lower()
    sec      = str(row.get("secondary_goals",     "")).lower()
    activity = str(row.get("activity_level",      "")).lower()
    sport_g  = str(row.get("sport_goal",          "")).lower()
    diet     = str(row.get("diet_type",           "")).lower()
    medical  = str(row.get("medical_conditions",  "")).lower()
    prec     = str(row.get("dietary_precautions", "")).lower()

    vec = {k: 0.5 for k in STRUCT_AXES}

    # Energy
    if any(x in goal for x in ["prise_muscle", "sport_performance", "prise de masse"]):
        vec["energy_kcal_per_100g"] = 0.8
    elif any(x in goal for x in ["perte de poids", "perdre du poids", "minceur", "reduire_sucre"]):
        vec["energy_kcal_per_100g"] = 0.2
    elif activity in ["sportif", "actif", "très actif"]:
        vec["energy_kcal_per_100g"] = 0.65

    # Proteins
    if any(x in goal+sport_g for x in ["prise_muscle", "masse musculaire", "performance"]):
        vec["proteins_per_100g"] = 0.9
    elif "protéine" in sec or "augmenter protéines" in sec:
        vec["proteins_per_100g"] = 0.8
    elif any(x in diet for x in ["vegan", "végétalien", "vegetarien", "végétarien"]):
        vec["proteins_per_100g"] = 0.65  # plant-based still needs protein

    # Carbohydrates
    if any(x in medical+prec for x in ["diabète", "diabete", "résistance insuline"]):
        vec["carbohydrates_per_100g"] = 0.1
    elif any(x in goal+sport_g for x in ["prise_muscle", "endurance", "performance"]):
        vec["carbohydrates_per_100g"] = 0.7
    elif any(x in goal for x in ["perte de poids", "minceur", "reduire sucre"]):
        vec["carbohydrates_per_100g"] = 0.2

    # Sugars — soft only, never blocks fruit
    if any(x in medical+prec for x in ["diabète", "diabete"]) or "réduire sucre" in goal:
        vec["sugars_per_100g"] = 0.05
    elif "famille" in goal or "enfant" in goal:
        vec["sugars_per_100g"] = 0.4
    else:
        vec["sugars_per_100g"] = 0.3

    # Fat
    if any(x in medical+prec for x in ["cholestérol", "cholesterol", "cardiovasculaire"]):
        vec["fat_per_100g"] = 0.1
    elif "prise_muscle" in goal:
        vec["fat_per_100g"] = 0.6
    elif "perte de poids" in goal:
        vec["fat_per_100g"] = 0.2

    # Fiber
    if any(x in medical+prec for x in ["cholestérol", "diabète", "diabete", "transit"]):
        vec["fiber_per_100g"] = 0.9
    elif "légumes" in sec or "équilibre" in goal:
        vec["fiber_per_100g"] = 0.8

    # Salt
    if any(x in medical+prec for x in ["hypertension", "tension", "sel"]):
        vec["salt_per_100g"] = 0.05
    elif any(x in medical+prec for x in ["cholestérol", "diabète"]):
        vec["salt_per_100g"] = 0.1
    else:
        vec["salt_per_100g"] = 0.3

    # Quality axes
    vec["co2_kg_per_kg"] = _imp(row.get("environmental_importance"), default=0.4)
    vec["env_score_mpt"] = (
        _imp(row.get("environmental_importance"), default=0.4)
        + _imp(row.get("animal_welfare_importance"), default=0.4)
    ) / 2

    prefers_bio  = str(row.get("prefers_bio", "")).lower()
    organic_pref = str(row.get("organic_preference", "")).lower()
    if prefers_bio in ("true", "1", "oui") or "toujours" in organic_pref or "souvent" in organic_pref:
        vec["is_bio"] = 0.9
    elif "jamais" in organic_pref:
        vec["is_bio"] = 0.1
    else:
        vec["is_bio"] = 0.5

    prefers_local = str(row.get("prefers_local", "")).lower()
    local_pref    = str(row.get("local_preference", "")).lower()
    if prefers_local in ("true", "1", "oui") or "toujours" in local_pref or "souvent" in local_pref:
        vec["is_local"] = 0.9
    elif "jamais" in local_pref:
        vec["is_local"] = 0.1
    else:
        vec["is_local"] = 0.5

    # Micronutrient preference axes (default 0.5 from initialisation)

    # Vitamin C — immunity / frequent illness
    if any(x in goal+sec for x in ["immunite", "immunit", "défenses"]) or \
       any(x in medical+prec for x in ["maladie", "infection", "fatigue"]):
        vec["vitamin_c_mg_per_100g"] = 0.8

    # Potassium — cardiovascular / hypertension
    if any(x in medical+prec for x in ["cardiovasculaire", "hypertension", "tension"]):
        vec["potassium_mg_per_100g"] = 0.85

    # Folate — pregnancy / general health
    if any(x in medical+goal+prec+sec for x in ["grossesse", "maternit", "enceinte"]) or \
       any(x in goal+sec for x in ["santé générale", "sante generale", "equilibre"]):
        vec["folate_ug_per_100g"] = 0.9

    # Beta-carotene — antioxidant / eye health
    if any(x in goal+sec for x in ["antioxydant", "vision", "yeux", "peau"]):
        vec["beta_carotene_ug_per_100g"] = 0.8

    # Magnesium — sport/muscle goal or stress
    if any(x in goal+sport_g for x in ["muscle", "performance", "endurance", "sport"]) or \
       any(x in medical+prec for x in ["stress", "fatigue", "crampe"]):
        vec["magnesium_mg_per_100g"] = 0.85

    # Iron — vegan/vegetarian diet (higher plant-iron need) or anaemia
    if any(x in diet for x in ["vegan", "végane", "végétalien", "vegetarien", "végétarien"]):
        vec["iron_mg_per_100g"] = 0.9
    elif any(x in medical+prec for x in ["anemie", "anémie", "anemia"]):
        vec["iron_mg_per_100g"] = 0.85

    return np.array([vec[k] for k in STRUCT_AXES], dtype=np.float32)


def user_text_repr(row: pd.Series) -> str:
    """
    Rich natural-language string from user profile.
    Passed directly to DenseEncoder at request time — no LLM enrichment needed.
    Captures semantic preferences the struct_vec cannot encode:
    cuisine, flavour, texture, cultural context, event context.
    """
    skip = {"nan", "aucune", "aucun", "none", ""}
    fields = [
        ("main_goal",             "Objectif principal"),
        ("secondary_goals",       "Objectifs secondaires"),
        ("motivation",            None),
        ("liked_foods",           "Aliments appréciés"),
        ("disliked_foods",        "Aliments évités"),
        ("preferred_cuisines",    "Cuisines préférées"),
        ("taste_profile",         "Profil gustatif"),
        ("preferred_textures",    "Textures préférées"),
        ("spice_level",           "Épices"),
        ("diet_type",             "Régime alimentaire"),
        ("religious_constraints", "Contraintes religieuses"),
        ("medical_conditions",    "Conditions médicales"),
        ("dietary_precautions",   "Précautions alimentaires"),
        ("allergies",             "Allergies"),
        ("intolerances",          "Intolérances"),
        ("strict_exclusions",     "Exclusions strictes"),
        ("activity_level",        "Activité"),
        ("sport_goal",            "Objectif sportif"),
        ("organic_preference",    "Préférence bio"),
        ("local_preference",      "Préférence local"),
        ("seasonal_preference",   "Préférence saisonnier"),
        ("personal_event_type",   "Événement"),
        ("sport_event_type",      "Événement sportif"),
        ("help_type",             "Type d'aide souhaité"),
    ]
    parts = [
        f"{label}: {str(row.get(field, '')).strip()}" if label else str(row.get(field, "")).strip()
        for field, label in fields
        if str(row.get(field, "")).strip().lower() not in skip
    ]
    return ". ".join(parts)


def load_users(path: str) -> pd.DataFrame:
    """Load and return the cleaned users Excel file, dropping rows without a user_id."""
    df = pd.read_excel(path).dropna(subset=["user_id"]).reset_index(drop=True)
    logger.info("Loaded %d users from %s.", len(df), path)
    return df
