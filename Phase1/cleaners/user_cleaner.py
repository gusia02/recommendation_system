"""
user_cleaner.py
───────────────
Cleans the raw user profiles DataFrame for the recommendation system.

Usage:
    from Phase1.cleaners.user_cleaner import clean_users_from_file
    df = clean_users_from_file("amanda_user_profiles.xlsx")
"""

from __future__ import annotations
import re
import unicodedata
import pandas as pd


# ── field map ─────────────────────────────────────────────────────────────────
# Only columns we actually keep. Everything else is dropped.

FIELD_MAP: dict[str, str] = {
    # identity
    "user_id":                          "user_id",
    "first_name":                       "first_name",
    "last_name":                        "last_name",
    "age":                              "age",
    "sex":                              "sex",
    "height_cm":                        "height_cm",
    "weight_kg":                        "weight_kg",

    # household
    "household_size":                   "household_size",
    "household_composition":            "household_composition",

    # goals
    "main_goal":                        "main_goal",
    "secondary_goals":                  "secondary_goals",
    "importance_level":                 "importance_level",
    "time_horizon":                     "time_horizon_raw",
    "motivation":                       "motivation",

    # hard constraints
    "allergies":                        "allergies",
    "intolerances":                     "intolerances",
    "strict_exclusions":                "strict_exclusions",
    "diet_type":                        "diet_type",
    "religious_or_cultural_constraints": "religious_constraints",
    "medical_conditions":               "medical_conditions",
    "dietary_precautions":              "dietary_precautions",
    "pregnancy_or_breastfeeding":       "pregnancy",
    "medical_disclaimer_acknowledged":  "medical_disclaimer",

    # preferences
    "liked_foods":                      "liked_foods",
    "disliked_foods":                   "disliked_foods",
    "preferred_cuisines":               "preferred_cuisines",
    "preferred_textures":               "preferred_textures",
    "taste_profile":                    "taste_profile",
    "spice_level":                      "spice_level",
    "novelty_openness":                 "novelty_openness",
    "digestive_sensitivity":            "digestive_sensitivity",

    # sustainability
    "organic_preference":               "organic_preference",
    "local_preference":                 "local_preference",
    "seasonal_preference":              "seasonal_preference",
    "environmental_importance":         "environmental_importance",
    "animal_welfare_importance":        "animal_welfare_importance",
    "preferred_labels":                 "preferred_labels",

    # lifestyle
    "activity_level":                   "activity_level",
    "sport_frequency":                  "sport_frequency_raw",
    "sport_intensity":                  "sport_intensity",
    "sport_goal":                       "sport_goal",
    "sleep_quality":                    "sleep_quality",
    "stress_level":                     "stress_level",
    "budget":                           "budget_raw",
    "cooking_time":                     "cooking_time_raw",
    "cooking_level":                    "cooking_level",
    "batch_cooking":                    "batch_cooking",
    "equipment":                        "equipment",

    # events
    "event_type":                       "personal_event_type",
    "event_date":                       "personal_event_date",
    "upcoming_event_type":              "sport_event_type",
    "upcoming_event_date":              "sport_event_date",

    # ux preferences
    "help_type":                        "help_type",
    "explanation_level":                "explanation_level",
    "recommendation_format":            "recommendation_format",
    "preferred_output":                 "preferred_output",
    "accept_substitutions":             "accept_substitutions",
    "completion_level":                 "completion_level",
}

# ── text fields to lowercase + remove accents ─────────────────────────────────

TEXT_FIELDS = {
    "sex", "household_composition", "main_goal", "secondary_goals",
    "importance_level", "motivation",
    "allergies", "intolerances", "strict_exclusions", "diet_type",
    "religious_constraints", "medical_conditions", "dietary_precautions",
    "liked_foods", "disliked_foods", "preferred_cuisines", "preferred_textures",
    "taste_profile", "spice_level", "novelty_openness", "digestive_sensitivity",
    "organic_preference", "local_preference", "seasonal_preference",
    "environmental_importance", "animal_welfare_importance",
    "activity_level", "sport_intensity", "sport_goal",
    "sleep_quality", "stress_level", "cooking_level", "equipment",
    "personal_event_type", "sport_event_type",
    "help_type", "explanation_level", "recommendation_format",
    "preferred_output", "completion_level",
}

_WHITESPACE = re.compile(r"\s+")
_BUDGET_NUM = re.compile(r"(\d+[\.,]?\d*)")
_TIME_NUM   = re.compile(r"(\d+)")

DEFAULT_COOKING_TIME_MIN = 180  # fallback cooking time when no duration can be parsed

# ── controlled vocabulary for diet_type ──────────────────────────────────────
# Applied after accent removal + lowercase, so only post-cleaning forms needed.
_DIET_TYPE_MAP: dict[str, str] = {
    "vegetarian":  "vegetarien",
    "vegetarien":  "vegetarien",
    "vegetalien":  "vegan",
    "vegan":       "vegan",
    "halal":       "halal",
    "casher":      "casher",
    "kosher":      "casher",
    "pescetarian": "pescetarien",
    "pescetarien": "pescetarien",
    "pescatarien": "pescetarien",
}

_NULL_TOKENS = {"aucune", "aucun", "none", "null", "nan", "n/a", "na", "-", ""}

_CONSTRAINT_FIELDS = {
    "allergies", "intolerances", "strict_exclusions",
    "disliked_foods", "liked_foods",
    "medical_conditions", "dietary_precautions",
}

_BOOL_FIELDS = {"pregnancy", "batch_cooking", "accept_substitutions", "medical_disclaimer"}
_BOOL_TRUE   = {"oui", "yes", "true", "1", "1.0", "vrai"}
_BOOL_FALSE  = {"non", "no", "false", "0", "0.0", "faux"}


# ── helpers ───────────────────────────────────────────────────────────────────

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


def _extract_budget(val: object) -> float | None:
    """
    '150 €/semaine' → 150.0
    '80-100 €'      → 90.0  (mean of range)
    """
    if val is None or (isinstance(val, float) and str(val) == "nan"):
        return None
    s = str(val).replace(",", ".").replace(" ", "")
    numbers = [float(m) for m in _BUDGET_NUM.findall(s)]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def _extract_cooking_time(val: object) -> int:
    """
    '15 min'                    → 15
    '1h30'                      → 90
    'batch cooking le week-end' → 180
    None / missing               → 180
    """
    if val is None or (isinstance(val, float) and str(val) == "nan"):
        return DEFAULT_COOKING_TIME_MIN
    s = str(val).lower()
    if not any(c.isdigit() for c in s):
        return DEFAULT_COOKING_TIME_MIN
    h_match = re.search(r"(\d+)\s*h", s)
    m_match = re.search(r"(\d+)\s*min", s)
    if h_match:
        hours   = int(h_match.group(1))
        minutes = int(m_match.group(1)) if m_match else 0
        return hours * 60 + minutes
    if m_match:
        return int(m_match.group(1))
    plain = _TIME_NUM.search(s)
    return int(plain.group(1)) if plain else DEFAULT_COOKING_TIME_MIN


def _extract_time_horizon_months(val: object) -> int | None:
    """
    '1 mois'  → 1,  '3 mois' → 3,  '1 an' → 12,  '2 ans' → 24
    """
    if val is None or (isinstance(val, float) and str(val) == "nan"):
        return None
    s = str(val).lower().strip()
    y_match = re.search(r"(\d+)\s*an", s)
    if y_match:
        return int(y_match.group(1)) * 12
    m_match = re.search(r"(\d+)", s)
    return int(m_match.group(1)) if m_match else None


def _extract_sport_frequency(val: object) -> float | None:
    """
    '1 fois/semaine'   → 1.0
    '2-3 fois/semaine' → 2.5
    '4 fois/semaine'   → 4.0
    'quotidien'        → 7.0
    'jamais'           → 0.0
    """
    if val is None or (isinstance(val, float) and str(val) == "nan"):
        return None
    s = str(val).lower().strip()
    if "quotidien" in s or "tous les jours" in s:
        return 7.0
    if "jamais" in s or "aucun" in s:
        return 0.0
    numbers = [float(m) for m in re.findall(r"\d+", s)]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def _parse_preferred_labels(val: object) -> tuple[bool, bool]:
    """Returns (prefers_bio, prefers_local)."""
    s = str(val).lower() if val is not None else ""
    return ("bio" in s, "local" in s or "locale" in s)



def _normalize_null(val: object) -> str:
    if val is None or (isinstance(val, float) and str(val) == "nan"):
        return ""
    s = str(val).strip()
    return "" if s.lower() in _NULL_TOKENS else s


def _to_bool(val: object) -> bool | None:
    s = str(val).strip().lower()
    if s in _BOOL_TRUE:  return True
    if s in _BOOL_FALSE: return False
    return None


def _dedup_tokens(val: str) -> str:
    if not val:
        return val
    tokens = [t.strip() for t in re.split(r"[,;]+", val)]
    seen, unique = set(), []
    for t in tokens:
        if t and t not in seen:
            seen.add(t)
            unique.append(t)
    return ", ".join(unique)


# ── main ──────────────────────────────────────────────────────────────────────

def clean_users(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and normalise a raw user profiles DataFrame using FIELD_MAP column mappings."""
    available = {k: v for k, v in FIELD_MAP.items() if k in df.columns}
    missing   = set(FIELD_MAP.keys()) - set(available.keys())
    if missing:
        print(f"[user_cleaner] {len(missing)} columns not found (skipped):")
        for c in sorted(missing):
            print(f"  - {c}")

    clean = df[list(available.keys())].copy().rename(columns=available)

    for col in TEXT_FIELDS:
        if col in clean.columns:
            clean[col] = clean[col].apply(_clean_text)

    if "budget_raw" in clean.columns:
        clean["budget_weekly_eur"] = clean["budget_raw"].apply(_extract_budget)
        clean = clean.drop(columns=["budget_raw"])

    if "cooking_time_raw" in clean.columns:
        clean["cooking_time_min"] = clean["cooking_time_raw"].apply(_extract_cooking_time)
        clean = clean.drop(columns=["cooking_time_raw"])

    if "time_horizon_raw" in clean.columns:
        clean["time_horizon_months"] = clean["time_horizon_raw"].apply(_extract_time_horizon_months)
        clean = clean.drop(columns=["time_horizon_raw"])

    if "sport_frequency_raw" in clean.columns:
        clean["sport_frequency_per_week"] = clean["sport_frequency_raw"].apply(_extract_sport_frequency)
        clean = clean.drop(columns=["sport_frequency_raw"])

    if "preferred_labels" in clean.columns:
        clean[["prefers_bio", "prefers_local"]] = pd.DataFrame(
            clean["preferred_labels"].apply(_parse_preferred_labels).tolist(),
            index=clean.index
        )
        clean = clean.drop(columns=["preferred_labels"])

    for col in _CONSTRAINT_FIELDS:
        if col in clean.columns:
            clean[col] = clean[col].apply(_normalize_null)

    if "diet_type" in clean.columns:
        clean["diet_type"] = clean["diet_type"].apply(lambda v: _DIET_TYPE_MAP.get(str(v).strip(), str(v).strip()))

    for col in _BOOL_FIELDS:
        if col in clean.columns:
            clean[col] = clean[col].apply(_to_bool)

    for col in _CONSTRAINT_FIELDS:
        if col in clean.columns:
            clean[col] = clean[col].apply(_dedup_tokens)

    for col in clean.select_dtypes(include="object").columns:
        if col != "user_id":
            clean[col] = clean[col].apply(_clean_text)

    clean = clean.reset_index(drop=True)
    return clean


def clean_users_from_file(path: str) -> pd.DataFrame:
    """Load a raw user profiles Excel file and return the cleaned DataFrame."""
    return clean_users(pd.read_excel(path))

if __name__ == "__main__":
    import sys
    from pathlib import Path
    ROOT = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(ROOT))

    df = clean_users_from_file(str(ROOT / "data" / "raw" / "amanda_user_profiles.xlsx"))
    df.to_excel(ROOT / "data" / "clean" / "amanda_users_clean.xlsx", index=False)
    print(f"Saved {len(df)} users")