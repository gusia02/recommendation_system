"""
Content-based filtering baseline for Amanda (fruits & vegetables shop).

recommend() — delegates to recommend_personalised(); single primary path
              basket awareness triggers automatically when basket is non-empty
"""
from __future__ import annotations

import logging
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).parent.parent))
from Phase1.pairings.pairing_filter import load_pairings, get_complements
from Phase1.constraints.filter import ConstraintFilter
from Phase1.constraints.expander import (
    load_expanded_constraints, ExpandedConstraintFilter,
)
from baselines import goal_weights_cache as _gwc
from baselines.utils import _safe_print, _col_norm, get_family, get_basket_aware_weights
from baselines.nutritional_targets import (
    compute_basket_coverage, NUTRIENT_SHORT, NUTRIENT_DISPLAY,
    is_nutrition_excluded, BETA_CAROTENE_CAP,
    get_gap_filling_products,
)

# Reverse map: short nutrient key → full catalogue column name
_SHORT_TO_COL: dict[str, str] = {v: k for k, v in NUTRIENT_SHORT.items()}

logger = logging.getLogger(__name__)

HISTORY_BLEND_WEIGHT = 0.50  # user-profile / purchase-history text query blend ratio

NUTRIENT_OVERLAP_PENALTY_CB     = 0.3   # score multiplier when primary_nutrient already covered
FAMILY_OVERLAP_PENALTY_CB       = 0.4   # score multiplier when product family already covered
BASKET_SIMILARITY_PENALTY       = 0.3   # taste-score down-weight for items too similar to basket
PAIRING_BOOST                   = 1.3   # score multiplier for basket-paired products
GOAL_WEIGHT_MEANINGFUL_THRESHOLD = 0.6   # goal weight above which an axis is "meaningful positive"
GAP_URGENCY_WEIGHT  = 0.6  # weight given to gap-normalised urgency when blending effective nutrition weights
STATIC_GOAL_WEIGHT  = 0.4  # complementary weight for the user's static (profile-only) goal weight
GOAL_WEIGHT_AVOIDANCE_THRESHOLD  = -0.4  # goal weight below which an axis is "meaningful avoidance"
NUTRIENT_VALUE_FALLBACK_THRESHOLD = 0.6  # normalised product value ("60th percentile") for fallback reasons

# Users column buckets — matched after normalisation (lowercase, spaces->underscores)
_HISTORY_COLS = {
    "purchase_history", "last_purchases", "history", "bought", "orders",
    "purchases", "past_purchases", "bought_items", "order_history",
}
_NUTRITION_COLS = {
    "nutritional_goals", "nutrition_goals", "health_goals", "caloric_target",
    "calorie_target", "protein_target", "fiber_target", "nutrient_needs",
    "health_conditions", "bmi", "activity_level", "goal", "diet_goal",
    "dietary_goal", "health_target", "nutrition", "nutritional_profile",
    "main_goal", "secondary_goals", "diet_type", "medical_conditions",
}
_PREF_COLS = {
    "preferences", "dietary", "diet", "likes", "allergies", "allergens",
    "preference", "dietary_restrictions", "food_preferences", "dislikes",
    "dietary_preference", "food_restrictions",
    "main_goal", "secondary_goals", "diet_type", "medical_conditions", "disliked_foods",
}

# Catalogue columns
_NUM_COLS = [
    "energy_kcal_per_100g", "proteins_per_100g", "carbohydrates_per_100g",
    "sugars_per_100g", "fat_per_100g", "fiber_per_100g", "salt_per_100g",
    "vitamin_c_mg_per_100g", "potassium_mg_per_100g", "folate_ug_per_100g",
    "beta_carotene_ug_per_100g", "magnesium_mg_per_100g", "iron_mg_per_100g",
]

_MICRO_COLS = [
    "vitamin_c_mg_per_100g", "potassium_mg_per_100g", "folate_ug_per_100g",
    "beta_carotene_ug_per_100g", "magnesium_mg_per_100g", "iron_mg_per_100g",
]
_TEXT_COLS = [
    "title", "type", "tags", "ciqual_group", "ciqual_subgroup",
    "meal_role", "meal_occasions", "nutritional_benefits", "short_description",
]

FRENCH_STOP_WORDS = [
    "de", "du", "des", "le", "la", "les", "un", "une", "et",
    "en", "au", "aux", "par", "pour", "sur", "dans", "avec",
    "est", "son", "sa", "ses", "ce", "qui", "que", "ou", "si",
    "ne", "pas", "plus", "très", "bien", "tout", "comme",
    "mais", "donc", "car", "ni", "se", "on", "il", "elle",
    "ils", "elles", "nous", "vous", "je", "tu", "y", "à",
    "l", "d", "j", "m", "n", "s", "c", "qu",
]
class ContentBasedRecommender:
    """
    Content-based recommender using TF-IDF text similarity and
    normalised nutritional cosine similarity.
    """

    def __init__(
        self,
        catalogue_path: str,
        users_path: str,
        pairings_path: str = "",
        tfidf_cache_path: str = "",
        recompute: bool = False,
    ) -> None:
        """Initialise recommender by loading catalogue, users, and optional pairings."""
        _t_total = time.perf_counter()

        _t0 = time.perf_counter()
        self._catalogue = self._load_catalogue(catalogue_path)
        logger.debug("CB: load catalogue %.2fs", time.perf_counter() - _t0)

        _t0 = time.perf_counter()
        self._users = pd.read_excel(users_path)
        logger.debug("CB: load users %.2fs", time.perf_counter() - _t0)

        self._active_num_cols = [c for c in _NUM_COLS if c in self._catalogue.columns]

        _t0 = time.perf_counter()
        self._tfidf_vec, self._tfidf_matrix = self._build_text_features(
            cache_path=tfidf_cache_path, recompute=recompute
        )
        logger.debug("CB: TF-IDF %.2fs", time.perf_counter() - _t0)

        _t0 = time.perf_counter()
        self._num_matrix = self._build_numerical_features()
        logger.debug("CB: numerical features %.2fs", time.perf_counter() - _t0)

        _t0 = time.perf_counter()
        self._env_scores = self._environmental_score()
        logger.debug("CB: environmental scores %.2fs", time.perf_counter() - _t0)

        self._col_idx = {c: i for i, c in enumerate(self._active_num_cols)}
        self._tfidf_centroid = np.asarray(self._tfidf_matrix.mean(axis=0))
        self._nutrition_excluded_mask = np.array(
            [is_nutrition_excluded(row) for _, row in self._catalogue.iterrows()],
            dtype=bool,
        )

        _t0 = time.perf_counter()
        _ppath = pairings_path or str(
            Path(catalogue_path).parent.parent / "processed" / "flavour_pairings_534.json"
        )
        self._pairings = load_pairings(_ppath)
        if self._pairings:
            logger.info("Loaded flavour pairings for %d products.", len(self._pairings))
        logger.debug("CB: load pairings %.2fs", time.perf_counter() - _t0)

        self._report_column_detection()
        for col in _MICRO_COLS:
            if col not in self._catalogue.columns:
                logger.warning("Micronutrient column '%s' not in catalogue — skipped.", col)

        _t0 = time.perf_counter()
        _cache_path = str(Path(__file__).parent / "goal_weights_cache_534.json")
        self._goal_weights_cache = _gwc.load_or_rebuild(_cache_path, self._users)
        logger.debug("CB: goal weights cache %.2fs", time.perf_counter() - _t0)

        _t0 = time.perf_counter()
        _expanded_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "expanded_constraints_534.json"
        try:
            expanded = load_expanded_constraints(str(_expanded_path))
            self._constraint_filter: ConstraintFilter | None = ExpandedConstraintFilter(
                self._catalogue, self._users, expanded
            )
            logger.info("[Constraints] Loaded expanded constraints for %d users",
                        len(expanded))
        except FileNotFoundError:
            logger.warning(
                "[Constraints] expanded_constraints_534.json not found — "
                "falling back to static ConstraintFilter. "
                "Run Phase1/build/03_expand.py to generate it."
            )
            self._constraint_filter = ConstraintFilter(self._catalogue, self._users)
        logger.debug("CB: constraint filter %.2fs", time.perf_counter() - _t0)

        if "price" in self._catalogue.columns:
            self._prices = self._catalogue["price"].fillna(0.0).values.astype(float)
        else:
            logger.warning("'price' column missing from catalogue — basket prices will be 0.0.")
            self._prices = np.zeros(len(self._catalogue))

        logger.debug("CB loaded in %.1fs", time.perf_counter() - _t_total)

    # ------------------------------------------------------------------
    # Loading & feature building
    # ------------------------------------------------------------------

    def _load_catalogue(self, path: str) -> pd.DataFrame:
        """Load catalogue from Excel and assign P-format product IDs."""
        df = pd.read_excel(path)
        df.insert(0, "product_id", [f"P{i + 1:04d}" for i in range(len(df))])
        return df.reset_index(drop=True)

    def _build_text_features(self, cache_path: str = "", recompute: bool = False):
        """Build TF-IDF matrix over text catalogue columns, with optional disk cache."""
        if not recompute and cache_path and Path(cache_path).exists():
            with open(cache_path, "rb") as fh:
                vec, matrix = pickle.load(fh)
            if matrix.shape[0] != len(self._catalogue):
                logger.info(
                    "TF-IDF cache has %d rows but catalogue has %d — recomputing",
                    matrix.shape[0], len(self._catalogue),
                )
            else:
                logger.info("TF-IDF loaded from cache")
                return vec, matrix

        cols = [c for c in _TEXT_COLS if c in self._catalogue.columns]
        docs = (
            self._catalogue[cols]
            .fillna("")
            .apply(lambda row: " ".join(str(v) for v in row), axis=1)
        )
        vec = TfidfVectorizer(min_df=1, stop_words=FRENCH_STOP_WORDS)
        matrix = vec.fit_transform(docs)

        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "wb") as fh:
                pickle.dump((vec, matrix), fh)
            logger.info("TF-IDF recomputed and saved to cache")

        return vec, matrix

    def _build_numerical_features(self) -> np.ndarray:
        """Build min-max scaled numerical feature matrix from nutritional columns."""
        if not self._active_num_cols:
            return np.zeros((len(self._catalogue), 1))
        data = self._catalogue[self._active_num_cols].fillna(0).values.astype(float)
        # Cap beta-carotene before scaling so outlier carrot variants (13200 µg/100g)
        # don't compress all other products' scores. See BETA_CAROTENE_CAP.
        if "beta_carotene_ug_per_100g" in self._active_num_cols:
            bc_idx = self._active_num_cols.index("beta_carotene_ug_per_100g")
            data[:, bc_idx] = np.minimum(data[:, bc_idx], BETA_CAROTENE_CAP)
        return MinMaxScaler().fit_transform(data)

    def _environmental_score(self) -> np.ndarray:
        """
        Compute a per-item environmental score from four catalogue axes:
        CO2 (inverted), eco-impact score, organic certification, and local sourcing.
        Returns values in [0, 1] — higher is better for the environment.
        Axes that are absent from the catalogue are silently skipped; the remaining
        axes are averaged with equal weight.
        """
        n = len(self._catalogue)
        axes: list[np.ndarray] = []

        if "co2_kg_per_kg" in self._catalogue.columns:
            co2 = pd.to_numeric(self._catalogue["co2_kg_per_kg"], errors="coerce").fillna(0).values
            co2_max = co2.max()
            # Invert: lower CO2 footprint → higher score
            axes.append((co2_max - co2) / (co2_max + 1e-9))

        if "env_score_mpt" in self._catalogue.columns:
            env = pd.to_numeric(self._catalogue["env_score_mpt"], errors="coerce").fillna(0).values
            env_max = env.max()
            axes.append(env / (env_max + 1e-9))

        for col in ("is_bio", "is_local"):
            if col in self._catalogue.columns:
                raw = self._catalogue[col].fillna(False)
                if raw.dtype == object:
                    # String-stored booleans ("True"/"False"/"oui"/"non")
                    arr = raw.apply(
                        lambda v: 1.0 if str(v).lower().strip() in ("true", "1", "yes", "oui") else 0.0
                    ).values.astype(float)
                else:
                    arr = raw.astype(float).values
                axes.append(arr)

        if not axes:
            return np.zeros(n)

        return np.mean(np.column_stack(axes), axis=1)

    def _report_column_detection(self) -> None:
        """Log which user DataFrame columns were matched to history/nutrition/pref buckets."""
        hist  = [c for c in self._users.columns if _col_norm(c) in _HISTORY_COLS]
        nutr  = [c for c in self._users.columns if _col_norm(c) in _NUTRITION_COLS]
        prefs = [c for c in self._users.columns if _col_norm(c) in _PREF_COLS]
        logger.info(
            "columns matched — history: %s | nutrition: %s | prefs: %s",
            hist or "(none)", nutr or "(none)", prefs or "(none)",
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def recommend(
        self,
        user_id: Any,
        k: int = 5,
        history: list[str] | None = None,
        basket: list[str] | None = None,
        mode: str = "with_history",
    ) -> list[dict]:
        """
        Delegate to recommend_personalised().

        mode="cold_start"   → profile-only; history argument is ignored
        mode="with_history" → history passed through as-is (default)
        """
        effective_history = None if mode == "cold_start" else history
        return self.recommend_personalised(user_id, k=k, history=effective_history, basket=basket)

    # -- Nutritional-mode helpers ---------------------------------------------

    def _get_goal_weights_for_user(self, user_id: Any, user_row: pd.Series | None) -> dict:
        """Return personalised goal weights for user_id, falling back to defaults."""
        uid_str = str(user_id)
        if uid_str in self._goal_weights_cache:
            return self._goal_weights_cache[uid_str]
        if user_row is not None:
            return _gwc.compute_weights_for_user(user_row)
        return _gwc.default_weights()

    def _get_excluded_catalogue_indices(
        self, user_id: Any, user_row: pd.Series | None
    ) -> set[int]:
        """
        Returns catalogue row indices for products that must be excluded from nutritional
        recommendations: hard constraint violations (allergens, blocked categories) and
        disliked products.  Falls back to direct disliked_foods text-matching if
        ConstraintFilter raises for this user.
        """
        excluded_pids: set[str] = set()

        if self._constraint_filter is not None:
            try:
                _, blocked_df, disliked_df = self._constraint_filter.filter(str(user_id))
                for df in (blocked_df, disliked_df):
                    if not df.empty and "product_id" in df.columns:
                        excluded_pids.update(df["product_id"].astype(str))
            except Exception as exc:
                logger.warning(
                    "ConstraintFilter.filter failed for user %s: %s — falling back to direct dislike matching.",
                    user_id, exc,
                )

        if not excluded_pids and user_row is not None:
            raw = user_row.get("disliked_foods", "")
            if pd.notna(raw) and str(raw).strip():
                tokens = {
                    t.strip().lower()
                    for t in re.split(r"[,;]+", str(raw))
                    if t.strip() and t.strip().lower() not in {"aucune", "aucun", "none", ""}
                }
                if tokens:
                    for _, row in self._catalogue.iterrows():
                        search = " ".join([
                            str(row.get("title", "")),
                            str(row.get("tags",  "")),
                        ]).lower()
                        if any(re.search(r"\b" + re.escape(t) + r"\b", search) for t in tokens):
                            excluded_pids.add(str(row["product_id"]))

        if not excluded_pids:
            return set()

        cat_pids = self._catalogue["product_id"].astype(str)
        return set(self._catalogue.index[cat_pids.isin(excluded_pids)].tolist())

    def _nutrition_score_v2(self, goal_weights: dict) -> np.ndarray:
        """Weighted sum across all goal axes, normalized to [0, 1].

        Spices, dried herbs, and nuts are zeroed out after normalization because their
        extreme per-100g values (e.g. thyme: 37 g fibre/100 g) are misleading — they
        are consumed in 5–20 g servings and cannot realistically deliver the implied
        nutritional benefit.  They remain available via taste and environmental signals.
        """
        score = np.zeros(len(self._catalogue))
        for col, w in goal_weights.items():
            if col in self._col_idx:
                score += w * self._num_matrix[:, self._col_idx[col]]
        lo, hi = score.min(), score.max()
        scores = (score - lo) / (hi - lo + 1e-9)
        scores[self._nutrition_excluded_mask] = 0.0
        return scores

    def _generate_reason_nutritional_v3(
        self, idx: int, goal_weights: dict, user_row: pd.Series | None
    ) -> str:
        """
        Cite the nutrients most relevant to the user's specific goals.

        Selects axes where weight >= 0.6 (meaningful positive) or <= -0.4 (meaningful
        avoidance).  Ranks positive axes by how high the product scores; avoidance axes
        by how low the product scores (i.e. how well it avoids the bad nutrient).
        Falls back to 60th-percentile generic reason if no qualifying axes exist.
        """
        meaningful: list[tuple[str, bool, float]] = []  # (col, is_positive, relevance)
        for col, w in goal_weights.items():
            if col not in self._col_idx:
                continue
            normed = float(self._num_matrix[idx, self._col_idx[col]])
            if w >= GOAL_WEIGHT_MEANINGFUL_THRESHOLD:
                if normed > 0:  # skip axes where product has none of this nutrient
                    meaningful.append((col, True, normed))
            elif w <= GOAL_WEIGHT_AVOIDANCE_THRESHOLD:
                meaningful.append((col, False, 1.0 - normed))

        if not meaningful:
            return self._generate_reason_nutritional_fallback(idx, goal_weights, user_row)

        meaningful.sort(key=lambda x: -x[2])
        top2 = meaningful[:2]

        parts: list[tuple[str, str]] = []   # (prefix, "Name (val unit/100g)")

        for col, is_positive, _ in top2:
            raw = self._catalogue.iloc[idx].get(col)
            if not pd.notna(raw):
                continue
            unit  = _gwc.UNITS.get(col, "")
            dname = _gwc.DISPLAY_NAMES.get(col, col)
            parts.append((
                "rich in" if is_positive else "low in",
                f"{dname} ({float(raw):.1f}{unit}/100g)",
            ))

        if not parts:
            return self._generate_reason_nutritional_fallback(idx, goal_weights, user_row)

        goal_desc = _gwc.goal_label(user_row)

        if len(parts) == 1:
            prefix, val = parts[0]
            if prefix == "rich in":
                return f"Rich in {val}, directly supporting your {goal_desc} goal."
            else:
                return f"Low in {val}, well suited to your {goal_desc} goal."

        p1_prefix, p1_val = parts[0]
        p2_prefix, p2_val = parts[1]
        if p1_prefix == p2_prefix == "rich in":
            return f"Rich in {p1_val} and {p2_val}, directly supporting your {goal_desc} goal."
        if p1_prefix == p2_prefix == "low in":
            return f"Low in {p1_val} and {p2_val}, well suited to your {goal_desc} goal."
        return (
            f"{p1_prefix.capitalize()} {p1_val} and {p2_prefix} {p2_val}, "
            f"directly supporting your {goal_desc} goal."
        )

    def _generate_reason_nutritional_fallback(
        self, idx: int, goal_weights: dict, user_row: pd.Series | None
    ) -> str:
        """Fallback reason when no goal axes meet the significance thresholds.
        Picks top 2 positive-weight axes where the product is above the 60th percentile."""
        pos_axes = [
            (col, float(self._num_matrix[idx, self._col_idx[col]]))
            for col, w in goal_weights.items()
            if w > 0 and col in self._col_idx
        ]
        qualifying = [(col, v) for col, v in pos_axes if v >= NUTRIENT_VALUE_FALLBACK_THRESHOLD]
        qualifying.sort(key=lambda x: -x[1])
        top2 = qualifying[:2] or sorted(pos_axes, key=lambda x: -x[1])[:2]

        parts: list[str] = []
        for col, _ in top2:
            raw = self._catalogue.iloc[idx].get(col)
            if pd.notna(raw):
                unit  = _gwc.UNITS.get(col, "")
                dname = _gwc.DISPLAY_NAMES.get(col, col)
                parts.append(f"{dname} ({float(raw):.1f}{unit}/100g)")

        if not parts:
            return "Recommended for its strong nutritional profile, aligning with your goals."

        goal_desc = _gwc.goal_label(user_row)
        return f"High in {' and '.join(parts)}, aligning with your {goal_desc} goal."

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_user(self, user_id: Any) -> pd.Series | None:
        """Return the user row for user_id, or None if not found."""
        for col in ("user_id", "id", "ID", "User_id", "userId"):
            if col in self._users.columns:
                match = self._users[self._users[col] == user_id]
                if not match.empty:
                    return match.iloc[0]
                break
        try:
            return self._users.iloc[int(user_id)]
        except (IndexError, ValueError):
            return None

    def _parse_history(self, user_row: pd.Series | None) -> list[str]:
        """Extract purchase history from users DataFrame row."""
        if user_row is None:
            return []
        for col in user_row.index:
            if _col_norm(col) in _HISTORY_COLS and pd.notna(user_row[col]):
                items = re.split(r"[,;|\[\]'\"]+", str(user_row[col]))
                return [i.strip() for i in items if i.strip()]
        return []

    def _user_text_query(self, user_row: pd.Series | None) -> str:
        """Build a text query string from the user's preference and nutrition columns."""
        if user_row is None:
            return ""
        parts = []
        for col in user_row.index:
            if _col_norm(col) in (_PREF_COLS | _NUTRITION_COLS) and pd.notna(user_row[col]):
                parts.append(str(user_row[col]))
        return " ".join(parts)

    def _match_history(self, history: list[str]) -> list[int]:
        """Map product name strings to catalogue row indices."""
        if "title" not in self._catalogue.columns:
            return []
        titles = self._catalogue["title"].str.lower().str.strip()
        indices = []
        for item in history:
            item_l = item.lower().strip()

            # 0. Direct product_id match (e.g. "P0001", "P0013")
            if "product_id" in self._catalogue.columns:
                pid_rows = self._catalogue.index[
                    self._catalogue["product_id"].astype(str) == item
                ].tolist()
                if pid_rows:
                    indices.append(pid_rows[0])
                    continue

            # 1. Exact title match
            exact = self._catalogue.index[titles == item_l].tolist()
            if exact:
                indices.append(exact[0])
                continue

            # 2. Partial match: catalogue title contains the full item string
            partial = self._catalogue.index[
                titles.str.contains(item_l, na=False, regex=False)
            ].tolist()
            if partial:
                indices.append(partial[0])
                continue

            # 3. First-word match: fruit/veg type (handles "melon bio - espagne" -> "melon …")
            first_word = item_l.split()[0] if item_l.split() else ""
            if first_word and len(first_word) > 2:
                fw = self._catalogue.index[
                    titles.str.startswith(first_word, na=False)
                ].tolist()
                if fw:
                    indices.append(fw[0])
                    continue

            # 4. Product-ID normalisation: "prod_042" -> "P0042" -> catalogue product_id lookup
            pid_m = re.match(r"^prod_(\d+)$", item_l)
            if pid_m and "product_id" in self._catalogue.columns:
                norm_pid = f"P{int(pid_m.group(1)):04d}"
                pid_rows = self._catalogue.index[
                    self._catalogue["product_id"].astype(str) == norm_pid
                ].tolist()
                if pid_rows:
                    indices.append(pid_rows[0])
                    continue

            logger.debug("_match_history: no match for %r", item)
        return indices

    def _generate_reason_might_like(
        self, idx: int, user_row: "pd.Series | None",
        used_item_hints: "set[str] | None" = None,
    ) -> str:
        """Taste-and-profile-focused reason for 'what you might like' mode."""
        _skip = {"nan", "none", "aucune", "n/a", ""}
        _fr_chars = set("éèêëàâùûüîïôçœæÉÈÊËÀÂÙÛÜÎÏÔÇŒÆ")

        def _val(field: str) -> str:
            if user_row is None:
                return ""
            v = user_row.get(field, "")
            s = str(v).strip() if pd.notna(v) else ""
            return "" if s.lower() in _skip else s

        def _ifield(f: str) -> str:
            v = str(self._catalogue.iloc[idx].get(f, "") or "").strip()
            return "" if v.lower() in _skip else v

        # Priority: taste_profile -> liked_foods -> preferred_cuisines -> diet_type
        taste   = _val("taste_profile")
        liked   = _val("liked_foods")
        cuisine = _val("preferred_cuisines")
        diet    = _val("diet_type")

        pref_clause = ""
        if taste:
            vals = [x.strip() for x in taste.replace(";", ",").split(",")
                    if x.strip() and x.strip().lower() not in _skip]
            if vals:
                pref_clause = ", ".join(vals[:2])
        elif liked:
            items = [x.strip() for x in liked.replace(";", ",").split(",")
                     if x.strip() and x.strip().lower() not in _skip]
            if items:
                pref_clause = f"{items[0]} and {items[1]}" if len(items) >= 2 else items[0]
        elif cuisine:
            c_list = [x.strip() for x in cuisine.replace(";", ",").split(",")
                      if x.strip() and x.strip().lower() not in _skip]
            if c_list:
                pref_clause = c_list[0]
        elif diet:
            pref_clause = diet

        if not pref_clause:
            return "A well-rounded choice based on the overall catalogue — add more preferences to your profile for personalised picks."

        lang = "fr" if any(c in _fr_chars for c in pref_clause) else "en"

        # Item-specific second half: consumption_text -> short_description ->
        # recommendation_tags -> title. Deduplicate across items in the same list.
        item_title = _ifield("title")

        _storage_prefixes = ("conserver", "conservez", "a conserver", "stocker")

        candidates: list[str] = []
        sd = _ifield("short_description")
        if sd:
            candidates.append(sd[:120])
        ct = _ifield("consumption_text")
        if ct and not any(ct.lower().lstrip().startswith(p) for p in _storage_prefixes):
            candidates.append(ct[:120])
        rt = _ifield("recommendation_tags")
        if rt:
            tags_joined = ", ".join(
                x.strip() for x in rt.replace(";", ",").split(",")
                if x.strip() and x.strip().lower() not in _skip
            )
            if tags_joined:
                candidates.append(tags_joined[:120])
        candidates.append(
            f"{item_title} is a great addition to your basket"
            if item_title else "a great addition to your basket"
        )

        used = used_item_hints if used_item_hints is not None else set()
        item_hint = ""
        for c in candidates:
            if c and c not in used:
                item_hint = c
                used.add(item_hint)
                break

        if not item_hint:
            item_hint = "a great addition to your basket"

        item_hint = item_hint[0].lower() + item_hint[1:] if item_hint else item_hint

        if lang == "fr":
            return f"En accord avec votre goût pour {pref_clause}, vous pourriez apprécier — {item_hint}."
        return f"Based on your preference for {pref_clause}, you might enjoy this — {item_hint}."

    # ------------------------------------------------------------------
    # Personalised mode
    # ------------------------------------------------------------------

    def _cold_taste_scores(self, user_row: pd.Series | None) -> np.ndarray:
        """TF-IDF cosine similarity from user profile text, normalized to [0, 1].

        Raw cosine similarities are near-zero for all products in cold-start mode
        (typical max ~0.09) because the user's profile text is short and sparse.
        Normalizing to the observed [min, max] range ensures the taste signal still
        differentiates between products even when absolute similarities are low.
        Without this, taste_weight=0.52 contributes at most 0.052 to the final score
        while nutrition at weight=0.33 contributes up to 0.33, making taste irrelevant.
        """
        query = self._user_text_query(user_row)
        if query.strip():
            raw = cosine_similarity(
                self._tfidf_vec.transform([query]), self._tfidf_matrix
            ).flatten()
        else:
            raw = cosine_similarity(self._tfidf_centroid, self._tfidf_matrix).flatten()
        min_t, max_t = raw.min(), raw.max()
        if max_t - min_t > 1e-6:
            return (raw - min_t) / (max_t - min_t)
        return raw

    def _generate_reason_environmental(self, idx: int) -> str:
        """Cite eco-credentials of this catalogue item."""
        row = self._catalogue.iloc[idx]

        def _is_true(v) -> bool:
            if isinstance(v, bool):
                return v
            try:
                if pd.isna(v):
                    return False
            except (TypeError, ValueError):
                pass
            return str(v).lower().strip() in ("true", "1", "yes", "oui", "vrai")

        traits: list[str] = []
        if _is_true(row.get("is_bio", False)):
            traits.append("organically grown")
        if _is_true(row.get("is_local", False)):
            traits.append("locally sourced")
        co2 = pd.to_numeric(row.get("co2_kg_per_kg"), errors="coerce")
        if pd.notna(co2) and float(co2) < 1.0:
            traits.append(f"low CO₂ footprint ({float(co2):.2f} kg/kg)")

        if not traits:
            return "A strong environmental choice, well suited to your preferences."
        return (
            f"A strong environmental choice — {', '.join(traits)}"
            f" and well suited to your preferences."
        )

    def recommend_personalised(
        self,
        user_id: Any,
        k: int = 5,
        history: list[str] | None = None,
        basket: "list[str] | None" = None,
    ) -> list[dict]:
        """
        Rank catalogue items by a profile-derived weighted combination of
        taste (TF-IDF), nutrition (goal-weighted), and environmental impact.

        When basket is non-empty two adjustments apply independently:
          - Nutritional gap filling: blends goal weights toward under-covered axes.
          - Flavour diversity: penalises items too similar to the basket contents.

        Returns up to k dicts, each including component scores, the three
        weights, and basket_adjusted=True when basket adjustments were applied.
        """
        user_row         = self._get_user(user_id)
        purchase_history = history or self._parse_history(user_row)

        # Derive user-specific signal weights, adjusted by current basket coverage
        weights      = get_basket_aware_weights(user_row, basket, self._catalogue)
        taste_weight = weights["taste"]
        nutri_weight = weights["nutrition"]
        env_weight   = weights["environmental"]
        logger.info(
            "[CB] Basket coverage state: %s (mean=%.2f, min=%.2f) "
            "→ weights: taste=%.2f, nutr=%.2f, env=%.2f",
            weights.get("coverage_state", "no basket"),
            weights.get("mean_coverage", 0.0),
            weights.get("min_coverage", 0.0),
            taste_weight, nutri_weight, env_weight,
        )

        # ── Taste scores: blended profile+history or cold-start ──────────
        if purchase_history:
            hist_indices = self._match_history(purchase_history)
            if hist_indices:
                hist_text_avg = np.asarray(self._tfidf_matrix[hist_indices].mean(axis=0))
                user_query    = self._user_text_query(user_row)
                if user_query.strip():
                    user_text_arr = np.asarray(
                        self._tfidf_vec.transform([user_query]).todense()
                    )
                    blended_text = HISTORY_BLEND_WEIGHT * user_text_arr + HISTORY_BLEND_WEIGHT * hist_text_avg
                else:
                    blended_text = hist_text_avg
                _bnorm = float(np.linalg.norm(blended_text))
                if _bnorm > 1e-9:
                    blended_text = blended_text / _bnorm
                taste_scores = cosine_similarity(blended_text, self._tfidf_matrix).flatten()
                _min_t, _max_t = taste_scores.min(), taste_scores.max()
                if _max_t - _min_t > 1e-6:
                    taste_scores = (taste_scores - _min_t) / (_max_t - _min_t)
            else:
                taste_scores = self._cold_taste_scores(user_row)
        else:
            taste_scores = self._cold_taste_scores(user_row)

        # ── Basket matching (shared by both adjustments) ─────────────────
        basket_indices: list[int] = []
        diversity_fired  = False
        gap_fired        = False
        weakest_display  = ""      # human-readable name of worst-covered nutrient
        weakest_col      = ""      # catalogue column name for per-item value lookup
        effective_nutrition_weights: dict = {}   # filled below

        if basket:
            basket_indices = self._match_history(basket)
            if not basket_indices:
                logger.warning(
                    "[ContentBased] recommend_personalised: no basket items matched "
                    "catalogue — skipping basket-aware adjustments"
                )

        # ── Flavour diversity penalty ─────────────────────────────────────
        if basket_indices:
            try:
                basket_avg = np.asarray(
                    self._tfidf_matrix[basket_indices].mean(axis=0)
                )
                basket_sim   = cosine_similarity(basket_avg, self._tfidf_matrix).flatten()
                taste_scores = np.clip(taste_scores - BASKET_SIMILARITY_PENALTY * basket_sim, 0.0, 1.0)
                diversity_fired = True
            except Exception as exc:
                logger.warning(
                    "[ContentBased] recommend_personalised: diversity penalty failed: %s",
                    exc,
                )

        # ── Nutritional gap filling ───────────────────────────────────────
        goal_weights = self._get_goal_weights_for_user(user_id, user_row)
        effective_nutrition_weights = dict(goal_weights)

        if basket_indices:
            try:
                basket_products = [
                    {"product_id": str(self._catalogue.iloc[i]["product_id"])}
                    for i in basket_indices
                ]
                safe_user_row = user_row if user_row is not None else pd.Series(dtype=object)
                coverage      = compute_basket_coverage(
                    basket_products, self._catalogue, safe_user_row
                )
                days_covered = coverage.get("days_covered", {})

                raw_gaps: dict[str, float] = {}
                for short_name, days in days_covered.items():
                    col = _SHORT_TO_COL.get(short_name)
                    if col and col in self._col_idx:
                        raw_gaps[col] = max(0.0, 1.0 - float(days))

                max_gap = max(raw_gaps.values(), default=0.0)
                if max_gap > 1e-9:
                    gap_weights_norm = {col: g / max_gap for col, g in raw_gaps.items()}
                    for col, g in gap_weights_norm.items():
                        static = goal_weights.get(col, 0.0)
                        effective_nutrition_weights[col] = GAP_URGENCY_WEIGHT * g + STATIC_GOAL_WEIGHT * static
                    gap_fired       = True
                    weakest_short   = coverage.get("weakest_nutrient", "")
                    weakest_col     = _SHORT_TO_COL.get(weakest_short, "")
                    weakest_display = (
                        NUTRIENT_DISPLAY.get(weakest_col)
                        or _gwc.DISPLAY_NAMES.get(weakest_col, weakest_short)
                    )
                else:
                    logger.info(
                        "[ContentBased] recommend_personalised: all basket axes "
                        "fully covered — using static goal weights"
                    )
            except Exception as exc:
                logger.warning(
                    "[ContentBased] recommend_personalised: nutritional gap "
                    "computation failed: %s — using static goal weights", exc,
                )

        nutrition_scores = self._nutrition_score_v2(effective_nutrition_weights)
        env_scores       = self._env_scores

        final_scores = (
            taste_weight * taste_scores
            + nutri_weight * nutrition_scores
            + env_weight   * env_scores
        )

        # ── Pairing cache boost ────────────────────────────────────
        pairing_map: dict[str, dict] = {}
        if basket_indices and self._pairings:
            try:
                basket_pids_for_pair = [
                    str(self._catalogue.iloc[i]["product_id"]) for i in basket_indices
                ]
                complements = get_complements(
                    basket_pids_for_pair, self._pairings, self._catalogue, k=k * 2
                )
                if complements:
                    basket_idx_set = set(basket_indices)
                    pid_to_catidx = {
                        str(self._catalogue.iloc[i]["product_id"]): i
                        for i in range(len(self._catalogue))
                    }
                    for comp in complements:
                        catidx = pid_to_catidx.get(comp["product_id"])
                        if catidx is not None and catidx not in basket_idx_set:
                            final_scores[catidx] = min(
                                float(final_scores[catidx]) * PAIRING_BOOST, 1.0
                            )
                            pairing_map[comp["product_id"]] = comp
            except Exception as exc:
                logger.warning(
                    "[ContentBased] recommend_personalised: pairing boost failed: %s", exc
                )

        excluded = self._get_excluded_catalogue_indices(user_id, user_row)
        if excluded or basket_indices:
            final_scores = final_scores.copy()
            if excluded:
                final_scores[list(excluded)] = -1.0
            if basket_indices:
                final_scores[basket_indices] = -1.0

        pool_idx = [
            int(i) for i in np.argsort(final_scores)[::-1]
            if final_scores[i] >= 0
        ][:3 * k]

        def _assign_primary_nutrient(cat_idx: int) -> "str | None":
            eligible = {
                col: w for col, w in effective_nutrition_weights.items()
                if w > 0.2 and col in self._col_idx
            }
            if not eligible:
                eligible = {
                    col: 1.0 for col in effective_nutrition_weights
                    if col in self._col_idx
                }
            best_axis: "str | None" = None
            best_val = -1.0
            for col in eligible:
                v = float(self._num_matrix[cat_idx, self._col_idx[col]])
                if v > best_val:
                    best_val, best_axis = v, col
            return best_axis

        selected_idx: list[int] = []
        deprioritised_cb: list[tuple[int, float]] = []
        covered_nutrients: set[str] = set()
        covered_families: set[str] = set()

        for idx in pool_idx:
            if len(selected_idx) >= k:
                break
            pn  = _assign_primary_nutrient(idx)
            fam = get_family(str(self._catalogue.iloc[idx].get("title", "")))
            sc  = float(final_scores[idx])
            nu_pen  = pn is not None and pn in covered_nutrients
            fam_pen = fam in covered_families
            if not nu_pen and not fam_pen:
                selected_idx.append(idx)
                if pn:
                    covered_nutrients.add(pn)
                covered_families.add(fam)
            else:
                if nu_pen:
                    sc *= NUTRIENT_OVERLAP_PENALTY_CB
                if fam_pen:
                    sc *= FAMILY_OVERLAP_PENALTY_CB
                deprioritised_cb.append((idx, sc))

        if len(selected_idx) < k:
            deprioritised_cb.sort(key=lambda x: -x[1])
            for idx, _ in deprioritised_cb[: k - len(selected_idx)]:
                selected_idx.append(idx)

        n_gap    = max(2, k // 5 + 1) if basket else 0
        n_normal = k - n_gap
        top_idx  = selected_idx[:n_normal]

        # Determine dominant signal for non-basket reason routing
        # Restrict to the 3 signal keys — the full weights dict may also contain
        # string-valued metadata keys (coverage_state, n_uncovered, …) that would
        # cause a str-vs-float TypeError if passed to max().
        _SIGNAL_KEYS   = ("taste", "nutrition", "environmental")
        dominant       = max(_SIGNAL_KEYS, key=weights.__getitem__)
        sorted_signals = sorted(_SIGNAL_KEYS, key=weights.__getitem__, reverse=True)
        second_signal  = sorted_signals[1] if len(sorted_signals) > 1 else None
        _SIGNAL_LABEL  = {
            "taste":         "taste profile",
            "nutrition":     "nutritional goals",
            "environmental": "environmental impact",
        }

        basket_was_used = bool(basket_indices)
        used_item_hints: set[str] = set()
        recs: list[dict] = []

        for rank, idx in enumerate(top_idx, start=1):
            row  = self._catalogue.iloc[idx]
            pid  = str(row["product_id"])
            name = str(row.get("title", pid))

            # ── Basket-aware reason routing ───────────────────
            if pid in pairing_map:
                comp = pairing_map[pid]
                r = comp["reason"].rstrip(".")
                reason_clause = r[0].lower() + r[1:] if r else "they complement each other"
                reason = (
                    f"{name} pairs well with your "
                    f"{comp['matched_basket_name']} — {reason_clause}."
                )
            elif basket_was_used and gap_fired:
                item_val_str = ""
                if weakest_col and weakest_col in self._col_idx:
                    raw_val = row.get(weakest_col)
                    if pd.notna(raw_val):
                        unit = _gwc.UNITS.get(weakest_col, "")
                        item_val_str = f"{float(raw_val):.1f}{unit}"
                if item_val_str:
                    reason = (
                        f"Your basket is currently low on {weakest_display} — "
                        f"this adds {item_val_str}/100g and complements your taste profile."
                    )
                else:
                    reason = (
                        f"Your basket is currently low on {weakest_display} — "
                        f"this complements your taste profile."
                    )
            elif basket_was_used and diversity_fired:
                reason = (
                    "A good complement to your basket — adds variety while "
                    "matching your taste preferences."
                )
            else:
                if dominant == "taste":
                    reason = self._generate_reason_might_like(idx, user_row, used_item_hints)
                elif dominant == "nutrition":
                    reason = self._generate_reason_nutritional_v3(idx, goal_weights, user_row)
                else:
                    reason = self._generate_reason_environmental(idx)
                if second_signal:
                    reason += f" Also scores well on {_SIGNAL_LABEL[second_signal]}."

            recs.append({
                "rank":             rank,
                "product_id":       pid,
                "product_name":     name,
                "section":          "Personalised",
                "score":            round(float(final_scores[idx]), 4),
                "reason":           reason,
                "taste_score":      round(float(taste_scores[idx]),     4),
                "nutrition_score":  round(float(nutrition_scores[idx]), 4),
                "env_score":        round(float(env_scores[idx]),       4),
                "taste_weight":     round(taste_weight, 4),
                "nutrition_weight": round(nutri_weight, 4),
                "env_weight":       round(env_weight,   4),
                "basket_adjusted":  basket_was_used,
                "personalised":     True,
            })

        # Gap-filling slots (only when basket was resolved)
        if n_gap and basket_indices:
            _already_pids = {r["product_id"] for r in recs}
            _basket_items = [
                {"product_id": str(self._catalogue.iloc[i]["product_id"])}
                for i in basket_indices
            ]
            _safe_user = user_row if user_row is not None else pd.Series(dtype=object)
            try:
                _gap_items = get_gap_filling_products(
                    _basket_items, self._catalogue, _safe_user,
                    _already_pids, n_gap,
                )
                for gi in _gap_items:
                    recs.append({
                        "rank":             len(recs) + 1,
                        "product_id":       gi["product_id"],
                        "product_name":     gi["product_name"],
                        "section":          "Nutritional Gap",
                        "score":            0.0,
                        "reason":           gi["reason"],
                        "gap_fill":         True,
                        "gap_nutrient":     gi["gap_nutrient"],
                        "taste_score":      0.0,
                        "nutrition_score":  0.0,
                        "env_score":        0.0,
                        "taste_weight":     round(taste_weight, 4),
                        "nutrition_weight": round(nutri_weight, 4),
                        "env_weight":       round(env_weight,   4),
                        "basket_adjusted":  True,
                        "personalised":     True,
                    })
            except Exception as exc:
                logger.warning("[CB] Gap-filling failed: %s", exc)

        self._print_recommendations("personalised", recs, user_id)
        return recs

    # ------------------------------------------------------------------
    # Human-readable output
    # ------------------------------------------------------------------

    def _print_recommendations(
        self, mode: str, recs: list[dict], user_id: Any
    ) -> None:
        """Print formatted recommendation list to stdout."""
        label = {
            "cold_start":   "Cold Start  (profile-based)",
            "with_history": "With Purchase History",
            "nutritional":  "Nutritional Goal Fit",
            "basket":       "Basket Complement",
            "personalised": "Personalised  (taste + nutrition + environment)",
        }.get(mode, mode)
        print(f"\n{'=' * 62}")
        print(f"  Content-Based Recommendations  |  {label}")
        print(f"  User: {user_id}")
        print(f"{'=' * 62}")
        for r in recs:
            _safe_print(
                f"  #{r['rank']:>2}  [{r['product_id']}]  {r['product_name']}"
                f"  (score: {r['score']})\n"
                f"        {r['reason']}"
            )
        if not recs:
            print("  (no recommendations returned)")
        print(f"{'=' * 62}\n")


# ------------------------------------------------------------------
# Stand-alone test — run with: python baselines/content_based.py
# ------------------------------------------------------------------

if __name__ == "__main__":
    import os
    logging.basicConfig(level=logging.INFO)

    _BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _CATALOGUE = os.path.join(_BASE, "data", "clean", "amanda_products_clean.xlsx")
    _USERS = os.path.join(_BASE, "data", "clean", "amanda_users_clean.xlsx")

    rec = ContentBasedRecommender(_CATALOGUE, _USERS)

    _users_df = pd.read_excel(_USERS)
    _first_user: Any = 0
    for _col in ("user_id", "id", "ID", "User_id", "userId"):
        if _col in _users_df.columns:
            _first_user = _users_df[_col].iloc[0]
            break

    print(f"\nRunning content-based examples for user: {_first_user!r}\n")

    # --- Personalised: cold start (no history) ---
    print(">>> recommend() — personalised, cold start")
    rec.recommend(_first_user, k=5)

    # --- Personalised: with history ---
    print(">>> recommend() — personalised, with history")
    rec.recommend(_first_user, k=5, history=["Banana", "Spinach", "Lemon"])

    # --- Basket-aware personalised (basket triggers complement logic internally) ---
    print(">>> recommend() — basket-aware personalised")
    rec.recommend(_first_user, k=5, basket=["Banana", "Spinach"])