"""
Content-based filtering baseline for Amanda (fruits & vegetables shop).

Two modes, detected automatically:
  cold_start   — no purchase history; ranks by user profile text + nutritional balance
  with_history — purchase history present; averages history feature vectors and finds
                 the most similar catalogue products the user has not yet bought
"""
from __future__ import annotations

import logging
import re
import sys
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
from baselines import goal_weights_cache as _gwc
from baselines.utils import _safe_print, _col_norm

logger = logging.getLogger(__name__)

# Similarity weights
# cold_start  : TEXT(1.0)
# with_history: TEXT(0.35) + HISTORY_NUM(0.65)
_TEXT_WEIGHT_COLD   = 1.00
_TEXT_WEIGHT        = 0.35
_HISTORY_NUM_WEIGHT = 0.65
_GOAL_WEIGHT        = 0.00
_GOAL_WEIGHT_COLD   = 0.00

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
    # common column names in amanda_users_clean.xlsx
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
    # Micronutrient axes (used by nutritional mode only)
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
# How each nutritional dimension contributes to a generic "healthy" baseline score
_NUTRITION_WEIGHTS = {
    "proteins_per_100g":      0.30,
    "fiber_per_100g":         0.40,
    "sugars_per_100g":       -0.15,
    "salt_per_100g":         -0.15,
}


class ContentBasedRecommender:
    """
    Content-based recommender using TF-IDF text similarity and
    normalised nutritional cosine similarity.
    """

    def __init__(
        self, catalogue_path: str, users_path: str, pairings_path: str = ""
    ) -> None:
        """Initialise recommender by loading catalogue, users, and optional pairings."""
        self._catalogue = self._load_catalogue(catalogue_path)
        self._users = pd.read_excel(users_path)
        self._active_num_cols = [c for c in _NUM_COLS if c in self._catalogue.columns]
        self._tfidf_vec, self._tfidf_matrix = self._build_text_features()
        self._scaler, self._num_matrix = self._build_numerical_features()
        self._col_idx = {c: i for i, c in enumerate(self._active_num_cols)}
        # Catalogue TF-IDF centroid — used as text signal when no user profile is available
        self._tfidf_centroid = np.asarray(self._tfidf_matrix.mean(axis=0))
        # Flavour pairing cache — auto-detected at standard path if not given
        _ppath = pairings_path or str(
            Path(catalogue_path).parent.parent / "processed" / "flavour_pairings.json"
        )
        self._pairings = load_pairings(_ppath)
        if self._pairings:
            logger.info("Loaded flavour pairings for %d products.", len(self._pairings))
        self._report_column_detection()
        for col in _MICRO_COLS:
            if col not in self._catalogue.columns:
                logger.warning("Micronutrient column '%s' not in catalogue — skipped.", col)
        _cache_path = str(Path(__file__).parent / "goal_weights_cache.json")
        self._goal_weights_cache = _gwc.load_or_rebuild(_cache_path, self._users)
        try:
            self._constraint_filter: ConstraintFilter | None = ConstraintFilter(
                self._catalogue, self._users
            )
        except Exception as exc:
            logger.warning("ConstraintFilter init failed: %s — pre-filtering disabled.", exc)
            self._constraint_filter = None
        if "price" in self._catalogue.columns:
            self._prices = self._catalogue["price"].fillna(0.0).values.astype(float)
        else:
            logger.warning("'price' column missing from catalogue — basket prices will be 0.0.")
            self._prices = np.zeros(len(self._catalogue))

    # ------------------------------------------------------------------
    # Loading & feature building
    # ------------------------------------------------------------------

    def _load_catalogue(self, path: str) -> pd.DataFrame:
        """Load catalogue from Excel and assign P-format product IDs."""
        df = pd.read_excel(path)
        df.insert(0, "product_id", [f"P{i + 1:04d}" for i in range(len(df))])
        return df.reset_index(drop=True)

    def _build_text_features(self):
        """Build TF-IDF matrix over text catalogue columns."""
        cols = [c for c in _TEXT_COLS if c in self._catalogue.columns]
        docs = (
            self._catalogue[cols]
            .fillna("")
            .apply(lambda row: " ".join(str(v) for v in row), axis=1)
        )
        vec = TfidfVectorizer(min_df=1, stop_words="english")
        matrix = vec.fit_transform(docs)
        return vec, matrix

    def _build_numerical_features(self):
        """Build min-max scaled numerical feature matrix from nutritional columns."""
        if not self._active_num_cols:
            return None, np.zeros((len(self._catalogue), 1))
        data = self._catalogue[self._active_num_cols].fillna(0).values.astype(float)
        scaler = MinMaxScaler()
        return scaler, scaler.fit_transform(data)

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
        mode: str = "home",
        k: int = 10,
        history: list[str] | None = None,
    ) -> list[dict]:
        """
        Return up to k recommendations, auto-selecting cold_start or with_history.

        Parameters
        ----------
        user_id : id value or integer row index in users.xlsx
        mode    : ignored — routing is automatic based on history presence
        k       : number of recommendations
        history : explicit list of purchased product titles (overrides users.xlsx)
        """
        user_row = self._get_user(user_id)
        purchase_history = history or self._parse_history(user_row)
        print(f"[DEBUG content_based.recommend] user={user_id}, history_arg={history!r}, resolved={purchase_history!r}")

        goal_weights = self._resolve_goal_weights(user_row)
        logger.debug("Nutritional goal weights: %s", goal_weights)

        if purchase_history:
            recs = self._recommend_with_history(user_row, purchase_history, k)
            mode_label = "with_history"
        else:
            recs = self._recommend_cold_start(user_row, k)
            mode_label = "cold_start"

        self._print_recommendations(mode_label, recs, user_id)
        return recs

    def recommend_nutritional(self, user_id: Any, k: int = 10) -> list[dict]:
        """
        Return top-k products ranked by a weighted nutritional score.
        Hard constraint violations and dislikes are excluded before ranking.
        Reason strings cite the nutrients most relevant to the user's specific goals.
        """
        user_row     = self._get_user(user_id)
        goal_weights = self._get_goal_weights_for_user(user_id, user_row)
        logger.debug("Nutritional goal weights: %s", goal_weights)

        scores = self._nutrition_score_v2(goal_weights)

        # Pre-filter: set excluded products to -1 so they sort last
        excluded = self._get_excluded_catalogue_indices(user_id, user_row)
        if excluded:
            scores = scores.copy()
            scores[list(excluded)] = -1.0

        sorted_idx = np.argsort(scores)[::-1]
        top_idx = [int(i) for i in sorted_idx if scores[i] >= 0][:k]

        recs = []
        for rank, idx in enumerate(top_idx, start=1):
            row  = self._catalogue.iloc[idx]
            pid  = str(row["product_id"])
            name = str(row.get("title", pid))
            recs.append({
                "rank":         rank,
                "product_id":   pid,
                "product_name": name,
                "section":      "Best Nutritional Fit",
                "score":        round(float(scores[idx]), 4),
                "reason":       self._generate_reason_nutritional_v3(idx, goal_weights, user_row),
            })

        self._print_recommendations("nutritional", recs, user_id)
        return recs

    def get_candidates(self, user_id: Any, k: int = 10) -> list[dict]:
        """Return top-k candidate products for user_id using cold-start scoring."""
        return self.recommend(user_id, k=k)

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
            except Exception:
                # Fall through to direct dislike matching below
                pass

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
        """Weighted sum across all goal axes, normalized to [0, 1]."""
        score = np.zeros(len(self._catalogue))
        for col, w in goal_weights.items():
            if col in self._col_idx:
                score += w * self._num_matrix[:, self._col_idx[col]]
        lo, hi = score.min(), score.max()
        return (score - lo) / (hi - lo + 1e-9)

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
            if w >= 0.6:
                if normed > 0:  # skip axes where product has none of this nutrient
                    meaningful.append((col, True, normed))
            elif w <= -0.4:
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
        qualifying = [(col, v) for col, v in pos_axes if v >= 0.6]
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

    def create_basket(self, user_id: Any, max_price: float) -> dict:
        """
        Build a budget-constrained shopping basket using nutritional goal scoring.

        Returns {"products": [...], "total_price": float, "budget_used_pct": float}
        Strategy (maximise / minimise / fixed_6) is derived from the user's main_goal.
        """
        user_row     = self._get_user(user_id)
        goal_weights = self._get_goal_weights_for_user(user_id, user_row)
        scores       = self._nutrition_score_v2(goal_weights)
        strategy     = _gwc.basket_strategy(user_row)

        excluded = self._get_excluded_catalogue_indices(user_id, user_row)
        if excluded:
            scores = scores.copy()
            scores[list(excluded)] = -1.0

        sorted_idx   = [int(i) for i in np.argsort(scores)[::-1] if scores[i] >= 0]
        target_count = {"maximise": None, "minimise": 3, "fixed_6": 6}[strategy]

        products: list[dict] = []
        total = 0.0
        for idx in sorted_idx:
            if target_count is not None and len(products) >= target_count:
                break
            price = float(self._prices[idx])
            if total + price > max_price:
                continue
            row  = self._catalogue.iloc[idx]
            pid  = str(row["product_id"])
            name = str(row.get("title", pid))
            products.append({
                "product_id":   pid,
                "product_name": name,
                "price":        round(price, 2),
                "reason":       self._generate_reason_nutritional_v3(idx, goal_weights, user_row),
            })
            total += price

        budget_pct = round(total / max_price * 100, 1) if max_price > 0 else 0.0
        return {
            "products":        products,
            "total_price":     round(total, 2),
            "budget_used_pct": budget_pct,
        }

    def recommend_basket(self, basket: list[str], k: int = 5) -> list[dict]:
        """
        Return up to k products that complement the given basket.

        Primary source: flavour pairing cache (LLM-generated reasons).
        Fallback / top-up: TF-IDF vector similarity if cache returns fewer than k results.

        Parameters
        ----------
        basket : list of product title strings already in the basket
        k      : number of recommendations to return
        """
        if not basket:
            return []

        basket_ids = self._titles_to_ids(basket)
        basket_set = set(basket_ids)
        recs: list[dict] = []

        # ── Primary: pairing cache ────────────────────────────────────────
        if self._pairings:
            hits = get_complements(basket_ids, self._pairings, self._catalogue, k=k)
            for rank, hit in enumerate(hits, start=1):
                rows = self._catalogue[self._catalogue["product_id"] == hit["product_id"]]
                if rows.empty:
                    continue
                row = rows.iloc[0]
                product_name = str(row.get("title", hit["product_id"]))
                r = hit["reason"].rstrip(".")
                reason_clause = r[0].lower() + r[1:] if r else "they complement each other"
                recs.append({
                    "rank":         rank,
                    "product_id":   hit["product_id"],
                    "product_name": product_name,
                    "section":      "Pairs Well",
                    "score":        0.0,
                    "reason":       (
                        f"{product_name} pairs well with your "
                        f"{hit['matched_basket_name']} — {reason_clause}."
                    ),
                })

        # ── Fallback / supplement: TF-IDF vector similarity ──────────────
        if len(recs) < k:
            already   = {r["product_id"] for r in recs} | basket_set
            needed    = k - len(recs)
            start_rank = len(recs) + 1

            basket_indices = self._match_history(basket)
            if basket_indices:
                avg_vec = np.asarray(self._tfidf_matrix[basket_indices].mean(axis=0))
                scores  = cosine_similarity(avg_vec, self._tfidf_matrix).flatten()
            else:
                query_vec = self._tfidf_vec.transform([" ".join(basket)])
                scores    = cosine_similarity(query_vec, self._tfidf_matrix).flatten()

            if "product_id" in self._catalogue.columns:
                for i, pid in enumerate(self._catalogue["product_id"].astype(str)):
                    if pid in already:
                        scores[i] = -1.0

            top_idx    = np.argsort(scores)[::-1][:needed]
            bname      = basket[0] if basket else "your basket"
            for rank, idx in enumerate(top_idx, start=start_rank):
                row  = self._catalogue.iloc[idx]
                pid  = str(row.get("product_id", f"P{idx:04d}"))
                name = str(row.get("title", pid))
                recs.append({
                    "rank":         rank,
                    "product_id":   pid,
                    "product_name": name,
                    "section":      "Pairs Well",
                    "score":        round(float(scores[idx]), 4),
                    "reason":       f"{name} complements your basket well.",
                })

        for i, r in enumerate(recs, start=1):
            r["rank"] = i

        self._print_recommendations("basket", recs, basket)
        return recs

    def _titles_to_ids(self, titles: list[str]) -> list[str]:
        """Map product title strings to product_id strings using the catalogue."""
        if "title" not in self._catalogue.columns or "product_id" not in self._catalogue.columns:
            return []
        cat_titles = self._catalogue["title"].str.lower().str.strip()
        ids: list[str] = []
        for t in titles:
            tl = t.lower().strip()
            exact = self._catalogue[cat_titles == tl]
            if not exact.empty:
                ids.append(str(exact.iloc[0]["product_id"]))
                continue
            partial = self._catalogue[cat_titles.str.contains(tl, regex=False)]
            if not partial.empty:
                ids.append(str(partial.iloc[0]["product_id"]))
        return ids

    # ------------------------------------------------------------------
    # Cold-start: profile text similarity + nutritional balance
    # ------------------------------------------------------------------

    def _recommend_cold_start(self, user_row: pd.Series | None, k: int) -> list[dict]:
        """Score catalogue by profile text similarity; fall back to centroid if no profile."""
        query = self._user_text_query(user_row)
        if query.strip():
            # User profile text found — score by similarity to user's stated preferences
            query_vec = self._tfidf_vec.transform([query])
            text_scores = cosine_similarity(query_vec, self._tfidf_matrix).flatten()
        else:
            # No profile text available — score by proximity to the catalogue centroid.
            # Products closest to the "average" product description are the most broadly
            # relevant for a new user with no stated preferences.
            text_scores = cosine_similarity(
                self._tfidf_centroid, self._tfidf_matrix
            ).flatten()

        goal_scores = self._nutrition_goal_score(user_row)
        scores = _TEXT_WEIGHT_COLD * text_scores + _GOAL_WEIGHT_COLD * goal_scores

        top_idx = np.argsort(scores)[::-1][:k]
        return self._indices_to_recs(top_idx, scores, section="Based on Your Profile", user_row=user_row)

    # ------------------------------------------------------------------
    # With history: average feature vector -> nearest neighbours
    # ------------------------------------------------------------------

    def _recommend_with_history(
        self,
        user_row: pd.Series | None,
        history: list[str],
        k: int,
    ) -> list[dict]:
        """Score catalogue by blended (user profile + history average) feature vectors."""
        print(f"[DEBUG content_based] history ({len(history)} items): {history!r}")
        hist_indices = self._match_history(history)
        print(f"[DEBUG content_based] matched {len(hist_indices)}/{len(history)} items in catalogue")

        if not hist_indices:
            # History items not in catalogue — degrade gracefully to cold start
            return self._recommend_cold_start(user_row, k)

        hist_set = set(hist_indices)

        # Blend user profile text with history text average (60/40)
        hist_text_avg = np.asarray(self._tfidf_matrix[hist_indices].mean(axis=0))
        user_query = self._user_text_query(user_row)
        if user_query.strip():
            user_text_arr = np.asarray(self._tfidf_vec.transform([user_query]).todense())
            blended_text  = 0.6 * user_text_arr + 0.4 * hist_text_avg
        else:
            blended_text = hist_text_avg
        text_scores = cosine_similarity(blended_text, self._tfidf_matrix).flatten()

        avg_num = self._num_matrix[hist_indices].mean(axis=0, keepdims=True)
        num_scores = cosine_similarity(avg_num, self._num_matrix).flatten()

        goal_scores = self._nutrition_goal_score(user_row)

        scores = (_TEXT_WEIGHT * text_scores
                  + _HISTORY_NUM_WEIGHT * num_scores
                  + _GOAL_WEIGHT * goal_scores)
        scores[list(hist_set)] = -1.0  # exclude already-bought products

        top_idx = np.argsort(scores)[::-1][:k]
        return self._indices_to_recs(
            top_idx, scores, section="Similar to Your Purchases", user_row=user_row,
            history=history,
        )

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

    def _resolve_goal_weights(self, user_row: pd.Series | None) -> dict:
        """Parse user profile and return the nutritional dimension weights to apply."""
        weights = dict(_NUTRITION_WEIGHTS)

        goal_text = ""
        if user_row is not None:
            for col in user_row.index:
                if _col_norm(col) in _NUTRITION_COLS and pd.notna(user_row[col]):
                    goal_text += " " + str(user_row[col]).lower()

        if any(k in goal_text for k in ("protein", "muscle", "strength")):
            weights["proteins_per_100g"] = 0.50
        if any(k in goal_text for k in ("fibre", "fiber", "digest", "gut")):
            weights["fiber_per_100g"] = 0.55
        if any(k in goal_text for k in ("weight loss", "calorie", "low cal", "diet")):
            weights["fiber_per_100g"]       = max(weights.get("fiber_per_100g", 0), 0.35)
            weights["energy_kcal_per_100g"] = -0.20
        if any(k in goal_text for k in ("low sugar", "sugar", "diabet")):
            weights["sugars_per_100g"] = -0.30
        if any(k in goal_text for k in ("low salt", "sodium", "blood pressure", "hypertension")):
            weights["salt_per_100g"] = -0.30

        return weights

    def _nutrition_goal_score(self, user_row: pd.Series | None) -> np.ndarray:
        """Compute per-product nutritional goal scores from the user's profile weights."""
        weights = self._resolve_goal_weights(user_row)
        score = np.zeros(len(self._catalogue))
        for col, w in weights.items():
            if col in self._col_idx:
                score += w * self._num_matrix[:, self._col_idx[col]]
        lo, hi = score.min(), score.max()
        return (score - lo) / (hi - lo + 1e-9)

    def _match_history(self, history: list[str]) -> list[int]:
        """Map product name strings to catalogue row indices."""
        if "title" not in self._catalogue.columns:
            return []
        titles = self._catalogue["title"].str.lower().str.strip()
        indices = []
        for item in history:
            item_l = item.lower().strip()

            # 1. Exact title match
            exact = self._catalogue.index[titles == item_l].tolist()
            if exact:
                indices.append(exact[0])
                print(f"[DEBUG content_based._match_history] '{item}' -> exact title match (row {exact[0]})")
                continue

            # 2. Partial match: catalogue title contains the full item string
            partial = self._catalogue.index[
                titles.str.contains(item_l, na=False, regex=False)
            ].tolist()
            if partial:
                indices.append(partial[0])
                print(f"[DEBUG content_based._match_history] '{item}' -> partial title match (row {partial[0]})")
                continue

            # 3. First-word match: fruit/veg type (handles "melon bio - espagne" -> "melon …")
            first_word = item_l.split()[0] if item_l.split() else ""
            if first_word and len(first_word) > 2:
                fw = self._catalogue.index[
                    titles.str.startswith(first_word, na=False)
                ].tolist()
                if fw:
                    indices.append(fw[0])
                    print(f"[DEBUG content_based._match_history] '{item}' -> first-word match '{first_word}' (row {fw[0]})")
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
                    print(f"[DEBUG content_based._match_history] '{item}' -> product_id match '{norm_pid}' (row {pid_rows[0]})")
                    continue

            print(f"[DEBUG content_based._match_history] '{item}' -> NO MATCH")
        return indices

    def _pick_history_match(self, idx: int, history: list[str]) -> str:
        """Return the most relevant history item for this catalogue row (by type/tags match)."""
        row = self._catalogue.iloc[idx]
        prod_text = " ".join(
            str(row.get(f, "") or "").lower()
            for f in ("type", "tags", "ciqual_group", "title")
        )
        for item in history:
            if item.lower().strip() in prod_text:
                return item
        return history[0]

    def _generate_reason_nutritional(self, idx: int) -> str:
        """Generic nutritional reason for catalogue rows when no user profile is available."""
        highlight = {
            "fiber_per_100g":       "high in fibre",
            "proteins_per_100g":    "a good protein source",
            "sugars_per_100g":      "naturally sweet (low added sugar needed)",
            "energy_kcal_per_100g": "energy-dense",
        }
        best_label, best_normed = None, -1.0
        for col, label in highlight.items():
            if col in self._col_idx:
                val = self._num_matrix[idx, self._col_idx[col]]
                if val > best_normed:
                    best_normed, best_label = val, label

        if best_label:
            raw_col = next(c for c, l in highlight.items() if l == best_label)
            raw_val = self._catalogue.iloc[idx].get(raw_col, None)
            suffix = f" ({raw_val:.1f} per 100 g)" if pd.notna(raw_val) else ""
            return f"Recommended because it is {best_label}{suffix}, aligning with your nutritional goals."

        tags = str(self._catalogue.iloc[idx].get("tags", "") or
                   self._catalogue.iloc[idx].get("type", "unknown"))
        return f"Recommended based on content similarity ({tags.split(',')[0].strip()})."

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
            return "This is a popular choice among customers with a similar profile."

        lang = "fr" if any(c in _fr_chars for c in pref_clause) else "en"

        # Item-specific second half: consumption_text -> short_description ->
        # recommendation_tags -> title+type. Deduplicate across items in the same list.
        item_title = _ifield("title")
        item_type  = _ifield("type")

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

    def _indices_to_recs(
        self,
        indices: np.ndarray,
        scores: np.ndarray,
        section: str,
        user_row: "pd.Series | None" = None,
        history: "list[str] | None" = None,
    ) -> list[dict]:
        """Convert catalogue row indices to recommendation dicts."""
        recs = []
        used_item_hints: set[str] = set()
        for rank, idx in enumerate(indices, start=1):
            row = self._catalogue.iloc[idx]
            if user_row is not None and section != "Best Nutritional Fit":
                reason = self._generate_reason_might_like(idx, user_row, used_item_hints)
                if history and section == "Similar to Your Purchases":
                    hist_item = self._pick_history_match(int(idx), history)
                    reason += f" You've also bought {hist_item} before — this pairs naturally with it."
            else:
                reason = self._generate_reason_nutritional(idx)
            recs.append({
                "rank":         rank,
                "product_id":   str(row["product_id"]),
                "product_name": str(row.get("title", row["product_id"])),
                "section":      section,
                "score":        round(float(scores[idx]), 4),
                "reason":       reason,
            })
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

    # --- Cold start: no history ---
    print(">>> Cold start (no history)")
    rec.recommend(_first_user, k=5)

    # --- With history ---
    print(">>> With purchase history")
    rec.recommend(_first_user, k=5, history=["Banana", "Spinach", "Lemon"])
