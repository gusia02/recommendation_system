"""
User-based collaborative filtering baseline for Amanda (fruits & vegetables shop).

Two modes, detected automatically:
  cold_start   — no purchase history; recommends popular items ranked by nutritional goals
  with_history — finds users with similar purchase histories and recommends what they
                 bought that the target user has not, blended with nutritional goals

Nutritional goals are a mandatory component in both modes.
"""
from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).parent.parent))
from Phase1.pairings.pairing_filter import load_pairings, get_complements
from Phase1.constraints.filter import ConstraintFilter
from baselines import goal_weights_cache as _gwc
from baselines.utils import _safe_print, _col_norm

logger = logging.getLogger(__name__)

# Score weights
# cold_start  : POPULARITY(1.0)
# with_history: CF(1.0)
_CF_WEIGHT         = 1.00
_GOAL_WEIGHT       = 0.00
_POPULARITY_WEIGHT = 1.00
_GOAL_WEIGHT_COLD  = 0.00

# Users column buckets — matched after normalisation (lowercase, spaces→underscores)
_HISTORY_COLS = {
    "purchase_history", "last_purchases", "history", "bought", "orders",
    "purchases", "past_purchases", "bought_items", "order_history",
}
_NUTRITION_COLS = {
    "nutritional_goals", "nutrition_goals", "health_goals", "caloric_target",
    "calorie_target", "protein_target", "fiber_target", "nutrient_needs",
    "health_conditions", "bmi", "activity_level", "goal", "diet_goal",
    "dietary_goal", "health_target", "nutrition", "nutritional_profile",
}

# Catalogue nutritional columns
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
# Generic nutritional goal defaults (overridden by user profile keywords)
_DEFAULT_GOAL_WEIGHTS = {
    "proteins_per_100g":  0.30,
    "fiber_per_100g":     0.40,
    "sugars_per_100g":   -0.15,
    "salt_per_100g":     -0.15,
}


class CollaborativeFilteringRecommender:
    """User-based CF recommender with nutritional goal blending."""

    def __init__(
        self,
        catalogue_path: str,
        users_path: str,
        history_path: str = "",
        pairings_path: str = "",
    ) -> None:
        """Initialise recommender by loading catalogue, users, history, and optional pairings."""
        self._catalogue = self._load_catalogue(catalogue_path)
        self._users = pd.read_excel(users_path)
        self._history_path = history_path
        self._active_num_cols = [c for c in _NUM_COLS if c in self._catalogue.columns]
        self._scaler, self._num_matrix = self._build_numerical_features()
        self._col_idx = {c: i for i, c in enumerate(self._active_num_cols)}
        # User-item binary matrix, product title list, uid→row, hist title→prod_id, hist title→catalogue name
        (
            self._user_item_matrix,
            self._product_titles,
            self._uid_to_matrix_row,
            self._hist_title_to_pid,
            self._hist_title_to_cat_name,
        ) = self._build_user_item_matrix()
        self._popularity = self._user_item_matrix.sum(axis=0)  # (n_products,)
        # Per-user purchase history map: user_id → [product_title, ...]
        self._user_history_map: dict[str, list[str]] = self._load_history_map(history_path)
        if self._user_history_map:
            logger.info("Loaded purchase history for %d users.", len(self._user_history_map))
        # Nutritional distinctiveness — used as popularity proxy when no history data exists
        self._nutritional_distinctiveness = self._build_nutritional_distinctiveness()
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
        self._goal_weight_matrix = self._build_goal_weight_matrix()
        if "price" in self._catalogue.columns:
            self._prices = self._catalogue["price"].fillna(0.0).values.astype(float)
        else:
            logger.warning("'price' column missing from catalogue — basket prices will be 0.0.")
            self._prices = np.zeros(len(self._catalogue))
        try:
            self._constraint_filter: ConstraintFilter | None = ConstraintFilter(
                self._catalogue, self._users
            )
        except Exception as exc:
            logger.warning("ConstraintFilter init failed: %s — pre-filtering disabled.", exc)
            self._constraint_filter = None

    # ------------------------------------------------------------------
    # Loading & feature building
    # ------------------------------------------------------------------

    def _load_catalogue(self, path: str) -> pd.DataFrame:
        """Load catalogue from Excel and assign P-format product IDs."""
        df = pd.read_excel(path)
        df.insert(0, "product_id", [f"P{i + 1:04d}" for i in range(len(df))])
        return df.reset_index(drop=True)

    def _build_numerical_features(self):
        """Build min-max scaled numerical feature matrix from nutritional columns."""
        if not self._active_num_cols:
            return None, np.zeros((len(self._catalogue), 1))
        data = self._catalogue[self._active_num_cols].fillna(0).values.astype(float)
        scaler = MinMaxScaler()
        return scaler, scaler.fit_transform(data)

    def _build_user_item_matrix(self) -> tuple[np.ndarray, list[str], dict, dict, dict]:
        """Build binary (n_users × n_products) matrix from purchase history.

        When a history file is available the product columns come from the history
        file's own product titles (not the clean catalogue) so all 350 users and
        all purchased products are represented regardless of catalogue title mismatches.
        Returns (matrix, product_titles, uid_to_matrix_row, hist_title_to_pid, hist_title_to_cat_name).
        """
        def _norm_pid(pid: str) -> str:
            """Normalise prod_019 → P0019; leave P-format IDs unchanged."""
            s = str(pid).strip()
            if s.lower().startswith("prod_"):
                try:
                    return f"P{int(s[5:]):04d}"
                except ValueError:
                    pass
            return s

        if self._history_path and os.path.exists(self._history_path):
            hist_df = pd.read_excel(self._history_path)

            # Normalise product IDs to P-format so they match the catalogue
            hist_df["product_id"] = hist_df["product_id"].astype(str).apply(_norm_pid)
            hist_df["_title_lower"] = hist_df["product_title"].str.lower().str.strip()

            # Product space = all unique history titles (sorted for stability)
            product_titles = sorted(hist_df["_title_lower"].unique().tolist())
            title_to_idx = {t: i for i, t in enumerate(product_titles)}

            # title → normalised prod_id (P-format)
            title_to_pid: dict[str, str] = (
                hist_df[["product_id", "_title_lower"]]
                .drop_duplicates("_title_lower")
                .set_index("_title_lower")["product_id"]
                .astype(str)
                .to_dict()
            )

            # title → catalogue product name, joined by P-format product_id
            cat_id_to_name: dict[str, str] = {}
            if "product_id" in self._catalogue.columns and "title" in self._catalogue.columns:
                cat_id_to_name = (
                    self._catalogue[["product_id", "title"]]
                    .drop_duplicates("product_id")
                    .set_index("product_id")["title"]
                    .to_dict()
                )
            title_to_cat_name: dict[str, str] = {
                t: cat_id_to_name.get(pid, "")
                for t, pid in title_to_pid.items()
            }
            n_matched = sum(1 for v in title_to_cat_name.values() if v)
            logger.info(
                "Product ID normalisation: %d/%d history titles matched to catalogue names.",
                n_matched, len(title_to_pid),
            )
            sample = [(t, pid, title_to_cat_name[t]) for t, pid in title_to_pid.items() if title_to_cat_name.get(t)][:5]
            for t, pid, name in sample:
                logger.debug("  %s  %r  %r", pid, t[:35], name)

            all_user_ids = hist_df["user_id"].astype(str).unique().tolist()
            uid_to_row: dict[str, int] = {uid: i for i, uid in enumerate(all_user_ids)}

            hist_df["_cat_idx"] = hist_df["_title_lower"].map(title_to_idx).astype(int)
            hist_df["_user_idx"] = hist_df["user_id"].astype(str).map(uid_to_row).astype(int)

            matrix = np.zeros((len(all_user_ids), len(product_titles)), dtype=np.float32)
            matrix[hist_df["_user_idx"].values, hist_df["_cat_idx"].values] = 1.0

            return matrix, product_titles, uid_to_row, title_to_pid, title_to_cat_name

        # No history file — fall back to clean catalogue product space
        if "title" not in self._catalogue.columns:
            return np.zeros((len(self._users), 0)), [], {}, {}, {}

        product_titles = self._catalogue["title"].str.lower().str.strip().tolist()
        title_to_idx = {t: i for i, t in enumerate(product_titles)}
        uid_to_row = {}
        matrix = np.zeros((len(self._users), len(product_titles)), dtype=np.float32)
        for u_idx, (_, user_row) in enumerate(self._users.iterrows()):
            for item in self._parse_history(user_row):
                item_l = item.lower().strip()
                if item_l in title_to_idx:
                    matrix[u_idx, title_to_idx[item_l]] = 1.0
                else:
                    for cat_title, p_idx in title_to_idx.items():
                        if item_l in cat_title:
                            matrix[u_idx, p_idx] = 1.0
                            break
        return matrix, product_titles, uid_to_row, {}, {}

    def _build_nutritional_distinctiveness(self) -> np.ndarray:
        """
        Score each product by how far its nutritional profile is from the catalogue mean.
        Used as a popularity fallback when no user history data is available — CF then
        surfaces nutritionally unusual / interesting items rather than random ones.
        This signal is fundamentally different from content-based text centrality.
        """
        if self._num_matrix.shape[1] == 0:
            return np.ones(len(self._catalogue)) / len(self._catalogue)
        mean_nutrition = self._num_matrix.mean(axis=0, keepdims=True)
        dist = np.sqrt(((self._num_matrix - mean_nutrition) ** 2).sum(axis=1))
        hi = dist.max()
        return dist / (hi + 1e-9)

    def _report_column_detection(self) -> None:
        """Log which user DataFrame columns were matched to history/nutrition buckets."""
        hist = [c for c in self._users.columns if _col_norm(c) in _HISTORY_COLS]
        nutr = [c for c in self._users.columns if _col_norm(c) in _NUTRITION_COLS]
        n_matrix_users = self._user_item_matrix.shape[0]
        n_with_history = int((self._user_item_matrix.sum(axis=1) > 0).sum())
        logger.info(
            "columns matched — history: %s | nutrition: %s | users with history: %d/%d",
            hist or "(none)", nutr or "(none)", n_with_history, n_matrix_users,
        )
        if n_with_history < 20:
            logger.warning(
                "Only %d users have purchase history data. "
                "Collaborative filtering has insufficient signal at this scale "
                "(recommend >= 20 users for reliable neighbour similarity).",
                n_with_history,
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
        n_neighbours: int = 20,
    ) -> list[dict]:
        """
        Return up to k recommendations.

        Parameters
        ----------
        user_id      : id value or integer row index in users.xlsx
        mode         : ignored — routing is automatic based on history presence
        k            : number of recommendations
        history      : explicit purchase list (overrides users.xlsx)
        n_neighbours : number of similar users to consider (with_history only)
        """
        user_row = self._get_user(user_id)
        # Stored history from the history file (authoritative)
        stored = self._get_stored_history(user_row)
        if history:
            # Merge: stored items first, then any extras passed at query time
            seen = {t.lower().strip() for t in stored}
            extra = [t for t in history if t.lower().strip() not in seen]
            purchase_history = stored + extra
        else:
            purchase_history = stored or self._parse_history(user_row)

        goal_weights = self._resolve_goal_weights(user_row)
        logger.debug("Nutritional goal weights: %s", goal_weights)

        if purchase_history:
            recs = self._recommend_with_history(
                user_row, purchase_history, k, n_neighbours
            )
            mode_label = "with_history"
        else:
            recs = self._recommend_cold_start(user_row, k)
            mode_label = "cold_start"

        self._print_recommendations(mode_label, recs, user_id)
        return recs

    def recommend_basket(self, basket: list[str], k: int = 5) -> list[dict]:
        """
        Return up to k products frequently co-purchased alongside the basket items,
        with reasons drawn from the flavour pairing cache where available.

        Parameters
        ----------
        basket : list of product title strings already in the basket
        k      : number of recommendations to return
        """
        if not basket:
            return []

        basket_ids  = self._titles_to_ids(basket)
        basket_vec  = self._history_to_vector(basket)
        basket_indices = [i for i, v in enumerate(basket_vec) if v > 0]
        basket_set  = set(basket_ids)
        has_data    = bool(self._popularity.sum() > 0)

        # ── Co-purchase scoring ───────────────────────────────────────────
        if basket_indices and self._user_item_matrix.shape[1] > 0 and has_data:
            overlap      = self._user_item_matrix[:, basket_indices].sum(axis=1)
            user_weights = overlap / (len(basket_indices) + 1e-9)
            co_scores    = user_weights @ self._user_item_matrix
            co_scores    = self._align_to_catalogue(co_scores)
        else:
            co_scores = self._nutritional_distinctiveness.copy()

        for i in basket_indices:
            if i < len(co_scores):
                co_scores[i] = -1.0

        top_idx = np.argsort(co_scores)[::-1][:k]
        bname   = basket[0] if basket else "your basket"

        recs: list[dict] = []
        for rank, idx in enumerate(top_idx, start=1):
            row      = self._catalogue.iloc[idx]
            pid      = str(row.get("product_id", f"P{idx:04d}"))
            rec_name = str(row.get("title", pid))

            # ── Reason: pairing cache first, fallback second ──────────────
            reason = self._pairing_reason_for(pid, basket_ids, basket)
            if reason is None:
                reason = f"Customers who bought {bname} also frequently bought this."

            recs.append({
                "rank":         rank,
                "product_id":   pid,
                "product_name": rec_name,
                "section":      "Pairs Well",
                "score":        round(float(co_scores[idx]), 4),
                "reason":       reason,
            })

        self._print_recommendations("basket", recs, basket)
        return recs

    def recommend_nutritional(self, user_id: Any, k: int = 10) -> list[dict]:
        """
        Goal-weight cosine similarity recommendations.

        1. Compute cosine similarity between the current user's goal weight vector
           and every history user's goal weight vector.
        2. Take the top-10 most similar users as neighbours.
        3. Recommend products those neighbours bought most frequently that the
           current user has not bought.

        Reason template:
          'Customers with similar nutritional goals frequently buy this — it is a
           strong source of [nutrient_1] and [nutrient_2].'
        """
        user_row     = self._get_user(user_id)
        goal_weights = self._get_goal_weights_for_user(user_id, user_row)

        cat_scores = self._nutritional_catalogue_scores(user_id, goal_weights)

        top_idx = np.argsort(cat_scores)[::-1][:k]

        recs = []
        for rank, idx in enumerate(top_idx, start=1):
            row  = self._catalogue.iloc[idx]
            pid  = str(row.get("product_id", f"P{idx:04d}"))
            name = str(row.get("title", pid))
            recs.append({
                "rank":         rank,
                "product_id":   pid,
                "product_name": name,
                "section":      "Nutritional Fit",
                "score":        round(float(cat_scores[idx]), 4),
                "reason":       self._generate_reason_nutritional_v2(int(idx), goal_weights),
            })

        self._print_recommendations("nutritional", recs, user_id)
        return recs

    def get_candidates(self, user_id: Any, k: int = 10) -> list[dict]:
        """Return top-k candidate products for user_id using the default recommendation path."""
        return self.recommend(user_id, k=k)

    def create_basket(self, user_id: Any, max_price: float) -> dict:
        """
        Build a budget-constrained shopping basket using goal-weight neighbour scoring.

        Returns {"products": [...], "total_price": float, "budget_used_pct": float}
        Strategy (maximise / minimise / fixed_6) is derived from the user's main_goal.
        """
        user_row     = self._get_user(user_id)
        goal_weights = self._get_goal_weights_for_user(user_id, user_row)
        scores       = self._nutritional_catalogue_scores(user_id, goal_weights)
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
            pid  = str(row.get("product_id", f"P{idx:04d}"))
            name = str(row.get("title", pid))
            products.append({
                "product_id":   pid,
                "product_name": name,
                "price":        round(price, 2),
                "reason":       self._generate_reason_nutritional_v2(idx, goal_weights),
            })
            total += price

        budget_pct = round(total / max_price * 100, 1) if max_price > 0 else 0.0
        return {
            "products":        products,
            "total_price":     round(total, 2),
            "budget_used_pct": budget_pct,
        }

    # -- Nutritional-mode helpers ---------------------------------------------

    def _build_goal_weight_matrix(self) -> np.ndarray:
        """
        Build a (n_history_users x n_axes) goal-weight matrix.
        Profiled users get weights from the cache; others get default_weights().
        """
        axes    = _gwc.ALL_AXES
        n_users = self._user_item_matrix.shape[0]
        row_to_uid: dict[int, str] = {v: u for u, v in self._uid_to_matrix_row.items()}
        matrix  = np.zeros((n_users, len(axes)), dtype=np.float32)
        for row_idx in range(n_users):
            uid     = row_to_uid.get(row_idx, "")
            weights = self._goal_weights_cache.get(uid) or _gwc.default_weights()
            for j, axis in enumerate(axes):
                matrix[row_idx, j] = float(weights.get(axis, 0.0))
        if n_users:
            logger.info("Built goal-weight matrix for %d users (%d axes).", n_users, len(axes))
        else:
            logger.info("No history users — goal-weight matrix is empty.")
        return matrix

    def _get_goal_weights_for_user(self, user_id: Any, user_row: pd.Series | None) -> dict:
        """Return personalised goal weights for user_id, falling back to defaults."""
        uid_str = str(user_id)
        if uid_str in self._goal_weights_cache:
            return self._goal_weights_cache[uid_str]
        if user_row is not None:
            return _gwc.compute_weights_for_user(user_row)
        return _gwc.default_weights()

    def _nutrition_score_v2(self, goal_weights: dict) -> np.ndarray:
        """Weighted sum across all goal axes (catalogue space), normalized to [0, 1]."""
        score = np.zeros(len(self._catalogue))
        for col, w in goal_weights.items():
            if w > 0 and col in self._col_idx:
                score += w * self._num_matrix[:, self._col_idx[col]]
        lo, hi = score.min(), score.max()
        return (score - lo) / (hi - lo + 1e-9)

    def _generate_reason_nutritional_v2(self, idx: int, goal_weights: dict) -> str:
        """
        Reason template:
        'Customers with similar nutritional goals frequently buy this — it is a
         strong source of [nutrient_1] and [nutrient_2].'

        Top-2 = axes with highest normalised value at this product, among
        positive-weight axes.
        """
        pos_axes = [
            (col, float(self._num_matrix[idx, self._col_idx[col]]))
            for col, w in goal_weights.items()
            if w > 0 and col in self._col_idx
        ]
        pos_axes.sort(key=lambda x: -x[1])

        top2_parts: list[str] = []
        for col, _ in pos_axes[:2]:
            raw = self._catalogue.iloc[idx].get(col)
            if pd.notna(raw):
                unit = _gwc.UNITS.get(col, "")
                name = _gwc.DISPLAY_NAMES.get(col, col)
                top2_parts.append(f"{name} ({float(raw):.1f}{unit}/100g)")

        if not top2_parts:
            return "Customers with similar nutritional goals frequently buy this product."

        nutrients_str = " and ".join(top2_parts)
        return (
            f"Customers with similar nutritional goals frequently buy this — "
            f"it is a strong source of {nutrients_str}."
        )

    def _nutritional_catalogue_scores(self, user_id: Any, goal_weights: dict) -> np.ndarray:
        """
        Return catalogue-space scores by neighbour purchase frequency.
        Falls back to pure nutritional scoring when no neighbour data is available.
        """
        uid_str = str(user_id)
        if self._goal_weight_matrix.shape[0] == 0:
            return self._nutrition_score_v2(goal_weights)

        axes     = _gwc.ALL_AXES
        user_vec = np.array([[goal_weights.get(a, 0.0) for a in axes]], dtype=np.float32)
        sims     = cosine_similarity(user_vec, self._goal_weight_matrix).flatten()

        self_row = self._uid_to_matrix_row.get(uid_str, -1)
        if self_row >= 0:
            sims[self_row] = -1.0

        top_neighbour_rows = np.argsort(sims)[::-1][:min(10, len(sims))]
        row_to_uid: dict[int, str] = {v: u for u, v in self._uid_to_matrix_row.items()}

        user_pids: set[str] = set()
        for title in self._user_history_map.get(uid_str, []):
            pid = self._hist_title_to_pid.get(title.lower().strip(), "")
            if pid:
                user_pids.add(pid)

        cat_pid_counts: dict[str, int] = {}
        for row_idx in top_neighbour_rows:
            neighbour_uid = row_to_uid.get(int(row_idx), "")
            for title in self._user_history_map.get(neighbour_uid, []):
                pid = self._hist_title_to_pid.get(title.lower().strip(), "")
                if pid and pid not in user_pids:
                    cat_pid_counts[pid] = cat_pid_counts.get(pid, 0) + 1

        n = len(self._catalogue)
        cat_scores = np.zeros(n)
        for cat_idx, row in self._catalogue.iterrows():
            pid = str(row["product_id"])
            if pid not in user_pids:
                cat_scores[cat_idx] = cat_pid_counts.get(pid, 0)

        max_count = cat_scores.max()
        if max_count == 0:
            return self._nutrition_score_v2(goal_weights)
        cat_scores /= max_count
        return cat_scores

    def _get_excluded_catalogue_indices(self, user_id: Any, user_row: pd.Series | None) -> set[int]:
        """Return catalogue row indices for products the user should never receive."""
        excluded_pids: set[str] = set()

        if self._constraint_filter is not None:
            try:
                _, blocked_df, disliked_df = self._constraint_filter.filter(str(user_id))
                for df in (blocked_df, disliked_df):
                    if not df.empty and "product_id" in df.columns:
                        excluded_pids.update(df["product_id"].astype(str))
            except Exception:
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

    def _pairing_reason_for(
        self, rec_pid: str, basket_ids: list[str], basket: list[str]
    ) -> "str | None":
        """
        Look up the pairing cache and return a formatted reason if this product
        is suggested by any basket item. Returns None if not found.
        """
        for i, bid in enumerate(basket_ids):
            entry = self._pairings.get(bid, {})
            for p in entry.get("pairings", []):
                if str(p.get("product_id", "")) == rec_pid:
                    basket_name = basket[i] if i < len(basket) else bid
                    r = str(p.get("reason", "")).rstrip(".")
                    reason_clause = r[0].lower() + r[1:] if r else "they complement each other"
                    return (
                        f"Customers who bought {basket_name} also bought this — {reason_clause}."
                    )
        return None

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
    # Cold start: popularity (or nutritional distinctiveness) × nutritional goals
    # ------------------------------------------------------------------

    def _recommend_cold_start(self, user_row: pd.Series | None, k: int) -> list[dict]:
        """Rank by item popularity or nutritional distinctiveness for users without history."""
        if self._popularity.sum() > 0 and not self._hist_title_to_pid:
            # Genuine popularity available in clean-catalogue product space
            pop_scores = self._popularity / (self._popularity.max() + 1e-9)
            pop_scores = self._align_to_catalogue(pop_scores)
        else:
            # History file loaded: popularity is over history-product space, not catalogue.
            # Use nutritional distinctiveness so cold-start stays in catalogue space.
            pop_scores = self._nutritional_distinctiveness

        goal_scores = self._nutrition_goal_score(user_row)

        scores = _POPULARITY_WEIGHT * pop_scores + _GOAL_WEIGHT_COLD * goal_scores
        top_idx = np.argsort(scores)[::-1][:k]
        return self._indices_to_recs(top_idx, scores, section="Popular & Nutritious", user_row=user_row, overlap_items={})

    # ------------------------------------------------------------------
    # With history: user-based CF + nutritional goals
    # ------------------------------------------------------------------

    def _recommend_with_history(
        self,
        user_row: pd.Series | None,
        history: list[str],
        k: int,
        n_neighbours: int,
    ) -> list[dict]:
        """Score catalogue using weighted neighbour votes from users with similar history."""
        target_vector = self._history_to_vector(history)

        if target_vector.sum() == 0 or self._user_item_matrix.shape[1] == 0:
            return self._recommend_cold_start(user_row, k)

        # User similarity: target vs all users in the matrix
        sim_scores = cosine_similarity(
            target_vector.reshape(1, -1), self._user_item_matrix
        ).flatten()

        # Exclude the target user's own matrix row (by stored uid, or sim=1.0 fallback)
        uid_str = str(user_row["user_id"]) if user_row is not None and "user_id" in user_row.index else ""
        target_row_idx = self._uid_to_matrix_row.get(uid_str, -1)
        top_neighbour_idx = np.argsort(sim_scores)[::-1]
        if target_row_idx >= 0:
            top_neighbour_idx = top_neighbour_idx[top_neighbour_idx != target_row_idx]
        else:
            top_neighbour_idx = top_neighbour_idx[sim_scores[top_neighbour_idx] < 1.0 - 1e-6]
        top_neighbour_idx = top_neighbour_idx[:n_neighbours]

        if len(top_neighbour_idx) == 0:
            return self._recommend_cold_start(user_row, k)

        # Weighted vote: each neighbour's purchases weighted by their similarity
        neighbour_sims = sim_scores[top_neighbour_idx]
        neighbour_matrix = self._user_item_matrix[top_neighbour_idx]  # (neighbours, products)
        cf_scores = (neighbour_sims @ neighbour_matrix) / (neighbour_sims.sum() + 1e-9)

        # Exclude already-bought products (cf_scores is in history-product space)
        bought_idx = [i for i, v in enumerate(target_vector) if v > 0]
        cf_scores[bought_idx] = -1.0

        # _GOAL_WEIGHT is 0.0 and goal_scores are in catalogue space (different length)
        # so skip the nutritional blend entirely for CF-mode recommendations
        scores = cf_scores

        top_idx = np.argsort(scores)[::-1][:k]
        item_overlap: dict[int, list[str]] = {
            int(rec_idx): self._cf_overlap_for(
                int(rec_idx), target_vector, neighbour_matrix, neighbour_sims
            )
            for rec_idx in top_idx
        }
        return self._indices_to_recs(
            top_idx, scores, section="Users Like You Also Bought",
            user_row=user_row, overlap_items=item_overlap,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_history_map(self, history_path: str) -> dict[str, list[str]]:
        """Load purchase history file → {user_id: [product_title, ...]}."""
        if not history_path or not os.path.exists(history_path):
            return {}
        hist_df = pd.read_excel(history_path)
        result: dict[str, list[str]] = {}
        for uid, group in hist_df.groupby("user_id"):
            result[str(uid)] = group["product_title"].dropna().str.strip().tolist()
        return result

    def _get_stored_history(self, user_row: "pd.Series | None") -> list[str]:
        """Return the user's purchase history from the loaded history map."""
        if user_row is None or not self._user_history_map:
            return []
        for col in ("user_id", "id", "ID", "User_id", "userId"):
            v = user_row.get(col)
            if v is not None and pd.notna(v):
                uid_str = str(v)
                if uid_str in self._user_history_map:
                    return self._user_history_map[uid_str]
        return []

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

    def _history_to_vector(self, history: list[str]) -> np.ndarray:
        """Convert a list of product names to a binary product vector."""
        vec = np.zeros(len(self._product_titles), dtype=np.float32)
        for item in history:
            item_l = item.lower().strip()
            for i, t in enumerate(self._product_titles):
                if item_l == t or item_l in t:
                    vec[i] = 1.0
                    break
        return vec

    def _align_to_catalogue(self, scores: np.ndarray) -> np.ndarray:
        """Ensure score vector length matches catalogue length."""
        n = len(self._catalogue)
        if len(scores) == n:
            return scores
        aligned = np.zeros(n)
        aligned[:min(len(scores), n)] = scores[:n]
        return aligned

    def _resolve_goal_weights(self, user_row: pd.Series | None) -> dict:
        """Parse user profile and return the nutritional dimension weights to apply."""
        weights = dict(_DEFAULT_GOAL_WEIGHTS)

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

    def _user_lang(self, user_row: "pd.Series | None") -> str:
        """Return 'fr' if the user's profile fields appear to be in French, else 'en'."""
        if user_row is None:
            return "en"
        _fr_chars = set("éèêëàâùûüîïôçœæÉÈÊËÀÂÙÛÜÎÏÔÇŒÆ")
        for field in ("taste_profile", "liked_foods", "preferred_cuisines", "diet_type", "main_goal"):
            v = user_row.get(field, "")
            if pd.notna(v) and str(v).strip():
                return "fr" if any(c in _fr_chars for c in str(v)) else "en"
        return "en"

    def _cf_overlap_for(
        self,
        rec_idx: int,
        target_vector: np.ndarray,
        neighbour_matrix: np.ndarray,
        neighbour_sims: np.ndarray,
    ) -> list[str]:
        """Return 1-2 product names from the user's history that drove this specific recommendation."""
        if rec_idx >= neighbour_matrix.shape[1]:
            return []
        rec_buyers = neighbour_matrix[:, rec_idx] > 0
        if not rec_buyers.any():
            return []
        buyer_sims   = neighbour_sims[rec_buyers]
        buyer_matrix = neighbour_matrix[rec_buyers]
        weighted_votes = buyer_sims @ buyer_matrix
        n = min(len(weighted_votes), len(target_vector))
        overlap_scores = weighted_votes[:n] * target_vector[:n]
        sorted_idx = np.argsort(overlap_scores)[::-1]
        return [
            self._hist_title_to_cat_name.get(self._product_titles[i]) or self._product_titles[i].title()
            for i in sorted_idx
            if i < len(self._product_titles) and overlap_scores[i] > 0
        ][:2]

    def _generate_reason_nutritional(self, idx: int, mode: str) -> str:
        """Generic nutritional/popularity reason (fallback when no user_row is available)."""
        highlight = {
            "fiber_per_100g":       "high in fibre",
            "proteins_per_100g":    "a good protein source",
            "sugars_per_100g":      "low in sugar",
            "energy_kcal_per_100g": "energy-dense",
        }
        best_label, best_val = None, -1.0
        for col, label in highlight.items():
            if col in self._col_idx:
                v = self._num_matrix[idx, self._col_idx[col]]
                if v > best_val:
                    best_val, best_label = v, label

        nutrition_note = ""
        if best_label:
            raw_val = self._catalogue.iloc[idx].get(
                next(c for c, l in highlight.items() if l == best_label), None
            )
            suffix = f" ({raw_val:.1f}/100 g)" if pd.notna(raw_val) else ""
            nutrition_note = f", and it is {best_label}{suffix}"

        if mode == "cold_start":
            return f"Popular across all shoppers{nutrition_note}, matching your nutritional goals."
        return f"Frequently bought by users with similar taste{nutrition_note}, aligning with your goals."

    def _generate_reason_might_like(
        self, idx: int, mode: str, user_row: "pd.Series | None",
        overlap_items: "list[str] | None" = None,
    ) -> str:
        """Purchase-behaviour-focused reason; language matches the user's profile language."""
        lang = self._user_lang(user_row)
        if mode == "cold_start":
            return "Not enough purchase data to personalise this recommendation."
        names = [n.strip() for n in (overlap_items or []) if n.strip()][:2]
        if lang == "fr":
            if len(names) >= 2:
                return (
                    f"Les clients qui ont acheté {names[0]} et {names[1]} "
                    f"ont également souvent acheté cet article."
                )
            if names:
                return f"Les clients qui ont acheté {names[0]} ont également souvent acheté cet article."
            return "Les clients avec un historique d'achats similaire ont souvent acheté cet article."
        if len(names) >= 2:
            return f"Customers who also bought {names[0]} and {names[1]} frequently bought this."
        if names:
            return f"Customers who also bought {names[0]} frequently bought this."
        return "Customers with a similar purchase history also frequently bought this."

    def _indices_to_recs(
        self,
        indices: np.ndarray,
        scores: np.ndarray,
        section: str,
        user_row: "pd.Series | None" = None,
        overlap_items: "dict[int, list[str]] | None" = None,
    ) -> list[dict]:
        """Convert catalogue row indices to recommendation dicts."""
        mode = "cold_start" if section == "Popular & Nutritious" else "with_history"
        recs = []
        for rank, idx in enumerate(indices, start=1):
            if mode == "with_history" and self._hist_title_to_pid and idx < len(self._product_titles):
                # CF scores are in history-product space — resolve to catalogue name via P-format ID
                title = self._product_titles[idx]
                prod_id = self._hist_title_to_pid.get(title, f"hist_{idx:04d}")
                product_name = self._hist_title_to_cat_name.get(title) or title.title()
            else:
                # Cold-start: scores are in clean-catalogue space
                row = self._catalogue.iloc[idx]
                prod_id = str(row["product_id"])
                product_name = str(row.get("title", prod_id))

            if user_row is not None:
                per_item = (overlap_items or {}).get(int(idx), [])
                reason = self._generate_reason_might_like(idx, mode, user_row, per_item)
            else:
                reason = self._generate_reason_nutritional(idx, mode)
            rec: dict = {
                "rank":         rank,
                "product_id":   prod_id,
                "product_name": product_name,
                "section":      section,
                "score":        round(float(scores[idx]), 4),
                "reason":       reason,
            }
            if mode == "cold_start":
                rec["confidence"] = "low"
            recs.append(rec)
        return recs

    # ------------------------------------------------------------------
    # Human-readable output
    # ------------------------------------------------------------------

    def _print_recommendations(
        self, mode: str, recs: list[dict], user_id: Any
    ) -> None:
        """Print formatted recommendation list to stdout."""
        label = {
            "cold_start":   "Cold Start  (popular + nutritional goals)",
            "with_history": "Collaborative Filtering + Nutritional Goals",
            "basket":       "Basket Complement",
            "nutritional":  "Goal-Weight Similarity Nutritional Fit",
        }.get(mode, mode)
        print(f"\n{'=' * 62}")
        print(f"  CF Recommendations  |  {label}")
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
# Stand-alone test — run with: python baselines/collaborative_filtering.py
# ------------------------------------------------------------------

if __name__ == "__main__":
    import os
    logging.basicConfig(level=logging.INFO)

    _BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _CATALOGUE = os.path.join(_BASE, "data", "clean", "amanda_products_clean.xlsx")
    _USERS = os.path.join(_BASE, "data", "clean", "amanda_users_clean.xlsx")
    _HISTORY = os.path.join(_BASE, "data", "raw", "purchase_history_generated.xlsx")

    rec = CollaborativeFilteringRecommender(_CATALOGUE, _USERS, _HISTORY)

    _users_df = pd.read_excel(_USERS)
    _first_user: Any = 0
    for _col in ("user_id", "id", "ID", "User_id", "userId"):
        if _col in _users_df.columns:
            _first_user = _users_df[_col].iloc[0]
            break

    print(f"Running CF examples for user: {_first_user!r}\n")

    # --- Cold start ---
    print(">>> Cold start (no history)")
    rec.recommend(_first_user, k=5)

    # --- With history ---
    print(">>> With purchase history")
    rec.recommend(_first_user, k=5, history=["Banana", "Spinach", "Lemon"])
