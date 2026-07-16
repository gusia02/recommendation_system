"""
User-based collaborative filtering baseline for Amanda (fruits & vegetables shop).

Requires purchase history. Raises ValueError for users without history — use
content_based or llm instead.

Finds users with similar purchase histories and recommends what they bought that the
target user has not, blended with nutritional goals.
"""
from __future__ import annotations

import logging
import os
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).parent.parent))
from Phase1.pairings.pairing_filter import load_pairings
from Phase1.constraints.filter import ConstraintFilter
from Phase1.constraints.expander import (
    load_expanded_constraints, ExpandedConstraintFilter,
)
from baselines import goal_weights_cache as _gwc
from baselines.nutritional_targets import get_gap_filling_products
from baselines.utils import _safe_print, _col_norm, match_items_to_catalogue, get_family

logger = logging.getLogger(__name__)

FAMILY_OVERLAP_PENALTY = 0.4  # score multiplier when product family already covered
DEFAULT_N_NEIGHBOURS = 20     # default number of similar users considered per recommendation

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
BASKET_NEIGHBOUR_WEIGHT = 0.5  # blend weight for basket-based CF signal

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
        cf_cache_path: str = "",
        recompute: bool = False,
        history_df: "pd.DataFrame | None" = None,
    ) -> None:
        """Initialise recommender by loading catalogue, users, history, and optional pairings."""
        _t_total = time.perf_counter()

        _t0 = time.perf_counter()
        self._catalogue = self._load_catalogue(catalogue_path)
        logger.debug("CF: load catalogue %.2fs", time.perf_counter() - _t0)

        _t0 = time.perf_counter()
        self._users = pd.read_excel(users_path)
        logger.debug("CF: load users %.2fs", time.perf_counter() - _t0)

        self._history_path = history_path
        self._history_df = history_df
        self._active_num_cols = [c for c in _NUM_COLS if c in self._catalogue.columns]

        _t0 = time.perf_counter()
        self._scaler, self._num_matrix = self._build_numerical_features()
        self._col_idx = {c: i for i, c in enumerate(self._active_num_cols)}
        logger.debug("CF: numerical features %.2fs", time.perf_counter() - _t0)

        # User-item binary matrix — load from cache or recompute
        _t0 = time.perf_counter()
        _matrix_cached = self._load_cf_cache(cf_cache_path, recompute)
        if _matrix_cached is not None:
            (
                self._user_item_matrix,
                self._product_titles,
                self._uid_to_matrix_row,
                self._hist_title_to_pid,
                self._hist_title_to_cat_name,
            ) = _matrix_cached
            logger.debug("CF: user-item matrix (from cache) %.2fs", time.perf_counter() - _t0)
        else:
            (
                self._user_item_matrix,
                self._product_titles,
                self._uid_to_matrix_row,
                self._hist_title_to_pid,
                self._hist_title_to_cat_name,
            ) = self._build_user_item_matrix()
            logger.debug("CF: user-item matrix (built) %.2fs", time.perf_counter() - _t0)
            self._save_cf_cache(cf_cache_path)

        self._popularity = self._user_item_matrix.sum(axis=0)  # (n_products,)

        _n_hist = len(self._product_titles)
        _n_cat  = len(self._catalogue)
        _pct    = 100.0 * _n_hist / _n_cat if _n_cat > 0 else 0.0
        logger.warning(
            "[CF] Purchase history covers %d of %d catalogue products (%.1f%%). "
            "%d products are permanently invisible to CF recommendations.",
            _n_hist, _n_cat, _pct, _n_cat - _n_hist,
        )

        # Reverse mapping: P-format product_id → column index in user_item_matrix
        self._pid_to_hist_col: dict[str, int] = {}
        for _i, _title in enumerate(self._product_titles):
            _pid = self._hist_title_to_pid.get(_title)
            if _pid:
                self._pid_to_hist_col[_pid] = _i

        _t0 = time.perf_counter()
        self._user_history_map: dict[str, list[str]] = self._load_history_map(history_path, self._history_df)
        if self._user_history_map:
            logger.info("Loaded purchase history for %d users.", len(self._user_history_map))
        logger.debug("CF: history map %.2fs", time.perf_counter() - _t0)

        self._nutritional_distinctiveness = self._build_nutritional_distinctiveness()

        _t0 = time.perf_counter()
        _ppath = pairings_path or str(
            Path(catalogue_path).parent.parent / "processed" / "flavour_pairings_534.json"
        )
        self._pairings = load_pairings(_ppath)
        if self._pairings:
            logger.info("Loaded flavour pairings for %d products.", len(self._pairings))
        logger.debug("CF: load pairings %.2fs", time.perf_counter() - _t0)

        self._report_column_detection()
        for col in _MICRO_COLS:
            if col not in self._catalogue.columns:
                logger.warning("Micronutrient column '%s' not in catalogue — skipped.", col)

        _t0 = time.perf_counter()
        _cache_path = str(Path(__file__).parent / "goal_weights_cache_534.json")
        self._goal_weights_cache = _gwc.load_or_rebuild(_cache_path, self._users)
        logger.debug("CF: goal weights %.2fs", time.perf_counter() - _t0)

        if "price" in self._catalogue.columns:
            self._prices = self._catalogue["price"].fillna(0.0).values.astype(float)
        else:
            logger.warning("'price' column missing from catalogue — basket prices will be 0.0.")
            self._prices = np.zeros(len(self._catalogue))

        _t0 = time.perf_counter()
        _expanded_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "expanded_constraints_534.json"
        try:
            expanded = load_expanded_constraints(str(_expanded_path))
            self._constraint_filter: ConstraintFilter | None = ExpandedConstraintFilter(
                self._catalogue, self._users, expanded
            )
            logging.info("[Constraints] Loaded expanded constraints for %d users",
                         len(expanded))
        except FileNotFoundError:
            logging.warning(
                "[Constraints] expanded_constraints_534.json not found — "
                "falling back to static ConstraintFilter. "
                "Run Phase1/build/03_expand.py to generate it."
            )
            self._constraint_filter = ConstraintFilter(self._catalogue, self._users)
        logger.debug("CF: constraint filter %.2fs", time.perf_counter() - _t0)

        logger.debug("CF loaded in %.1fs", time.perf_counter() - _t_total)

    # ------------------------------------------------------------------
    # Loading & feature building
    # ------------------------------------------------------------------

    def _load_catalogue(self, path: str) -> pd.DataFrame:
        """Load catalogue from Excel and assign P-format product IDs."""
        df = pd.read_excel(path)
        df.insert(0, "product_id", [f"P{i + 1:04d}" for i in range(len(df))])
        return df.reset_index(drop=True)

    def _load_cf_cache(self, cache_path: str, recompute: bool):
        """Return cached user-item matrix tuple, or None if cache is absent/stale."""
        if not recompute and cache_path and Path(cache_path).exists():
            with open(cache_path, "rb") as fh:
                result = pickle.load(fh)
            logger.debug("Loaded CF matrix from cache (skipping recomputation)")
            return result
        return None

    def _save_cf_cache(self, cache_path: str) -> None:
        """Persist the user-item matrix tuple to disk."""
        if not cache_path:
            return
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump(
                (
                    self._user_item_matrix,
                    self._product_titles,
                    self._uid_to_matrix_row,
                    self._hist_title_to_pid,
                    self._hist_title_to_cat_name,
                ),
                fh,
            )
        logger.debug("Recomputed and saved CF matrix")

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

        if self._history_df is not None or (self._history_path and os.path.exists(self._history_path)):
            hist_df = (self._history_df.copy() if self._history_df is not None
                       else pd.read_excel(self._history_path))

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
        n_neighbours: int = DEFAULT_N_NEIGHBOURS,
        basket: list[str] | None = None,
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
        basket       : product titles currently in the user's basket; triggers
                       a 50/50 blend of profile-neighbour and basket-neighbour
                       CF signals when non-empty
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

        excluded = self._get_excluded_catalogue_indices(user_id, user_row)

        # Basket signal: find users who bought the same basket items
        basket_cf_scores: np.ndarray | None = None
        basket_pids: list[str] = []
        if basket and purchase_history:
            matched = match_items_to_catalogue(basket, self._catalogue)
            basket_pids = [m["product_id"] for m in matched if "product_id" in m]
            if basket_pids:
                b_idx, b_sims = self._get_basket_neighbours(basket_pids, n_neighbours)
                if len(b_idx) > 0:
                    bmat = self._user_item_matrix[b_idx]
                    basket_cf_scores = (b_sims @ bmat) / (b_sims.sum() + 1e-9)

        if purchase_history:
            recs = self._recommend_with_history(
                user_row, purchase_history, k, n_neighbours, excluded,
                basket_pids=basket_pids, basket_cf_scores=basket_cf_scores,
            )
            mode_label = "with_history"
            if len(recs) < k:
                n_needed = k - len(recs)
                logger.info(
                    "[CF] Topping up %d slots from nutritional distinctiveness fallback",
                    n_needed,
                )
                rec_pids = {r["product_id"] for r in recs}
                excluded_pids_fb = {
                    str(self._catalogue.iloc[i]["product_id"])
                    for i in (excluded or set())
                    if i < len(self._catalogue)
                }
                basket_pids_set = set(basket_pids)
                fb_scores = self._nutritional_distinctiveness.copy()
                for _fi in range(len(self._catalogue)):
                    _pid = str(self._catalogue.iloc[_fi]["product_id"])
                    if _pid in rec_pids or _pid in excluded_pids_fb or _pid in basket_pids_set:
                        fb_scores[_fi] = -1.0
                fb_idx = [
                    int(i) for i in np.argsort(fb_scores)[::-1]
                    if fb_scores[i] >= 0
                ][:n_needed]
                for rank_offset, fi in enumerate(fb_idx, start=len(recs) + 1):
                    cat_row = self._catalogue.iloc[fi]
                    _pid  = str(cat_row["product_id"])
                    _name = str(cat_row.get("title", _pid))
                    recs.append({
                        "rank":         rank_offset,
                        "product_id":   _pid,
                        "product_name": _name,
                        "section":      "Nutritional Variety",
                        "score":        round(float(fb_scores[fi]), 4),
                        "reason": (
                            "Recommended for nutritional variety — extends beyond "
                            "your purchase history."
                        ),
                        "fallback": True,
                    })
        else:
            raise ValueError(
                "Collaborative filtering requires purchase history. "
                "This user has no history — use content_based or llm "
                "instead, or call CF in with_history mode only."
            )

        # Gap-filling slots (only when basket items were resolved to catalogue IDs)
        if basket_pids:
            n_gap    = max(2, k // 5 + 1)
            n_normal = k - n_gap
            recs     = recs[:n_normal]
            _already = {r["product_id"] for r in recs}
            _basket_items = [{"product_id": pid} for pid in basket_pids]
            _safe_user = user_row if user_row is not None else pd.Series(dtype=object)
            try:
                _gap_items = get_gap_filling_products(
                    _basket_items, self._catalogue, _safe_user,
                    _already, n_gap,
                )
                for gi in _gap_items:
                    recs.append({
                        "rank":         len(recs) + 1,
                        "product_id":   gi["product_id"],
                        "product_name": gi["product_name"],
                        "section":      "Nutritional Gap",
                        "score":        0.0,
                        "reason":       gi["reason"],
                        "gap_fill":     True,
                        "gap_nutrient": gi["gap_nutrient"],
                    })
            except Exception as exc:
                logger.warning("[CF] Gap-filling failed: %s", exc)

        self._print_recommendations(mode_label, recs, user_id)
        return recs

    # -- Nutritional-mode helpers ---------------------------------------------

    def _get_goal_weights_for_user(self, user_id: Any, user_row: pd.Series | None) -> dict:
        """Return personalised goal weights for user_id, falling back to defaults."""
        uid_str = str(user_id)
        if uid_str in self._goal_weights_cache:
            return self._goal_weights_cache[uid_str]
        if user_row is not None:
            return _gwc.compute_weights_for_user(user_row)
        return _gwc.default_weights()

    def _get_excluded_catalogue_indices(self, user_id: Any, user_row: pd.Series | None) -> set[int]:
        """Return catalogue row indices for products the user should never receive."""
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

    # ------------------------------------------------------------------
    # With history: user-based CF + nutritional goals
    # ------------------------------------------------------------------

    def _get_basket_neighbours(
        self,
        basket_ids: list[str],
        n_neighbours: int = DEFAULT_N_NEIGHBOURS,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Find users who bought the most items from the current basket.
        Returns (neighbour_row_indices, neighbour_similarities) sorted desc.
        Similarity = fraction of basket items purchased by that user.
        """
        if not basket_ids or self._user_item_matrix.shape[1] == 0:
            return np.array([], dtype=int), np.array([], dtype=float)

        basket_col_indices = [
            self._pid_to_hist_col[pid]
            for pid in basket_ids
            if pid in self._pid_to_hist_col
        ]
        if not basket_col_indices:
            return np.array([], dtype=int), np.array([], dtype=float)

        counts = np.asarray(
            self._user_item_matrix[:, basket_col_indices].sum(axis=1)
        ).flatten()
        similarities = counts / len(basket_ids)

        top_idx = np.argsort(similarities)[::-1][:n_neighbours]
        top_idx = top_idx[similarities[top_idx] > 0]
        return top_idx, similarities[top_idx]

    def _recommend_with_history(
        self,
        user_row: pd.Series | None,
        history: list[str],
        k: int,
        n_neighbours: int,
        excluded: set[int] | None = None,
        basket_pids: list[str] | None = None,
        basket_cf_scores: np.ndarray | None = None,
    ) -> list[dict]:
        """Score catalogue using weighted neighbour votes from users with similar history."""
        target_vector = self._history_to_vector(history)

        if target_vector.sum() == 0 or self._user_item_matrix.shape[1] == 0:
            logger.warning("History provided but no items matched the product matrix — returning empty.")
            return []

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
            logger.warning("No similar neighbours found — returning empty.")
            return []

        # Weighted vote: each neighbour's purchases weighted by their similarity
        neighbour_sims = sim_scores[top_neighbour_idx]
        neighbour_matrix = self._user_item_matrix[top_neighbour_idx]  # (neighbours, products)
        cf_scores = (neighbour_sims @ neighbour_matrix) / (neighbour_sims.sum() + 1e-9)

        # Blend profile signal with basket-neighbour signal when available
        basket_active = False
        if basket_cf_scores is not None and len(basket_cf_scores) == len(cf_scores):
            cf_scores = (
                (1.0 - BASKET_NEIGHBOUR_WEIGHT) * cf_scores
                + BASKET_NEIGHBOUR_WEIGHT * basket_cf_scores
            )
            basket_active = True

        # Exclude basket items from results
        if basket_pids:
            for pid in basket_pids:
                col_i = self._pid_to_hist_col.get(pid)
                if col_i is not None:
                    cf_scores[col_i] = -1.0

        # Exclude constraint-violating products: map catalogue indices → PIDs → history indices
        if excluded:
            excluded_pids = {str(self._catalogue.iloc[i]["product_id"]) for i in excluded}
            for hi_idx, title in enumerate(self._product_titles):
                if self._hist_title_to_pid.get(title, "") in excluded_pids:
                    cf_scores[hi_idx] = -1.0

        scores = cf_scores

        pool_cf = [int(i) for i in np.argsort(scores)[::-1] if scores[i] >= 0]
        top_idx: list[int] = []
        deprioritised_cf: list[tuple[int, float]] = []
        covered_cf_families: set[str] = set()
        for _ci in pool_cf:
            if len(top_idx) >= k:
                break
            title = self._product_titles[_ci] if _ci < len(self._product_titles) else ""
            fam = get_family(title)
            if fam not in covered_cf_families:
                top_idx.append(_ci)
                covered_cf_families.add(fam)
            else:
                deprioritised_cf.append((_ci, float(scores[_ci]) * FAMILY_OVERLAP_PENALTY))
        if len(top_idx) < k:
            deprioritised_cf.sort(key=lambda x: -x[1])
            for _ci, _ in deprioritised_cf[: k - len(top_idx)]:
                top_idx.append(_ci)

        item_overlap: dict[int, list[str]] = {
            int(rec_idx): self._cf_overlap_for(
                int(rec_idx), target_vector, neighbour_matrix, neighbour_sims
            )
            for rec_idx in top_idx
        }
        return self._indices_to_recs(
            top_idx, scores, section="Users Like You Also Bought",
            user_row=user_row, overlap_items=item_overlap,
            basket_active=basket_active,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_history_map(
        self, history_path: str, history_df: "pd.DataFrame | None" = None
    ) -> dict[str, list[str]]:
        """Load purchase history → {user_id: [product_title, ...]}."""
        if history_df is not None:
            hist_df = history_df
        elif history_path and os.path.exists(history_path):
            hist_df = pd.read_excel(history_path)
        else:
            return {}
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
        basket_active: bool = False,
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

            if basket_active:
                reason = (
                    "Customers who bought similar items to your basket also frequently "
                    "bought this — it complements what you already have selected."
                )
            elif user_row is not None:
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
    logging.basicConfig(level=logging.INFO)

    _BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _CATALOGUE = os.path.join(_BASE, "data", "clean", "amanda_products_clean.xlsx")
    _USERS = os.path.join(_BASE, "data", "clean", "amanda_users_clean.xlsx")
    _HISTORY = os.path.join(_BASE, "data", "raw", "amanda_purchase_history_expanded.xlsx")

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
