
"""
Evaluation framework for Amanda recommendation baselines.

Runs each baseline in cold_start and with_history modes across a set of test users
and computes these metrics per configuration:

  goal_align_score()        — weighted dot product between the user's LLM-derived
                               goal weights and mean normalised nutritional values
                               of recommended items. Always in [0, 1].
  diversity_score()         — intra-list diversity: average pairwise cosine
                               distance between recommended items' nutritional
                               vectors. 1.0 = maximally varied, 0.0 = identical.
  constraint_respect_score() — fraction of recommended items passing hard
                               constraints (allergens, diet type, exclusions).
  dislike_rate_score()      — fraction of recommended items matching the user's
                               disliked foods (lower is better).
  basket_coverage_metrics() — ANSES daily-target coverage days (fiber, vitamin C,
                               weakest/strongest nutrient) treating the
                               recommendation list as a virtual basket.
  time_ms                   — wall-clock time per recommend() call in milliseconds

Usage:
  python baselines/evaluate.py
  python baselines/evaluate.py --k 10 --n-users 20 --output results/eval.csv
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from abc import ABC, abstractmethod
from typing import Any
from dotenv import load_dotenv
load_dotenv()

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from baselines.utils import _col_norm

# Optional coverage module — imported defensively so evaluate.py still runs if it fails to load
_compute_basket_coverage = None
try:
    from baselines.nutritional_targets import compute_basket_coverage as _compute_basket_coverage
except Exception:
    pass

# Optional ConstraintFilter — imported lazily to avoid hard dependency
_ConstraintFilter = None
try:
    from Phase1.constraints.filter import ConstraintFilter as _ConstraintFilter
except Exception:
    pass

# ------------------------------------------------------------------
# Column name constants (kept in sync with the baselines)
# ------------------------------------------------------------------

_NUM_COLS = [
    "energy_kcal_per_100g", "proteins_per_100g", "carbohydrates_per_100g",
    "sugars_per_100g", "fat_per_100g", "fiber_per_100g", "salt_per_100g",
]
_HISTORY_COLS = {
    "purchase_history", "last_purchases", "history", "bought", "orders",
    "purchases", "past_purchases", "bought_items", "order_history",
}


_DEFAULT_NUTR_WEIGHTS = {
    "proteins_per_100g":  0.30,
    "fiber_per_100g":     0.40,
    "sugars_per_100g":   -0.15,
    "salt_per_100g":     -0.15,
}

# Absolute reference ceilings (EU nutritional labelling guidelines).
# Used to score nutrients on an absolute scale, independent of the catalogue.
_NUTR_REFS = {
    "fiber_per_100g":    6.0,   # EU "high in fibre" = 6 g/100 g
    "proteins_per_100g": 3.0,   # practical ceiling for fresh produce
    "sugars_per_100g":   15.0,  # very-high-sugar ceiling for fruit/veg
    "salt_per_100g":     0.6,   # EU "high in salt" = 0.6 g/100 g
}


def _llm_goal_weights(user_row: pd.Series, cache: dict[str, dict]) -> dict:
    """
    Call the LLM once per user to derive personalized nutritional weights.
    Results are stored in `cache` (keyed by user_id string) so the LLM is only
    called once per user per session; the caller persists the cache to disk.
    Falls back to _DEFAULT_NUTR_WEIGHTS if OPENAI_API_KEY is not set.
    """
    uid = str(user_row.get("user_id", "unknown"))
    if uid in cache:
        return cache[uid]

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return dict(_DEFAULT_NUTR_WEIGHTS)

    # Build a compact profile string from the most informative columns
    goal_cols = [
        "main_goal", "secondary_goals", "medical_conditions", "diet_type",
        "activity_level", "sport_goal", "allergies", "intolerances",
        "age", "sex", "weight_kg", "height_cm",
    ]
    profile_lines = [
        f"{col}: {user_row[col]}"
        for col in goal_cols
        if col in user_row.index and pd.notna(user_row[col])
    ]
    profile = "\n".join(profile_lines) if profile_lines else "No profile available."

    prompt = f"""You are a clinical nutritionist. Given a user profile, return JSON nutritional weights for evaluating fruit and vegetable recommendations.

User profile:
{profile}

Return ONLY a JSON object with exactly these keys and float values (positive = more is better, negative = less is better).
The absolute values must sum to 1.0.
{{
  "proteins_per_100g": <float>,
  "fiber_per_100g": <float>,
  "sugars_per_100g": <float>,
  "salt_per_100g": <float>
}}
Examples: athlete building muscle → high protein weight; diabetic → strong negative sugar weight; weight loss → high fiber, negative energy."""

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        raw = response.choices[0].message.content.strip()
        # Strip markdown fences if present
        if "```" in raw:
            raw = raw[raw.find("{"):raw.rfind("}") + 1]
        weights = json.loads(raw)
        # Validate keys and normalize so absolute values sum to 1.0
        expected = set(_DEFAULT_NUTR_WEIGHTS.keys())
        if not expected.issubset(weights.keys()):
            raise ValueError("Missing keys in LLM response")
        total = sum(abs(v) for v in weights.values())
        if total > 0:
            weights = {k: round(v / total, 4) for k, v in weights.items()}
        cache[uid] = weights
        return weights
    except Exception:
        return dict(_DEFAULT_NUTR_WEIGHTS)


# ------------------------------------------------------------------
# Base evaluator
# ------------------------------------------------------------------

class BaselineEvaluator(ABC):
    """
    Abstract base class for recommendation baseline evaluators.

    Each subclass must implement recommend(user_id, with_history, k) -> list[dict].
    Every returned dict must contain at least {'product_id': str}.

    All metric computation (satisfaction, goal_alignment, diversity) lives here;
    subclasses only need to provide recommendations.
    """

    name: str = "BaseEvaluator"

    def __init__(
        self,
        products: pd.DataFrame,
        users: pd.DataFrame,
        history_path: str = "",
        history_df: "pd.DataFrame | None" = None,
    ) -> None:
        """Build product/user lookups and feature matrices shared by all metric methods."""
        self._products = self._ensure_product_ids(products.copy())
        self._users = users.reset_index(drop=True)

        # product_id string → positional index in _products
        self._pid_to_idx: dict[str, int] = {
            pid: i for i, pid in enumerate(self._products["product_id"])
        }

        # Normalised numerical matrix over available _NUM_COLS in the catalogue
        self._active_num_cols, self._num_scaler, self._num_matrix = (
            self._build_product_num()
        )

        # user_id string → list of purchased product titles
        self._user_history: dict[str, list[str]] = self._load_user_history(history_path, history_df)

        # user_id string → personalized nutritional weights (filled lazily by LLM)
        self._goal_weight_cache: dict[str, dict] = {}

        # Hard-constraint / dislike filter (allergens, diet type, exclusions)
        self._constraint_filter = None
        self._constraint_cache: dict[str, tuple[set, set]] = {}
        if _ConstraintFilter is not None:
            try:
                self._constraint_filter = _ConstraintFilter(self._products, self._users)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def recommend(self, user_id: Any, with_history: bool, k: int = 5) -> list[dict]:
        """
        Return up to k product recommendations.

        Parameters
        ----------
        user_id      : value matching the id column in users, or an integer row index
        with_history : True  → call the recommender with purchase history
                       False → cold-start mode (no history)
        k            : maximum number of items to return

        Returns
        -------
        list of dicts, each containing at least {'product_id': str, ...}
        """
        ...

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def diversity_score(self, recs: list[dict]) -> float:
        """
        Intra-list diversity: average pairwise cosine distance between
        recommended items' normalised nutritional vectors.
        1.0 = maximally varied list; 0.0 = all items identical nutritionally.
        """
        prod_idx = self._rec_product_indices(recs)
        if len(prod_idx) < 2:
            return float("nan")
        vecs = self._num_matrix[np.array(prod_idx)]
        sim = cosine_similarity(vecs)
        n = len(prod_idx)
        dists = [1.0 - sim[i, j] for i in range(n) for j in range(i + 1, n)]
        return float(np.mean(dists)) if dists else float("nan")

    def goal_align_score(self, user_id: Any, recs: list[dict]) -> float:
        """
        Weighted dot product between the user's LLM-derived goal weights and
        the mean normalised nutritional values of recommended items.

        Each nutrient mean is capped against its EU reference ceiling, then
        positive-weight nutrients score min(mean/ref, 1.0) and negative-weight
        nutrients score max(1 - mean/ref, 0.0).  Result is in [0, 1].
        """
        prod_idx = self._rec_product_indices(recs)
        if not prod_idx:
            return float("nan")

        u_idx = self._get_user_row_idx(user_id)
        weights = (
            _llm_goal_weights(self._users.iloc[u_idx], self._goal_weight_cache)
            if u_idx is not None else dict(_DEFAULT_NUTR_WEIGHTS)
        )

        total_w, total_score = 0.0, 0.0
        for col, w in weights.items():
            ref = _NUTR_REFS.get(col)
            if ref is None or col not in self._products.columns:
                continue
            vals = self._products.iloc[np.array(prod_idx)][col].fillna(0).values.astype(float)
            mean_val = float(np.mean(vals))
            if w > 0:
                norm = min(mean_val / ref, 1.0)
            else:
                norm = max(1.0 - mean_val / ref, 0.0)
            total_score += abs(w) * norm
            total_w += abs(w)

        return float(total_score / total_w) if total_w > 0 else float("nan")

    def _get_constraint_sets(self, user_id: Any) -> tuple[set, set] | None:
        """Return (blocked_pids, disliked_pids) for user, cached after first call."""
        if self._constraint_filter is None:
            return None

        u_idx = self._get_user_row_idx(user_id)
        if u_idx is None:
            return None

        user_row = self._users.iloc[u_idx]
        uid_str = None
        for col in ("user_id", "id", "ID", "User_id", "userId"):
            if col in user_row.index and pd.notna(user_row.get(col)):
                uid_str = str(user_row[col])
                break

        if uid_str is None:
            return None

        if uid_str in self._constraint_cache:
            return self._constraint_cache[uid_str]

        try:
            _, blocked, disliked = self._constraint_filter.filter(uid_str)
            b_pids: set[str] = set()
            d_pids: set[str] = set()
            if len(blocked) > 0 and "product_id" in blocked.columns:
                b_pids = set(blocked["product_id"].astype(str).tolist())
            if len(disliked) > 0 and "product_id" in disliked.columns:
                d_pids = set(disliked["product_id"].astype(str).tolist())
            self._constraint_cache[uid_str] = (b_pids, d_pids)
            return (b_pids, d_pids)
        except Exception:
            return None

    def constraint_respect_score(self, user_id: Any, recs: list[dict]) -> float:
        """Fraction of recommended items that pass all hard constraints (allergens, diet, exclusions)."""
        sets = self._get_constraint_sets(user_id)
        if sets is None or not recs:
            return float("nan")
        blocked_pids, _ = sets
        rec_pids = [str(r.get("product_id", "")) for r in recs if r.get("product_id")]
        if not rec_pids:
            return float("nan")
        n_ok = sum(1 for pid in rec_pids if pid not in blocked_pids)
        return float(n_ok / len(rec_pids))

    def dislike_rate_score(self, user_id: Any, recs: list[dict]) -> float:
        """Fraction of recommended items that match the user's disliked foods (lower is better)."""
        sets = self._get_constraint_sets(user_id)
        if sets is None or not recs:
            return float("nan")
        _, disliked_pids = sets
        rec_pids = [str(r.get("product_id", "")) for r in recs if r.get("product_id")]
        if not rec_pids:
            return float("nan")
        n_disliked = sum(1 for pid in rec_pids if pid in disliked_pids)
        return float(n_disliked / len(rec_pids))

    def basket_coverage_metrics(self, user_id: Any, recs: list[dict]) -> dict[str, float]:
        """
        Compute basket coverage metrics using ANSES daily targets.

        Treats the recommendation list as a virtual basket (one default serving per item).
        Returns {days_fiber, days_vitamin_c, days_weakest, days_strongest}.
        All values are NaN when nutritional_targets module is unavailable.
        """
        _nan = float("nan")
        if _compute_basket_coverage is None or not recs:
            return {"days_fiber": _nan, "days_vitamin_c": _nan, "days_weakest": _nan, "days_strongest": _nan}

        u_idx = self._get_user_row_idx(user_id)
        if u_idx is None:
            return {"days_fiber": _nan, "days_vitamin_c": _nan, "days_weakest": _nan, "days_strongest": _nan}

        user_row = self._users.iloc[u_idx]
        try:
            cov = _compute_basket_coverage(recs, self._products, user_row)
        except Exception:
            return {"days_fiber": _nan, "days_vitamin_c": _nan, "days_weakest": _nan, "days_strongest": _nan}

        days = cov.get("days_covered", {})
        if not days:
            return {"days_fiber": _nan, "days_vitamin_c": _nan, "days_weakest": _nan, "days_strongest": _nan}

        return {
            "days_fiber":     days.get("fiber",     _nan),
            "days_vitamin_c": days.get("vitamin_c", _nan),
            "days_weakest":   min(v for v in days.values() if not (isinstance(v, float) and v != v)),
            "days_strongest": max(v for v in days.values() if not (isinstance(v, float) and v != v)),
        }

    # ------------------------------------------------------------------
    # Feature builders
    # ------------------------------------------------------------------

    def _ensure_product_ids(self, df: pd.DataFrame) -> pd.DataFrame:
        """Assign P-format product IDs if the catalogue doesn't already have one."""
        if "product_id" not in df.columns:
            df.insert(0, "product_id", [f"P{i + 1:04d}" for i in range(len(df))])
        return df.reset_index(drop=True)

    def _build_product_num(self):
        """Build the min-max scaled nutritional feature matrix used by diversity/goal-align scoring."""
        active = [c for c in _NUM_COLS if c in self._products.columns]
        if not active:
            dummy = np.zeros((len(self._products), 1))
            return active, MinMaxScaler().fit(dummy), dummy
        data = self._products[active].fillna(0).values.astype(float)
        scaler = MinMaxScaler()
        matrix = scaler.fit_transform(data)
        return active, scaler, matrix

    # ------------------------------------------------------------------
    # Lookup helpers
    # ------------------------------------------------------------------

    def _get_user_row_idx(self, user_id: Any) -> int | None:
        """Return the positional row index in self._users for the given user_id."""
        for col in ("user_id", "id", "ID", "User_id", "userId"):
            if col in self._users.columns:
                matches = self._users.index[self._users[col] == user_id].tolist()
                if matches:
                    return matches[0]
                break
        try:
            idx = int(user_id)
            if 0 <= idx < len(self._users):
                return idx
        except (ValueError, TypeError):
            pass
        return None

    def _rec_product_indices(self, recs: list[dict]) -> list[int]:
        """Map recommendation dicts to positional indices in self._products."""
        n = len(self._products)
        indices = []
        for r in recs:
            pid = str(r.get("product_id", ""))
            if pid in self._pid_to_idx:
                indices.append(self._pid_to_idx[pid])
            else:
                try:
                    idx = int(pid.lstrip("Pp")) - 1
                    if 0 <= idx < n:
                        indices.append(idx)
                except ValueError:
                    pass
        return indices

    def _load_user_history(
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

    def _parse_user_history(self, user_id: Any) -> list[str]:
        """Return the user's purchase history from the history file (preferred) or users DataFrame."""
        idx = self._get_user_row_idx(user_id)
        if idx is None:
            return []

        # Prefer external history file
        if self._user_history:
            row = self._users.iloc[idx]
            for col in ("user_id", "id", "ID", "User_id", "userId"):
                if col in row.index and pd.notna(row[col]):
                    uid_str = str(row[col])
                    if uid_str in self._user_history:
                        return self._user_history[uid_str]
                    break

        # Fall back to history column in users DataFrame
        row = self._users.iloc[idx]
        for col in row.index:
            if _col_norm(col) in _HISTORY_COLS and pd.notna(row[col]):
                items = re.split(r"[,;|\[\]'\"]+", str(row[col]))
                return [i.strip() for i in items if i.strip()]
        return []


# ------------------------------------------------------------------
# Baseline subclasses — fill in recommend() with your logic
# ------------------------------------------------------------------

class LLMEvaluator(BaselineEvaluator):
    """LLM-based recommender evaluator. Skipped gracefully if OPENAI_API_KEY is not set."""

    name = "LLM"

    def __init__(
        self,
        products: pd.DataFrame,
        users: pd.DataFrame,
        catalogue_path: str = "",
        users_path: str = "",
        history_path: str = "",
        history_df: "pd.DataFrame | None" = None,
    ) -> None:
        """Initialise the LLM recommender if OPENAI_API_KEY is set; otherwise self._rec stays None."""
        super().__init__(products, users, history_path, history_df=history_df)
        self._rec = None
        if os.environ.get("OPENAI_API_KEY") and catalogue_path and users_path:
            from baselines.LLM_only import LLMRecommender
            self._rec = LLMRecommender(catalogue_path, users_path)

    def recommend(self, user_id: Any, with_history: bool, k: int = 5, basket: "list[str] | None" = None) -> list[dict]:
        """Return up to k LLM-based recommendations for user_id; raises if OPENAI_API_KEY was not set at init."""
        if self._rec is None:
            raise NotImplementedError("LLMEvaluator: OPENAI_API_KEY not set or paths not provided")
        history = self._parse_user_history(user_id) if with_history else None
        return self._rec.recommend(user_id, k=k, history=history, basket=basket)


class ContentBasedEvaluator(BaselineEvaluator):
    """Content-based filtering evaluator."""

    name = "Content-Based"

    def __init__(
        self,
        products: pd.DataFrame,
        users: pd.DataFrame,
        catalogue_path: str = "",
        users_path: str = "",
        history_path: str = "",
        tfidf_cache_path: str = "",
        recompute: bool = False,
        history_df: "pd.DataFrame | None" = None,
    ) -> None:
        """Initialise the underlying ContentBasedRecommender."""
        super().__init__(products, users, history_path, history_df=history_df)
        from baselines.content_based import ContentBasedRecommender
        self._rec = ContentBasedRecommender(
            catalogue_path, users_path,
            tfidf_cache_path=tfidf_cache_path, recompute=recompute,
        )

    def recommend(self, user_id: Any, with_history: bool, k: int = 5, basket: "list[str] | None" = None) -> list[dict]:
        """Return up to k content-based recommendations for user_id."""
        history = self._parse_user_history(user_id) if with_history else None
        return self._rec.recommend(user_id, k=k, history=history, basket=basket)


class CollabFilteringEvaluator(BaselineEvaluator):
    """Collaborative filtering evaluator. Requires purchase history; cold_start is not supported."""

    name = "Collab-Filtering"
    supports_cold_start = False

    def __init__(
        self,
        products: pd.DataFrame,
        users: pd.DataFrame,
        catalogue_path: str = "",
        users_path: str = "",
        history_path: str = "",
        cf_cache_path: str = "",
        recompute: bool = False,
        history_df: "pd.DataFrame | None" = None,
    ) -> None:
        """Initialise the underlying CollaborativeFilteringRecommender."""
        super().__init__(products, users, history_path, history_df=history_df)
        from baselines.collaborative_filtering import CollaborativeFilteringRecommender
        self._rec = CollaborativeFilteringRecommender(
            catalogue_path, users_path, history_path,
            cf_cache_path=cf_cache_path, recompute=recompute,
            history_df=history_df,
        )

    def recommend(self, user_id: Any, with_history: bool, k: int = 5, basket: "list[str] | None" = None) -> list[dict]:
        """Return up to k collaborative-filtering recommendations for user_id."""
        history = self._parse_user_history(user_id) if with_history else None
        return self._rec.recommend(user_id, k=k, history=history, basket=basket)


class Phase2PipelineEvaluator(BaselineEvaluator):
    """Phase 2 full pipeline evaluator (FAISS retrieval + adaptive scoring + reranking)."""

    name = "Phase2-Pipeline"

    def __init__(
        self,
        products: pd.DataFrame,
        users: pd.DataFrame,
        catalogue_path: str = "",
        users_path: str = "",
        history_path: str = "",
        history_df: "pd.DataFrame | None" = None,
    ) -> None:
        """Initialise the underlying Phase2 RecommendationPipeline."""
        super().__init__(products, users, history_path, history_df=history_df)
        from Phase2.pipeline import RecommendationPipeline
        self._pipeline = RecommendationPipeline(catalogue_path, users_path)

    def _resolve_uid_str(self, user_id: Any) -> str | None:
        u_idx = self._get_user_row_idx(user_id)
        if u_idx is None:
            return None
        user_row = self._users.iloc[u_idx]
        for col in ("user_id", "id", "ID", "User_id", "userId"):
            if col in user_row.index and pd.notna(user_row.get(col)):
                return str(user_row[col])
        return None

    def recommend(self, user_id: Any, with_history: bool, k: int = 5, basket: "list[str] | None" = None) -> list[dict]:
        """Return up to k Phase2-pipeline recommendations for user_id."""
        uid_str = self._resolve_uid_str(user_id)
        if not uid_str:
            return []
        history = self._parse_user_history(user_id) if with_history else None
        basket_pids: list[str] = []
        if basket and "title" in self._products.columns and "product_id" in self._products.columns:
            for title in basket:
                match = self._products[
                    self._products["title"].str.lower().str.strip() == title.lower().strip()
                ]
                if not match.empty:
                    basket_pids.append(str(match.iloc[0]["product_id"]))
        return self._pipeline.recommend(
            uid_str, k=k,
            history=history,
            basket=basket_pids or None,
        )


# ------------------------------------------------------------------
# Evaluation runner
# ------------------------------------------------------------------

def run_evaluation(
    evaluators: list[BaselineEvaluator],
    test_users: list[Any],
    k: int,
    output: str,
    goal_cache_path: str = "",
) -> pd.DataFrame:
    """
    Run all evaluators × {cold_start, with_history} over test_users.

    Parameters
    ----------
    evaluators       : list of initialised BaselineEvaluator subclasses
    test_users       : list of user ids / row indices to evaluate on
    k                : number of recommendations per call
    output           : path for the CSV results file
    goal_cache_path  : path to persist LLM goal-weight cache (JSON); avoids re-calling
                       the LLM on subsequent runs for users already evaluated

    Returns
    -------
    pd.DataFrame with one row per configuration (6 rows for 3 baselines × 2 modes)
    """
    # Load shared goal-weight cache and distribute to all evaluators
    shared_cache: dict[str, dict] = {}
    if goal_cache_path and os.path.exists(goal_cache_path):
        with open(goal_cache_path) as f:
            shared_cache = json.load(f)
        print(f"Loaded goal-weight cache ({len(shared_cache)} users) from {goal_cache_path}")
    for ev in evaluators:
        ev._goal_weight_cache = shared_cache

    def _safe_mean(lst: list) -> float:
        return round(float(np.nanmean(lst)), 4) if lst else float("nan")

    rows: list[dict] = []
    all_per_user: list[dict] = []  # [{config, users: [per-user dicts]}]

    # Fixed test basket: first 3 catalogue products by index (titles used for CB/LLM)
    _test_basket: list[str] = []
    if evaluators and "title" in evaluators[0]._products.columns:
        _test_basket = evaluators[0]._products["title"].iloc[:3].tolist()

    # Basket variants: no basket (None) and fixed test basket
    _basket_variants: list = [None, _test_basket] if _test_basket else [None]

    for ev in evaluators:
        for with_history in (False, True):
            if not with_history and not getattr(ev, 'supports_cold_start', True):
                continue
            for test_basket in _basket_variants:
                basket_label = "with_basket" if test_basket else "no_basket"
                mode_label   = "with_history" if with_history else "cold_start"
                config       = f"{ev.name} ({mode_label} | {basket_label})"
                print(f"\n{'-' * 64}")
                print(f"  Evaluating: {config}")
                print(f"{'-' * 64}")

                times_ms:      list[float] = []
                ga_scores:     list[float] = []
                div_scores:    list[float] = []
                cr_scores:     list[float] = []
                dr_scores:     list[float] = []
                cov_fiber:     list[float] = []
                cov_vitc:      list[float] = []
                cov_weakest:   list[float] = []
                cov_strongest: list[float] = []
                taste_ws:      list[float] = []
                nutri_ws:      list[float] = []
                env_ws:        list[float] = []
                per_user_rows: list[dict]  = []

                for uid in test_users:
                    try:
                        t0 = time.perf_counter()
                        recs = ev.recommend(uid, with_history=with_history, k=k, basket=test_basket)
                        t1 = time.perf_counter()
                    except NotImplementedError:
                        print(f"  [SKIP] {config} — OPENAI_API_KEY not set")
                        break
                    except Exception as exc:
                        print(f"  [WARN] user={uid!r} -> {type(exc).__name__}: {exc} - skipped")
                        continue

                    elapsed_ms = (t1 - t0) * 1000
                    ga  = ev.goal_align_score(uid, recs)
                    div = ev.diversity_score(recs)
                    cr  = ev.constraint_respect_score(uid, recs)
                    dr  = ev.dislike_rate_score(uid, recs)
                    cov = ev.basket_coverage_metrics(uid, recs)

                    if recs:
                        taste_ws.append(float(recs[0].get("taste_weight",     float("nan"))))
                        nutri_ws.append(float(recs[0].get("nutrition_weight", float("nan"))))
                        env_ws.append(  float(recs[0].get("env_weight",       float("nan"))))

                    times_ms.append(elapsed_ms)
                    ga_scores.append(ga)
                    div_scores.append(div)
                    cr_scores.append(cr)
                    dr_scores.append(dr)
                    cov_fiber.append(cov["days_fiber"])
                    cov_vitc.append(cov["days_vitamin_c"])
                    cov_weakest.append(cov["days_weakest"])
                    cov_strongest.append(cov["days_strongest"])
                    per_user_rows.append({
                        "user_id": uid,
                        "ga": ga, "div": div, "cr": cr, "dr": dr,
                        "time_ms": elapsed_ms,
                        "days_fiber":     cov["days_fiber"],
                        "days_vitamin_c": cov["days_vitamin_c"],
                        "days_weakest":   cov["days_weakest"],
                        "days_strongest": cov["days_strongest"],
                    })

                    def _f(v: float) -> str:
                        return f"{v:.3f}" if not (isinstance(v, float) and np.isnan(v)) else "nan"

                    print(
                        f"  user={str(uid):<6}  "
                        f"time={elapsed_ms:6.1f}ms  "
                        f"ga={_f(ga)}  div={_f(div)}  "
                        f"cr={_f(cr)}  dr={_f(dr)}"
                    )

                row: dict = {
                    "configuration":                config,
                    "goal_align":                   _safe_mean(ga_scores),
                    "diversity_score":              _safe_mean(div_scores),
                    "constraint_resp":              _safe_mean(cr_scores),
                    "dislike_rate":                 _safe_mean(dr_scores),
                    "mean_days_fiber":              _safe_mean(cov_fiber),
                    "mean_days_vitamin_c":          _safe_mean(cov_vitc),
                    "mean_days_weakest_nutrient":   _safe_mean(cov_weakest),
                    "mean_days_strongest_nutrient": _safe_mean(cov_strongest),
                    "time_ms":  round(float(np.mean(times_ms)), 2) if times_ms else float("nan"),
                    "n_users":  len(times_ms),
                }
                if isinstance(ev, CollabFilteringEvaluator):
                    _rec = getattr(ev, "_rec", None)
                    _n_hist = len(getattr(_rec, "_product_titles", []))
                    _n_cat  = len(getattr(getattr(_rec, "_catalogue", None), "index", []))
                    row["history_coverage"] = (
                        round(_n_hist / _n_cat, 4) if _n_cat > 0 else float("nan")
                    )
                valid_ws = [v for v in taste_ws if not (isinstance(v, float) and np.isnan(v))]
                if valid_ws:
                    row.update({
                        "taste_weight":     _safe_mean(taste_ws),
                        "nutrition_weight": _safe_mean(nutri_ws),
                        "env_weight":       _safe_mean(env_ws),
                    })
                rows.append(row)
                all_per_user.append({"config": config, "users": per_user_rows})

    results = pd.DataFrame(rows)
    _print_summary(results, all_per_user)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    results.to_csv(output, index=False)
    print(f"\nResults saved: {output}")

    # Persist updated goal-weight cache
    if goal_cache_path and shared_cache:
        os.makedirs(os.path.dirname(os.path.abspath(goal_cache_path)), exist_ok=True)
        with open(goal_cache_path, "w") as f:
            json.dump(shared_cache, f, indent=2)
        print(f"Goal-weight cache saved: {goal_cache_path}")

    return results


def _fmt_val(v: float, width: int = 11) -> str:
    try:
        fv = float(v)
        if np.isnan(fv):
            return f"{'nan':>{width}}"
        return f"{fv:>{width}.4f}"
    except (TypeError, ValueError):
        return f"{'nan':>{width}}"


def _print_summary(results: pd.DataFrame, all_per_user: list[dict]) -> None:
    col_w = 36
    width = 102
    print(f"\n{'=' * width}")
    print("  EVALUATION SUMMARY")
    print(f"{'=' * width}")
    print(
        f"  {'Configuration':<{col_w}}"
        f"{'GoalAlign':>11}"
        f"{'Diversity':>11}"
        f"{'CnstrRsp':>10}"
        f"{'DislikeR':>10}"
        f"{'Time(ms)':>11}"
        f"{'Users':>7}"
    )
    print("  " + "-" * (width - 2))
    for _, row in results.iterrows():
        t = row["time_ms"]
        t_str = f"{t:>11.2f}" if not (isinstance(t, float) and np.isnan(t)) else f"{'nan':>11}"
        print(
            f"  {row['configuration']:<{col_w}}"
            f"{_fmt_val(row['goal_align'])}"
            f"{_fmt_val(row['diversity_score'])}"
            f"{_fmt_val(row.get('constraint_resp', float('nan')), 10)}"
            f"{_fmt_val(row.get('dislike_rate', float('nan')), 10)}"
            f"{t_str}"
            f"{int(row['n_users']):>7}"
        )
    print(f"{'=' * width}")
    print("  GoalAlign:  LLM goal weights × normalised mean nutritional values  [0-1]")
    print("  Diversity:  avg pairwise cosine distance within rec list  [0-1, higher = more varied]")
    print("  CnstrRsp:   fraction of recs passing hard constraints  [0-1, higher = better]")
    print("  DislikeR:   fraction of recs matching user dislikes  [0-1, lower = better]")
    print("  DaysFiber/VitC: ANSES coverage days for fiber and vitamin C")
    print("  DaysWeak/Strong: ANSES coverage for weakest/strongest nutrient in the basket")
    print(f"{'=' * width}")

    for entry in all_per_user:
        _print_per_user_breakdown(entry["config"], entry["users"])


def _print_per_user_breakdown(config: str, per_user: list[dict]) -> None:
    if not per_user:
        return
    width = 88
    print(f"\n{'=' * width}")
    print(f"  PER-USER BREAKDOWN -- {config}")
    print(f"{'=' * width}")
    print(
        f"  {'user_id':<10}"
        f"{'GoalAlign':>11}"
        f"{'Diversity':>11}"
        f"{'CnstrRsp':>10}"
        f"{'DislikeR':>10}"
        f"{'Time(ms)':>11}"
    )
    print("  " + "-" * (width - 2))
    for row in per_user:
        t = row["time_ms"]
        t_str = f"{t:>11.1f}" if not (isinstance(t, float) and np.isnan(t)) else f"{'nan':>11}"
        print(
            f"  {str(row['user_id']):<10}"
            f"{_fmt_val(row['ga'])}"
            f"{_fmt_val(row['div'])}"
            f"{_fmt_val(row.get('cr', float('nan')), 10)}"
            f"{_fmt_val(row.get('dr', float('nan')), 10)}"
            f"{t_str}"
        )
    print(f"{'=' * width}")


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    _BASE      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _CATALOGUE = os.path.join(_BASE, "data", "clean", "amanda_products_clean.xlsx")
    _USERS     = os.path.join(_BASE, "data", "clean", "amanda_users_clean.xlsx")
    _HISTORY   = os.path.join(_BASE, "data", "raw", "amanda_purchase_history_expanded.xlsx")

    parser = argparse.ArgumentParser(description="Evaluate Amanda recommendation baselines.")
    parser.add_argument("--k",       type=int, default=5,
                        help="Recommendations per user (default: 5)")
    parser.add_argument("--n-users", type=int, default=None,
                        help="Number of test users to evaluate (default: all)")
    parser.add_argument("--output",  type=str, default="eval_results.csv",
                        help="Output CSV path (default: eval_results.csv)")
    parser.add_argument("--goal-cache", type=str,
                        default=os.path.join(_BASE, "results", "goal_weights_cache.json"),
                        help="Path to persist LLM goal-weight cache (default: results/goal_weights_cache.json)")
    args = parser.parse_args()

    print("Loading data...")
    products_df = pd.read_excel(_CATALOGUE)
    users_df    = pd.read_excel(_USERS)

    n = min(args.n_users, len(users_df)) if args.n_users else len(users_df)
    test_users: list[Any] = list(range(n))
    print(f"Test users : {n}  |  k={args.k}  |  output={args.output}")

    evaluators: list[BaselineEvaluator] = [
        ContentBasedEvaluator(products_df, users_df, _CATALOGUE, _USERS, _HISTORY),
        CollabFilteringEvaluator(products_df, users_df, _CATALOGUE, _USERS, _HISTORY),
        LLMEvaluator(products_df, users_df, _CATALOGUE, _USERS, _HISTORY),
    ]

    try:
        evaluators.append(
            Phase2PipelineEvaluator(products_df, users_df, _CATALOGUE, _USERS, _HISTORY)
        )
        print("Phase2-Pipeline evaluator loaded.")
    except Exception as exc:
        print(f"Phase2-Pipeline evaluator skipped ({type(exc).__name__}: {exc})")

    run_evaluation(evaluators, test_users, k=args.k, output=args.output, goal_cache_path=args.goal_cache)
