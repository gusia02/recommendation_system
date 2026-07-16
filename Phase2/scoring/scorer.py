"""
Phase 2 — candidate scoring with adaptive weights.

Combines four signals per candidate:
  s_struct      cosine similarity between user and product 17-dim struct vectors → [0, 1]
                (w_struct is always 0.0 — kept for diagnostics only)
  s_text        cosine from FAISS IndexFlatIP, rescaled (raw+1)/2 → [0, 1]; s_text_raw is the raw value
  s_nutrition   weighted alignment of product nutrients with user goal weights → [0, 1]
  s_environment blended environmental score (CO2, env_score_mpt, bio, local) → [0, 1]

final_score = w_text * s_text + w_nutrition * s_nutrition + w_environment * s_environment

Usage
-----
from Phase2.scoring.scorer import Scorer

scorer = Scorer(catalogue_df, "data/processed/goal_weights_cache_534.json")
results = scorer.score(candidates, user_id, mode, user_sv, user_tv, user_row=user_row)
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(ROOT))

from Phase1.encoders.item_encoder import product_struct_vec, STRUCT_AXES
from baselines.goal_weights_cache import ALL_AXES, default_weights
from baselines.nutritional_targets import is_nutrition_excluded, get_capped_nutrient_value, BETA_CAROTENE_CAP
from Phase2.scoring.weights import get_adaptive_weights

logger = logging.getLogger(__name__)

# All axes that might appear in a user's goal weight dict (ALL_AXES plus any
# axes dynamically added by compute_weights_for_user, e.g. energy_kcal_per_100g)
_SCORE_AXES = list(dict.fromkeys(ALL_AXES + STRUCT_AXES))

ACTIVE_GOAL_AXIS_THRESHOLD = 0.1  # min |goal_weight| for an axis to count toward s_nutrition


def _safe_float(val: object) -> float:
    try:
        return float(val)
    except (ValueError, TypeError):
        return float("nan")


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity; returns 0.0 when either vector has zero norm."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class Scorer:
    """Combines struct/text/nutrition/environment signals into an adaptive-weighted candidate score."""

    def __init__(self, catalogue_df: pd.DataFrame, goal_weights_cache_path: str) -> None:
        """Precompute per-axis normalisation ranges, struct vectors, and load the goal-weights cache."""
        self._catalogue = catalogue_df.copy().reset_index(drop=True)
        if "product_id" not in self._catalogue.columns:
            self._catalogue.insert(
                0, "product_id",
                [f"P{i + 1:04d}" for i in range(len(self._catalogue))]
            )

        self._products: dict[str, pd.Series] = {
            str(row["product_id"]): row
            for _, row in self._catalogue.iterrows()
        }

        # Precompute dataset min/max for all axes that may appear in goal weights
        # (ALL_AXES + STRUCT_AXES covers energy_kcal_per_100g and other dynamic axes)
        self._col_min: dict[str, float] = {}
        self._col_max: dict[str, float] = {}
        for axis in _SCORE_AXES:
            if axis in self._catalogue.columns:
                vals = pd.to_numeric(self._catalogue[axis], errors="coerce").dropna()
                self._col_min[axis] = float(vals.min()) if len(vals) else 0.0
                self._col_max[axis] = float(vals.max()) if len(vals) else 1.0
                # Cap beta-carotene max so outlier carrot variants don't compress scores.
                if axis == "beta_carotene_ug_per_100g":
                    self._col_max[axis] = min(self._col_max[axis], BETA_CAROTENE_CAP)
            else:
                self._col_min[axis] = 0.0
                self._col_max[axis] = 1.0

        # Precompute min/max for environmental continuous axes (co2, env_score_mpt)
        self._env_col_min: dict[str, float] = {}
        self._env_col_max: dict[str, float] = {}
        for axis in ("co2_kg_per_kg", "env_score_mpt"):
            if axis in self._catalogue.columns:
                vals = pd.to_numeric(self._catalogue[axis], errors="coerce").dropna()
                self._env_col_min[axis] = float(vals.min()) if len(vals) else 0.0
                self._env_col_max[axis] = float(vals.max()) if len(vals) else 1.0
            else:
                self._env_col_min[axis] = 0.0
                self._env_col_max[axis] = 1.0

        # Weight per env axis = 1/n_present so s_environment is always in [0, 1]
        _env_all_axes = ("co2_kg_per_kg", "env_score_mpt", "bio", "local")
        self._env_present_axes: list[str] = [
            ax for ax in _env_all_axes
            if ax in self._catalogue.columns and self._catalogue[ax].notna().any()
        ]
        self._env_weight_per_axis: float = (
            1.0 / len(self._env_present_axes) if self._env_present_axes else 0.0
        )

        # Precompute NaN-imputed struct vectors for all products (column medians)
        raw = np.stack([product_struct_vec(row) for _, row in self._catalogue.iterrows()])
        medians = np.nanmedian(raw, axis=0)
        for c in range(raw.shape[1]):
            mask = np.isnan(raw[:, c])
            if mask.any():
                raw[mask, c] = medians[c] if not np.isnan(medians[c]) else 0.0
        self._struct_vecs: dict[str, np.ndarray] = {
            str(self._catalogue.iloc[i]["product_id"]): raw[i].astype(np.float32)
            for i in range(len(self._catalogue))
        }

        p = Path(goal_weights_cache_path)
        if not p.exists():
            raise FileNotFoundError(
                f"Goal weights cache not found: {p}. "
                "Build it via baselines/goal_weights_cache.py first."
            )
        with open(p, encoding="utf-8") as fh:
            self._cache: dict[str, dict[str, float]] = json.load(fh)

        logger.info(
            "Scorer ready: %d products, %d cached users, %d nutrition axes.",
            len(self._products), len(self._cache), len(ALL_AXES),
        )

    def score(
        self,
        candidates: list[dict],
        user_id: str,
        mode: str,
        user_struct_vec: np.ndarray,
        user_text_vec: np.ndarray,
        user_row: "pd.Series | None" = None,
        basket: "list | None" = None,
        target_days: float = 3.0,
    ) -> list[dict]:
        """
        Score and re-rank retriever candidates using adaptive weights.

        Parameters
        ----------
        candidates      : list[dict] from Retriever.retrieve()
                          each dict must have: product_id, product_name, text_score
        user_id         : str
        mode            : recommendation mode string (controls weight allocation)
        user_struct_vec : (17,) float32 from user_encoder.user_struct_vec()
        user_text_vec   : (384,) float32 L2-normalised, from sentence encoder

        Returns
        -------
        list[dict] sorted by score descending, each containing:
          product_id, product_name, score,
          s_struct, s_text, s_nutrition, s_environment,
          w_struct, w_text, w_nutrition, w_environment
        """
        weights       = get_adaptive_weights(
            user_id, user_row, self._cache,
            basket=basket, catalogue_df=self._catalogue, target_days=target_days,
        )
        w_struct      = weights["w_struct"]        # always 0.0; kept for diagnostics
        w_text        = weights["w_text"]
        w_nutrition   = weights["w_nutrition"]
        w_environment = weights["w_environment"]

        goal_weights  = self._cache.get(user_id) or default_weights()
        active_axes   = [(ax, gw) for ax, gw in goal_weights.items() if abs(gw) > ACTIVE_GOAL_AXIS_THRESHOLD]
        max_nutrition = sum(abs(gw) for _, gw in active_axes) or 1.0

        u_sv = user_struct_vec.astype(np.float32)

        scored: list[dict] = []
        for cand in candidates:
            pid = cand["product_id"]
            row = self._products.get(pid)
            if row is None:
                logger.warning("product_id %s not found in catalogue — skipping.", pid)
                continue

            # ── s_struct: cosine similarity remapped to [0, 1] ────────────────
            prod_sv  = self._struct_vecs.get(pid)
            if prod_sv is None:
                prod_sv = product_struct_vec(row).astype(np.float32)
            cos      = _cosine_sim(u_sv, prod_sv)
            s_struct = (cos + 1.0) / 2.0

            # ── s_text: cosine from IndexFlatIP, rescaled [-1, 1] → [0, 1] ──
            s_text_raw = float(cand.get("text_score", 0.0))
            s_text     = (s_text_raw + 1.0) / 2.0

            # ── s_nutrition: goal-weighted nutrient alignment ─────────────────
            nutrition_sum = 0.0
            for axis, gw in active_axes:
                raw_val = _safe_float(row.get(axis, np.nan))
                if np.isnan(raw_val):
                    continue
                val = get_capped_nutrient_value(row, axis)
                col_min = self._col_min.get(axis, 0.0)
                col_max = self._col_max.get(axis, 1.0)
                span    = col_max - col_min
                norm_v  = max(0.0, min(1.0,
                    (val - col_min) / span if span > 0.0 else 0.5
                ))
                # Positive weight → want more (higher product value = better)
                # Negative weight → want less (lower product value = better)
                if gw > 0:
                    nutrition_sum += gw * norm_v
                else:
                    nutrition_sum += abs(gw) * (1.0 - norm_v)
            s_nutrition = nutrition_sum / max_nutrition
            if is_nutrition_excluded(row):
                s_nutrition = 0.0

            # ── s_environment: blended env score ─────────────────────────────
            # Weight per axis = 1/n_present so s_environment is always in [0, 1].
            # co2 (lower=better, inverted), env_score_mpt (higher=better),
            # bio / local (binary 0/1).  NaN or absent axis → skip.
            env_sum = 0.0
            w = self._env_weight_per_axis
            for axis in ("co2_kg_per_kg", "env_score_mpt", "bio", "local"):
                val = _safe_float(row.get(axis, np.nan))
                if np.isnan(val):
                    continue
                if axis in ("bio", "local"):
                    env_sum += w * max(0.0, min(1.0, val))
                else:
                    col_min = self._env_col_min.get(axis, 0.0)
                    col_max = self._env_col_max.get(axis, 1.0)
                    span    = col_max - col_min
                    norm_v  = max(0.0, min(1.0, (val - col_min) / span if span > 0.0 else 0.5))
                    env_sum += w * (1.0 - norm_v if axis == "co2_kg_per_kg" else norm_v)
            s_environment = env_sum

            final_score = (
                w_struct      * s_struct
                + w_text      * s_text
                + w_nutrition * s_nutrition
                + w_environment * s_environment
            )

            scored.append({
                "product_id":    pid,
                "product_name":  cand.get("product_name", ""),
                "score":         round(final_score, 6),
                "s_struct":      round(s_struct, 6),
                "s_text_raw":    round(s_text_raw, 6),
                "s_text":        round(s_text, 6),
                "s_nutrition":   round(s_nutrition, 6),
                "s_environment": round(s_environment, 6),
                "w_struct":      round(w_struct, 6),
                "w_text":        round(w_text, 6),
                "w_nutrition":   round(w_nutrition, 6),
                "w_environment": round(w_environment, 6),
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        logger.debug(
            "Scored %d candidates for %s (text=%.2f nutr=%.2f env=%.2f struct=%.2f).",
            len(scored), user_id, w_text, w_nutrition, w_environment, w_struct,
        )
        return scored
