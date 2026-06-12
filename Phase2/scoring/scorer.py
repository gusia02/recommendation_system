"""
Phase 2 — candidate scoring with adaptive weights.

Combines three signals per candidate:
  s_struct    cosine similarity between user and product 17-dim struct vectors → [0, 1]
  s_text      cosine similarity from FAISS retriever (inner product, already in [-1, 1])
  s_nutrition weighted alignment of product nutrients with user goal weights → [0, 1]

final_score = w_struct * s_struct + w_text * s_text + w_nutrition * s_nutrition

Usage
-----
from Phase2.scoring.scorer import Scorer

scorer = Scorer(catalogue_df, "data/processed/goal_weights_cache.json")
results = scorer.score(candidates, user_id, mode, user_sv, user_tv)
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
from Phase2.scoring.weights import get_adaptive_weights

logger = logging.getLogger(__name__)

# All axes that might appear in a user's goal weight dict (ALL_AXES plus any
# axes dynamically added by compute_weights_for_user, e.g. energy_kcal_per_100g)
_SCORE_AXES = list(dict.fromkeys(ALL_AXES + STRUCT_AXES))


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

    def __init__(self, catalogue_df: pd.DataFrame, goal_weights_cache_path: str) -> None:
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
            else:
                self._col_min[axis] = 0.0
                self._col_max[axis] = 1.0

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
          s_struct, s_text, s_nutrition,
          w_struct, w_text, w_nutrition
        """
        weights     = get_adaptive_weights(user_id, self._cache, mode)
        w_struct    = weights["w_struct"]
        w_text      = weights["w_text"]
        w_nutrition = weights["w_nutrition"]

        goal_weights  = self._cache.get(user_id) or default_weights()
        active_axes   = [(ax, gw) for ax, gw in goal_weights.items() if abs(gw) > 0.1]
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

            # ── s_text: inner product from retriever (cosine, L2-normalised) ──
            s_text = float(cand.get("text_score", 0.0))

            # ── s_nutrition: goal-weighted nutrient alignment ─────────────────
            nutrition_sum = 0.0
            for axis, gw in active_axes:
                val = _safe_float(row.get(axis, np.nan))
                if np.isnan(val):
                    continue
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

            final_score = w_struct * s_struct + w_text * s_text + w_nutrition * s_nutrition

            scored.append({
                "product_id":   pid,
                "product_name": cand.get("product_name", ""),
                "score":        round(final_score, 6),
                "s_struct":     round(s_struct, 6),
                "s_text":       round(s_text, 6),
                "s_nutrition":  round(s_nutrition, 6),
                "w_struct":     round(w_struct, 6),
                "w_text":       round(w_text, 6),
                "w_nutrition":  round(w_nutrition, 6),
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        logger.debug(
            "Scored %d candidates for %s (mode=%s, weights: struct=%.2f text=%.2f nutr=%.2f).",
            len(scored), user_id, mode, w_struct, w_text, w_nutrition,
        )
        return scored
