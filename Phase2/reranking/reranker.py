"""
Phase 2 — diversity-aware candidate reranker.

Applies four post-processing steps on top of Scorer output:
  1. Soft dislike penalty  (score × 0.3 for disliked products)
  2. Flavour-pairing boost (score × 1.3 when basket_ids is non-empty)
  3. Greedy nutrient-diversity selection
  4. Human-readable reason generation per recommendation

Basket awareness is triggered automatically whenever basket_ids is non-empty —
no separate mode is required. Basket items are excluded from results; paired
items are boosted and receive pairing-based reasons.

Usage
-----
from Phase2.reranking.reranker import Reranker

reranker = Reranker(catalogue_df, "data/processed/flavour_pairings_534.json", users_df)
results  = reranker.rerank(scored_candidates, user_id, mode, k=10)
# with basket:
results  = reranker.rerank(scored_candidates, user_id, "personalised", k=10,
                           basket_ids=["P0001", "P0003"])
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

from Phase1.encoders.item_encoder import STRUCT_AXES
from baselines.goal_weights_cache import (
    ALL_AXES,
    DISPLAY_NAMES,
    GOAL_LABELS,
    UNITS,
    compute_weights_for_user,
)
from baselines.nutritional_targets import get_gap_filling_products
from baselines.utils import get_family

logger = logging.getLogger(__name__)

# All axes that may carry a meaningful goal weight (incl. dynamically added ones)
_CANDIDATE_AXES = list(dict.fromkeys(ALL_AXES + ["energy_kcal_per_100g"] + STRUCT_AXES))

SOFT_DISLIKE_PENALTY      = 0.3   # score multiplier for disliked products
PAIRING_BOOST             = 1.3   # score multiplier for basket-paired products
NUTRIENT_OVERLAP_PENALTY  = 0.5   # score multiplier when primary_nutrient already covered
FAMILY_OVERLAP_PENALTY    = 0.6   # score multiplier when product family already covered
CANDIDATE_POOL_MULTIPLIER = 3     # top 3*k candidates considered before reranking
ENV_DOMINANT_THRESHOLD    = 0.45  # s_environment above which an eco-reason is generated
MIN_GAP_SLOTS             = 2     # minimum gap-filling slots reserved when basket is non-empty


def _safe_float(val: object) -> float:
    try:
        return float(val)
    except (ValueError, TypeError):
        return float("nan")


class Reranker:
    """Applies dislike/pairing adjustments, diversity selection, and reason generation to scored candidates."""

    def __init__(
        self,
        catalogue_df: pd.DataFrame,
        pairings_path: str,
        users_df: pd.DataFrame,
    ) -> None:
        """Load the catalogue, flavour pairings, and precompute per-axis normalisation ranges."""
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

        p = Path(pairings_path)
        if p.exists():
            with open(p, encoding="utf-8") as fh:
                self._pairings: dict = json.load(fh)
            logger.info("Loaded pairings for %d products.", len(self._pairings))
        else:
            self._pairings = {}
            logger.warning("Pairings file not found: %s — basket boost disabled.", p)

        if "user_id" in users_df.columns:
            self._users = users_df.set_index("user_id")
        else:
            self._users = users_df

        # Precompute per-axis min, max, 60th-percentile across the catalogue
        self._col_min: dict[str, float] = {}
        self._col_max: dict[str, float] = {}
        self._col_p60: dict[str, float] = {}
        for axis in _CANDIDATE_AXES:
            if axis in self._catalogue.columns:
                vals = pd.to_numeric(self._catalogue[axis], errors="coerce").dropna()
                if len(vals):
                    self._col_min[axis] = float(vals.min())
                    self._col_max[axis] = float(vals.max())
                    self._col_p60[axis] = float(np.percentile(vals, 60))
                else:
                    self._col_min[axis] = 0.0
                    self._col_max[axis] = 1.0
                    self._col_p60[axis] = 0.6
            else:
                self._col_min[axis] = 0.0
                self._col_max[axis] = 1.0
                self._col_p60[axis] = 0.6

        logger.info("Reranker ready: %d products.", len(self._products))

    # ── internal helpers ──────────────────────────────────────────────────────

    def _normalize(self, axis: str, val: float) -> float:
        """Min-max normalise val for axis to [0, 1] using catalogue-wide bounds."""
        col_min = self._col_min.get(axis, 0.0)
        col_max = self._col_max.get(axis, 1.0)
        span = col_max - col_min
        return max(0.0, min(1.0, (val - col_min) / span)) if span > 0.0 else 0.5

    def _primary_nutrient(
        self, row: pd.Series, goal_weights: dict[str, float]
    ) -> str | None:
        """Axis (goal_weight > 0.2) for which the product has the highest normalised value."""
        best_axis: str | None = None
        best_norm = -1.0
        for axis, gw in goal_weights.items():
            if gw <= 0.2:
                continue
            val = _safe_float(row.get(axis, np.nan))
            if np.isnan(val):
                continue
            norm = self._normalize(axis, val)
            if norm > best_norm:
                best_norm = norm
                best_axis = axis
        return best_axis

    def _is_disliked(self, product_name: str, disliked_tokens: list[str]) -> bool:
        """Return True if any disliked token appears in the product name."""
        name_lower = product_name.lower()
        return any(tok in name_lower for tok in disliked_tokens)

    def _pairing_reason(self, candidate_id: str, basket_ids: list[str]) -> str | None:
        """Return the first pairing reason that links candidate_id to any basket item."""
        for bid in basket_ids:
            for p in self._pairings.get(bid, {}).get("pairings", []):
                if str(p.get("product_id", "")) == candidate_id:
                    reason = str(p.get("reason", "")).strip()
                    if reason:
                        return reason
        return None

    def _build_reason(
        self,
        cand: dict,
        row: pd.Series,
        goal_weights: dict[str, float],
        goal_name: str,
        basket_ids: list[str],
        liked_foods: str,
        scoring_weights: dict[str, float],
    ) -> str:
        """Build the reason string, in priority order: basket pairing -> environment -> nutrition -> taste -> fallback."""
        # Priority 1: basket pairing always takes precedence
        if basket_ids:
            reason = self._pairing_reason(cand["product_id"], basket_ids)
            if reason:
                return reason

        w_text        = scoring_weights.get("w_text", 0.0)
        w_nutrition   = scoring_weights.get("w_nutrition", 0.0)
        w_environment = scoring_weights.get("w_environment", 0.0)
        s_environment = float(cand.get("s_environment", 0.0))

        dominant = max(
            ("w_text", w_text),
            ("w_nutrition", w_nutrition),
            ("w_environment", w_environment),
            key=lambda x: x[1],
        )[0]

        # Priority 2: environment dominant and product is eco-friendly
        if dominant == "w_environment" and s_environment > ENV_DOMINANT_THRESHOLD:
            bio_val = _safe_float(row.get("bio", 0))
            co2_val = _safe_float(row.get("co2_kg_per_kg", np.nan))
            env_val = _safe_float(row.get("env_score_mpt", np.nan))
            co2_p60 = self._col_p60.get("co2_kg_per_kg")
            env_p60 = self._col_p60.get("env_score_mpt")
            highlights = []
            if bio_val == 1.0:
                highlights.append("organic")
            if co2_p60 is not None and not np.isnan(co2_val) and co2_val < co2_p60:
                highlights.append("low carbon footprint")
            if env_p60 is not None and not np.isnan(env_val) and env_val >= env_p60:
                highlights.append("strong environmental score")
            detail = highlights[0] if highlights else "eco-friendly profile"
            return (
                f"An environmentally conscious choice — {detail} "
                f"and well suited to your sustainability preferences."
            )

        # Priority 3: nutrition dominant and qualifying nutrient above 60th percentile
        if dominant == "w_nutrition":
            primary = cand.get("primary_nutrient")
            if primary:
                val = _safe_float(row.get(primary, np.nan))
                p60 = self._col_p60.get(primary, 0.0)
                if not np.isnan(val) and val >= p60:
                    display = DISPLAY_NAMES.get(primary, primary)
                    unit    = UNITS.get(primary, "")
                    label   = GOAL_LABELS.get(goal_name, goal_name)
                    return (
                        f"Rich in {display} ({val:.1f}{unit}/100g), "
                        f"directly supporting your {label}."
                    )

        # Priority 4: taste dominant
        if dominant == "w_text":
            if liked_foods:
                return f"Matches your taste profile and preference for {liked_foods}."
            return "Matches your taste profile."

        return "A well-rounded choice that aligns with your profile."

    # ── public API ────────────────────────────────────────────────────────────

    def rerank(
        self,
        scored_candidates: list[dict],
        user_id: str,
        mode: str,
        k: int = 10,
        basket_ids: list[str] | None = None,
    ) -> list[dict]:
        """
        Rerank scored candidates with penalties, diversity, and basket boosts.

        Parameters
        ----------
        scored_candidates : list[dict] from Scorer.score(), sorted by score desc
        user_id           : str
        mode              : "what_you_might_like" | "nutritional_goals" |
                            "personalised" | any string
        k                 : number of final recommendations to return
        basket_ids        : product_ids already in user's basket; triggers boost and exclusion

        Returns
        -------
        list of up to k dicts:
          rank, product_id, product_name, score,
          s_struct, s_text, s_nutrition, primary_nutrient, reason
        """
        if basket_ids is None:
            basket_ids = []

        # ── 1. Top CANDIDATE_POOL_MULTIPLIER*k candidates ─────────────────────
        pool = [dict(c) for c in scored_candidates[:CANDIDATE_POOL_MULTIPLIER * k]]

        # ── 2. Resolve user context ───────────────────────────────────────────
        disliked_tokens: list[str] = []
        goal_weights: dict[str, float] = {}
        goal_name = ""
        liked_foods = ""
        try:
            user_row = self._users.loc[user_id]
            raw_dislikes = str(user_row.get("disliked_foods", "") or "")
            disliked_tokens = [
                t.strip().lower()
                for t in raw_dislikes.split(",")
                if t.strip() and str(t.strip()).lower() != "nan"
            ]
            goal_weights = compute_weights_for_user(user_row)
            goal_name    = str(user_row.get("main_goal", "") or "")
            liked_foods  = str(user_row.get("liked_foods", "") or "").strip()
            if not liked_foods:
                liked_foods = str(user_row.get("taste_profile", "") or "").strip()
        except KeyError:
            logger.warning(
                "user_id %s not found in users — skipping user-specific reranking.", user_id
            )

        # ── 3. Soft dislike penalty ───────────────────────────────────────────
        for cand in pool:
            if disliked_tokens and self._is_disliked(str(cand.get("product_name", "")), disliked_tokens):
                cand["score"] = cand["score"] * SOFT_DISLIKE_PENALTY

        # ── 4. Basket-pairing boost (whenever basket is non-empty) ───────────
        if basket_ids:
            pairing_ids: set[str] = set()
            for bid in basket_ids:
                for p in self._pairings.get(bid, {}).get("pairings", []):
                    pairing_ids.add(str(p.get("product_id", "")))
            for cand in pool:
                if cand["product_id"] in pairing_ids:
                    cand["score"] = cand["score"] * PAIRING_BOOST

        # ── 5. Assign primary_nutrient ────────────────────────────────────────
        for cand in pool:
            row = self._products.get(cand["product_id"])
            cand["primary_nutrient"] = (
                self._primary_nutrient(row, goal_weights)
                if row is not None else None
            )

        # ── 6. Greedy diversity selection ─────────────────────────────────────
        pool.sort(key=lambda c: c["score"], reverse=True)

        selected: list[dict] = []
        deprioritised: list[dict] = []
        covered: set[str] = set()

        for cand in pool:
            if len(selected) >= k:
                break
            pn = cand.get("primary_nutrient")
            if pn is None or pn not in covered:
                selected.append(cand)
                if pn is not None:
                    covered.add(pn)
            else:
                penalised = dict(cand)
                penalised["score"] = cand["score"] * NUTRIENT_OVERLAP_PENALTY
                deprioritised.append(penalised)

        if len(selected) < k:
            deprioritised.sort(key=lambda c: c["score"], reverse=True)
            selected.extend(deprioritised[:k - len(selected)])

        selected = selected[:k]

        # ── 6b. Family diversity second pass ─────────────────────────────────
        selected_pids: set[str] = {c["product_id"] for c in selected}
        final_selected: list[dict] = []
        displaced: list[dict] = []
        covered_families: set[str] = set()

        for cand in selected:
            fam = get_family(cand.get("product_name", ""))
            if fam not in covered_families:
                final_selected.append(cand)
                covered_families.add(fam)
            else:
                penalised = dict(cand)
                penalised["score"] = cand["score"] * FAMILY_OVERLAP_PENALTY
                displaced.append(penalised)

        if len(final_selected) < k:
            # Use the full pool (candidates not yet selected) so we can swap in
            # diverse items not considered in the nutrient pass.
            reserve = [
                c for c in pool
                if c["product_id"] not in selected_pids
            ]
            reserve.sort(key=lambda c: c["score"], reverse=True)
            reserve.extend(displaced)

            added_pids: set[str] = set()
            # First pass: prefer diverse families
            for cand in reserve:
                if len(final_selected) >= k:
                    break
                pid = cand["product_id"]
                if pid in added_pids:
                    continue
                fam = get_family(cand.get("product_name", ""))
                if fam not in covered_families:
                    final_selected.append(cand)
                    covered_families.add(fam)
                    added_pids.add(pid)

            # Second pass: fill remaining slots with anything not yet added
            if len(final_selected) < k:
                for cand in reserve:
                    if len(final_selected) >= k:
                        break
                    pid = cand["product_id"]
                    if pid not in added_pids:
                        final_selected.append(cand)
                        added_pids.add(pid)

        selected = final_selected[:k]

        # ── 7. Generate reasons and assemble output ───────────────────────────
        # Extract scoring weights from first candidate (same for all candidates)
        scoring_weights: dict[str, float] = {}
        if selected:
            first = selected[0]
            scoring_weights = {
                "w_text":        float(first.get("w_text", 0.0)),
                "w_nutrition":   float(first.get("w_nutrition", 0.0)),
                "w_environment": float(first.get("w_environment", 0.0)),
            }

        results: list[dict] = []
        for rank, cand in enumerate(selected, 1):
            row = self._products.get(cand["product_id"])
            reason = self._build_reason(
                cand,
                row if row is not None else pd.Series(dtype=object),
                goal_weights,
                goal_name,
                basket_ids,
                liked_foods,
                scoring_weights,
            )
            results.append({
                "rank":             rank,
                "product_id":       cand["product_id"],
                "product_name":     str(cand.get("product_name", "")),
                "score":            round(float(cand["score"]), 6),
                "s_struct":         round(float(cand.get("s_struct", 0.0)), 6),
                "s_text":           round(float(cand.get("s_text", 0.0)), 6),
                "s_nutrition":      round(float(cand.get("s_nutrition", 0.0)), 6),
                "s_environment":    round(float(cand.get("s_environment", 0.0)), 6),
                "primary_nutrient": cand.get("primary_nutrient"),
                "reason":           reason,
            })

        # Gap-filling slots (only when basket provided)
        if basket_ids:
            n_gap    = max(MIN_GAP_SLOTS, k // 5 + 1)
            n_normal = k - n_gap
            results  = results[:n_normal]
            _already = {r["product_id"] for r in results}
            _basket_items = [{"product_id": bid} for bid in basket_ids]
            try:
                _user_row_gap = self._users.loc[user_id]
            except KeyError:
                _user_row_gap = pd.Series(dtype=object)
            try:
                _gap_items = get_gap_filling_products(
                    _basket_items, self._catalogue, _user_row_gap,
                    _already, n_gap,
                )
                for gi in _gap_items:
                    results.append({
                        "rank":             len(results) + 1,
                        "product_id":       gi["product_id"],
                        "product_name":     gi["product_name"],
                        "score":            0.0,
                        "s_struct":         0.0,
                        "s_text":           0.0,
                        "s_nutrition":      0.0,
                        "s_environment":    0.0,
                        "primary_nutrient": None,
                        "reason":           gi["reason"],
                        "gap_fill":         True,
                        "gap_nutrient":     gi["gap_nutrient"],
                    })
            except Exception as exc:
                logger.warning("[Reranker] Gap-filling failed: %s", exc)

        logger.debug(
            "Reranked %d → %d for %s (mode=%s, nutrient coverage: %s).",
            len(pool), len(results), user_id, mode,
            ", ".join(DISPLAY_NAMES.get(ax, ax) for ax in covered) or "none",
        )
        return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    catalogue = pd.read_excel(ROOT / "data" / "clean" / "amanda_products_clean.xlsx")
    users     = pd.read_excel(ROOT / "data" / "clean" / "amanda_users_clean.xlsx")

    from Phase2.retrieval.retriever import Retriever, RETRIEVAL_CANDIDATES
    from Phase2.scoring.scorer import Scorer

    retriever = Retriever(
        index_dir=str(ROOT / "data" / "processed"),
        catalogue_df=catalogue,
        users_df=users,
    )
    scorer = Scorer(catalogue, str(ROOT / "data" / "processed" / "goal_weights_cache_534.json"))
    reranker = Reranker(catalogue, str(ROOT / "data" / "processed" / "flavour_pairings_534.json"), users)

    for uid, mode in [("user_001", "what_you_might_like"), ("user_002", "nutritional_goals")]:
        candidates = retriever.retrieve(uid, mode=mode, k=RETRIEVAL_CANDIDATES)

        user_row = retriever._cf.users.loc[uid]
        from Phase1.encoders.user_encoder import user_struct_vec, user_text_repr
        from sentence_transformers import SentenceTransformer
        _enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        u_sv = user_struct_vec(user_row).astype("float32")
        u_tv = _enc.encode([user_text_repr(user_row)], normalize_embeddings=True,
                           convert_to_numpy=True).astype("float32")[0]

        scored   = scorer.score(candidates, uid, mode, u_sv, u_tv, user_row=user_row)
        reranked = reranker.rerank(scored, uid, mode, k=10)

        print(f"\n{'=' * 72}")
        print(f"  {uid}  mode={mode}")
        print(f"{'=' * 72}")
        print(f"{'#':<4} {'score':>7}  {'primary_nutrient':<24}  product_name")
        print("─" * 72)
        for r in reranked:
            pn = DISPLAY_NAMES.get(r["primary_nutrient"], r["primary_nutrient"] or "—")
            print(f"{r['rank']:<4} {r['score']:>7.4f}  {pn:<24}  {r['product_name']}")
            print(f"     {r['reason']}")
