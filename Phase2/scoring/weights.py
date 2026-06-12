"""
Adaptive weight computation for the Phase 2 scoring step.

Three weights control how much each signal contributes to the final candidate score:
  w_struct    — structured nutritional profile similarity
  w_text      — semantic text similarity
  w_nutrition — goal-weighted micronutrient alignment

Weights always sum to 1.0.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_MODE_WEIGHTS: dict[str, dict[str, float]] = {
    "nutritional_goals":   {"w_nutrition": 0.6, "w_struct": 0.3, "w_text": 0.1},
    "basket_complement":   {"w_text": 0.6,      "w_struct": 0.2, "w_nutrition": 0.2},
    "what_you_might_like": {"w_text": 0.5,      "w_struct": 0.3, "w_nutrition": 0.2},
}

_DEFAULT_WEIGHTS: dict[str, float] = {"w_struct": 0.4, "w_text": 0.4, "w_nutrition": 0.2}


def get_adaptive_weights(
    user_id: str,
    goal_weights_cache: dict,
    mode: str,
) -> dict[str, float]:
    """
    Return adaptive scoring weights for a given user and recommendation mode.

    Parameters
    ----------
    user_id           : str
    goal_weights_cache: {user_id: {axis: weight}} from goal_weights_cache.py
    mode              : "nutritional_goals" | "basket_complement" |
                        "what_you_might_like" | any string (falls back to default)

    Returns
    -------
    dict with keys w_struct, w_text, w_nutrition always summing to 1.0.
    """
    w = dict(_MODE_WEIGHTS.get(mode, _DEFAULT_WEIGHTS))

    user_gw = goal_weights_cache.get(user_id, {})
    if any(v > 0.7 or v < 0.3 for v in user_gw.values()):
        w["w_nutrition"] += 0.1
        w["w_text"]      -= 0.1
        w["w_text"]       = max(0.0, w["w_text"])
        total = sum(w.values())
        if abs(total - 1.0) > 1e-9:
            w = {k: v / total for k, v in w.items()}
        logger.debug(
            "Boosted w_nutrition for %s in mode '%s' (strong goal weights detected).",
            user_id, mode,
        )

    return w
