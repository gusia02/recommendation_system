"""
Adaptive weight computation for the Phase 2 scoring step.

Four weights control how much each signal contributes to the final candidate score:
  w_text        — semantic text similarity (taste / preference fit)
  w_nutrition   — goal-weighted micronutrient alignment
  w_environment — environmental impact score
  w_struct      — structured profile similarity (always 0.0; kept for diagnostics)

Weights always sum to 1.0. w_struct is fixed at 0.0 — s_struct is still
computed and included in output for diagnostic purposes only.

get_personalised_weights() from baselines.utils is the single source of truth
for weight derivation across all recommendation methods.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


def get_adaptive_weights(
    user_id: str,
    user_row: "pd.Series | None",
    goal_weights_cache: dict,
    basket: "list | None" = None,
    catalogue_df: "pd.DataFrame | None" = None,
    target_days: float = 3.0,
) -> dict[str, float]:
    """
    Return profile-derived scoring weights for a given user, optionally adjusted
    by current basket nutritional coverage via get_basket_aware_weights().

    When basket and catalogue_df are supplied, weights shift toward nutrition (low
    basket coverage) or taste (high coverage). Falls back to static profile weights
    when basket is absent or nothing matches the catalogue.

    Parameters
    ----------
    user_id           : str (unused internally; kept for backward compat)
    user_row          : user profile row; None → equal taste/nutrition split
    goal_weights_cache: unused internally; kept for backward compat
    basket            : product IDs or names already in the basket (optional)
    catalogue_df      : full catalogue DataFrame (required for basket-aware mode)
    target_days       : nutritional coverage target in days (default 3.0)

    Returns
    -------
    dict with keys w_text, w_nutrition, w_environment, w_struct summing to 1.0.
    w_struct is always 0.0.
    """
    from baselines.utils import get_personalised_weights, get_basket_aware_weights
    if basket and catalogue_df is not None and user_row is not None:
        weights = get_basket_aware_weights(user_row, basket, catalogue_df, target_days)
    else:
        weights = get_personalised_weights(user_row)
    return {
        "w_text":        weights["taste"],
        "w_nutrition":   weights["nutrition"],
        "w_environment": weights["environmental"],
        "w_struct":      0.0,
    }
