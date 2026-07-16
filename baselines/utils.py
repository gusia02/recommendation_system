"""Shared utilities for the Amanda recommender baselines."""
from __future__ import annotations

import re
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

MAX_NUTRITION_WEIGHT   = 0.60  # cap on profile-derived nutrition weight
MAX_ENVIRONMENTAL_WEIGHT = 0.40  # cap on profile-derived environmental weight
MIN_TASTE_WEIGHT       = 0.20  # floor ensuring taste always contributes


def get_personalised_weights(user_row: "pd.Series | None") -> dict:
    """
    Derive taste, nutrition, and environmental weights from the user profile.
    Weights always sum to 1.0.
    Returns: { "taste": float, "nutrition": float, "environmental": float }
    """
    import pandas as pd  # noqa: PLC0415

    def _get(field: str) -> str:
        if user_row is None:
            return ""
        v = user_row.get(field, "")
        return str(v).lower().strip() if pd.notna(v) else ""

    def _is_truthy(field: str) -> bool:
        if user_row is None:
            return False
        v = user_row.get(field, None)
        if v is None:
            return False
        try:
            if pd.isna(v):
                return False
        except (TypeError, ValueError):
            pass
        return v is True or str(v).lower().strip() in ("true", "1", "yes", "oui", "vrai")

    # NUTRITION weight: starts at 0.33, boosted by health-oriented profile signals
    nutrition = 0.33
    main_goal = _get("main_goal")
    if any(k in main_goal for k in (
        "health", "nutrition", "fitness", "perte de poids",
        "muscle", "minceur", "diabete", "cholesterol", "sport",
    )):
        nutrition += 0.15

    medical = _get("medical_conditions")
    if medical and medical not in {"aucune", "aucun", "none", "nan", "n/a", ""}:
        nutrition += 0.10

    secondary = _get("secondary_goals")
    if any(k in secondary for k in ("nutrition", "proteine", "fibre")):
        nutrition += 0.05

    nutrition = min(nutrition, MAX_NUTRITION_WEIGHT)

    # ENVIRONMENTAL weight: starts at 0.15, boosted by eco-conscious profile signals
    environmental = 0.15
    # "très élevée" contains "élevée" — one check covers both
    if "élevée" in _get("environmental_importance"):
        environmental += 0.15

    organic_pref = _get("organic_preference")
    if any(k in organic_pref for k in ("toujours", "souvent")):
        environmental += 0.10

    local_pref = _get("local_preference")
    if any(k in local_pref for k in ("toujours", "souvent")):
        environmental += 0.05

    if "élevée" in _get("animal_welfare_importance"):
        environmental += 0.05

    if _is_truthy("prefers_bio"):
        environmental += 0.05

    if _is_truthy("prefers_local"):
        environmental += 0.05

    environmental = min(environmental, MAX_ENVIRONMENTAL_WEIGHT)

    # TASTE fills the remainder; floor ensures taste always contributes
    taste = max(1.0 - nutrition - environmental, MIN_TASTE_WEIGHT)

    # Renormalise to exactly 1.0 (only matters when the taste floor pushes total > 1)
    total = taste + nutrition + environmental
    return {
        "taste":         taste / total,
        "nutrition":     nutrition / total,
        "environmental": environmental / total,
    }


def get_basket_aware_weights(
    user_row: "pd.Series | None",
    basket: "list[str] | None",
    catalogue_df: "pd.DataFrame",
    target_days: float = 3.0,
) -> dict:
    """
    Returns recommendation weights adjusted based on how well the current basket
    already covers the user's nutritional needs.

    Low coverage (mean < 0.5 or any nutrient < 0.3): boost nutrition weight.
    High coverage (mean > 0.8): boost taste weight.
    Medium: use profile-derived weights unchanged.

    When basket is None/empty or nothing matches the catalogue, returns
    get_personalised_weights() unchanged (no extra keys added).

    Returns: {taste, nutrition, environmental} always;
    plus {mean_coverage, min_coverage, coverage_state} when basket is non-empty.
    """
    import logging
    _logger = logging.getLogger(__name__)

    base_weights = get_personalised_weights(user_row)

    if not basket:
        return base_weights

    from baselines.nutritional_targets import (  # noqa: PLC0415
        compute_basket_coverage, BASKET_COVERAGE_NUTRIENTS, NUTRIENT_SHORT,
        NUTRIENT_REPRESENTATION_THRESHOLD,
    )

    # Resolve basket items to {"product_id": ...} dicts.
    # Accepts both product_id strings ("P0001") and product title strings.
    products: list[dict] = []
    if "product_id" in catalogue_df.columns:
        pid_set     = set(catalogue_df["product_id"].astype(str))
        title_lower = (
            catalogue_df["title"].str.lower().str.strip()
            if "title" in catalogue_df.columns else None
        )
        for item in basket:
            item_str = str(item).strip()
            if item_str in pid_set:
                products.append({"product_id": item_str})
                continue
            if title_lower is not None:
                exact = catalogue_df[title_lower == item_str.lower()]
                if not exact.empty:
                    products.append({"product_id": str(exact.iloc[0]["product_id"])})
                    continue
                partial = catalogue_df[
                    title_lower.str.contains(item_str.lower(), regex=False, na=False)
                ]
                if not partial.empty:
                    products.append({"product_id": str(partial.iloc[0]["product_id"])})

    if not products:
        _logger.warning(
            "[get_basket_aware_weights] No basket items matched catalogue — using base weights"
        )
        return base_weights

    import pandas as pd  # noqa: PLC0415
    safe_row = user_row if user_row is not None else pd.Series(dtype=object)
    try:
        coverage     = compute_basket_coverage(products, catalogue_df, safe_row)
        days_covered = coverage.get("days_covered", {})
    except Exception as exc:
        _logger.warning(
            "[get_basket_aware_weights] Coverage computation failed: %s — using base weights", exc
        )
        return base_weights

    if not days_covered:
        return base_weights

    # Count uncovered nutrients using the binary 20% representation threshold.
    # days_covered values represent fraction of adjusted daily target (e.g. 0.21 = 21%).
    n_uncovered = sum(
        1 for axis in BASKET_COVERAGE_NUTRIENTS
        if float(days_covered.get(NUTRIENT_SHORT.get(axis, ""), 0.0))
           < NUTRIENT_REPRESENTATION_THRESHOLD
    )

    # Coverage fractions retained for backwards-compatible return keys.
    coverage_fractions = [
        float(days_covered.get(NUTRIENT_SHORT.get(axis, ""), 0.0))
        for axis in BASKET_COVERAGE_NUTRIENTS
    ]
    mean_coverage = sum(coverage_fractions) / len(coverage_fractions)
    min_coverage  = min(coverage_fractions)

    # Weight adjustment driven by number of uncovered nutrients.
    if n_uncovered >= 4:
        coverage_state = "low"
        nutrition_boost = 0.30
    elif n_uncovered >= 2:
        coverage_state = "low"
        nutrition_boost = 0.15
    elif n_uncovered >= 1:
        coverage_state = "medium"
        nutrition_boost = 0.08
    else:
        coverage_state = "high"
        nutrition_boost = -0.10

    w_nutrition   = min(max(base_weights["nutrition"] + nutrition_boost, 0.10), 0.65)
    w_environment = base_weights["environmental"]
    w_text        = max(1.0 - w_nutrition - w_environment, 0.15)

    total = w_text + w_nutrition + w_environment
    return {
        "taste":          w_text / total,
        "nutrition":      w_nutrition / total,
        "environmental":  w_environment / total,
        "mean_coverage":  round(mean_coverage, 3),
        "min_coverage":   round(min_coverage, 3),
        "coverage_state": coverage_state,
        "n_uncovered":    n_uncovered,
    }


def _safe_print(text: str) -> None:
    """Print text, falling back to ASCII replacement on UnicodeEncodeError."""
    try:
        print(text)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(text.encode(enc, errors="replace").decode(enc))


def _col_norm(name: str) -> str:
    """Normalise a column name: lowercase, spaces/hyphens → underscores."""
    return re.sub(r"[\s\-]+", "_", name.lower()).strip("_")


def match_items_to_catalogue(
    item_names: list[str],
    catalogue_df: "pd.DataFrame",
) -> list[dict]:
    """
    Match item name strings to catalogue rows using exact → partial → first-word fallback.

    Returns one dict per matched item (unmatched names are silently skipped):
        "product_id"    – P-format string
        "title"         – catalogue title as stored
        "original_name" – the name string that was passed in
    """
    if "title" not in catalogue_df.columns or "product_id" not in catalogue_df.columns:
        return []

    cat_titles = catalogue_df["title"].str.lower().str.strip()
    results: list[dict] = []

    for item in item_names:
        item_l = item.lower().strip()

        exact = catalogue_df[cat_titles == item_l]
        if not exact.empty:
            row = exact.iloc[0]
            results.append({
                "product_id":    str(row["product_id"]),
                "title":         str(row["title"]),
                "original_name": item,
            })
            continue

        partial = catalogue_df[cat_titles.str.contains(item_l, regex=False, na=False)]
        if not partial.empty:
            row = partial.iloc[0]
            results.append({
                "product_id":    str(row["product_id"]),
                "title":         str(row["title"]),
                "original_name": item,
            })
            continue

        first_word = item_l.split()[0] if item_l.split() else ""
        if first_word and len(first_word) > 2:
            fw = catalogue_df[cat_titles.str.startswith(first_word, na=False)]
            if not fw.empty:
                row = fw.iloc[0]
                results.append({
                    "product_id":    str(row["product_id"]),
                    "title":         str(row["title"]),
                    "original_name": item,
                })

    return results


def compute_intra_list_diversity(
    recommended_product_ids: list[str],
    catalogue_df: "pd.DataFrame | None",
    embeddings: "np.ndarray | None",
    id_to_index: dict[str, int],
) -> "dict | None":
    """
    Compute pairwise cosine similarity between text embeddings of recommended items.

    Returns a dict with:
        diversity_score           – 1 − mean_pairwise_similarity  (0 = identical, 1 = maximally diverse)
        mean_pairwise_similarity  – mean of all off-diagonal cosine similarities
        pairwise_matrix           – k×k list-of-lists
        most_similar_pair         – [name_a, name_b]  (least diverse pair)
        least_similar_pair        – [name_a, name_b]  (most diverse pair)

    Returns None when embeddings are unavailable or fewer than 2 products matched.
    """
    import numpy as np

    if embeddings is None or len(recommended_product_ids) < 2:
        return None

    # Build name lookup from catalogue (best-effort)
    name_lookup: dict[str, str] = {}
    if catalogue_df is not None and "product_id" in catalogue_df.columns and "title" in catalogue_df.columns:
        name_lookup = catalogue_df.set_index("product_id")["title"].astype(str).to_dict()

    matched: list[tuple[str, str, "np.ndarray"]] = []  # (pid, name, vec)
    for pid in recommended_product_ids:
        idx = id_to_index.get(str(pid), -1)
        if 0 <= idx < len(embeddings):
            name = name_lookup.get(str(pid), str(pid))
            matched.append((str(pid), name, embeddings[idx]))

    if len(matched) < 2:
        return None

    names = [m[1] for m in matched]
    vecs  = np.stack([m[2] for m in matched])  # (k, d)

    # Embeddings from sentence-transformers are already L2-normalised;
    # dot product equals cosine similarity.
    norms  = np.linalg.norm(vecs, axis=1, keepdims=True)
    normed = vecs / (norms + 1e-9)
    sim_matrix = (normed @ normed.T).clip(-1.0, 1.0)  # (k, k)

    k = len(matched)
    off_diag: list[tuple[float, int, int]] = [
        (float(sim_matrix[i, j]), i, j)
        for i in range(k)
        for j in range(i + 1, k)
    ]

    mean_sim       = float(sum(s[0] for s in off_diag) / len(off_diag))
    diversity_score = round(1.0 - mean_sim, 4)
    mean_sim        = round(mean_sim, 4)

    most_sim_entry  = max(off_diag, key=lambda x: x[0])
    least_sim_entry = min(off_diag, key=lambda x: x[0])

    return {
        "diversity_score":          diversity_score,
        "mean_pairwise_similarity": mean_sim,
        "pairwise_matrix":          [[round(float(v), 4) for v in row] for row in sim_matrix.tolist()],
        "most_similar_pair":        [names[most_sim_entry[1]],  names[most_sim_entry[2]]],
        "least_similar_pair":       [names[least_sim_entry[1]], names[least_sim_entry[2]]],
    }


def get_family(title: str) -> str:
    """Extract the first meaningful word from a product title for family-level grouping."""
    SKIP = {
        "le", "la", "les", "de", "du", "des", "l", "d",
        "bio", "extra", "nouveau", "nouvelle", "sweet",
        "rouge", "vert", "jaune", "blanc", "blanche",
        "rose", "noir", "gros", "petit", "grand",
    }
    words = str(title).lower().split()
    for w in words:
        if w not in SKIP and len(w) > 2:
            return w
    return words[0] if words else "unknown"
