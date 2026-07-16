"""
Query-time helper for flavour pairings.
No LLM calls — reads from the cache built by pairing_builder.py.

Usage:
    from Phase1.pairings.pairing_filter import load_pairings, get_complements

    pairings = load_pairings("data/processed/flavour_pairings.json")
    complements = get_complements(["P0001", "P0003"], pairings, catalogue_df, k=5)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_pairings(cache_path: str) -> dict:
    """Load flavour_pairings.json from disk. Returns {} silently if the file is not found."""
    p = Path(cache_path)
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def get_complements(
    basket_ids: list[str],
    pairings: dict,
    catalogue_df: pd.DataFrame,
    k: int = 5,
    exclude_ids: "set[str] | None" = None,
) -> list[dict]:
    """
    Return up to k complement products for the given basket.

    Scoring: each product gets +1 for every basket item that suggests it.
    Items suggested by multiple basket items rank higher.
    For ties within a score tier, results are interleaved round-robin across basket
    items so every basket item is fairly represented in the top-k.
    When a product is suggested by multiple basket items, the reason from the
    first basket item (in basket_ids order) that suggested it is used.

    Parameters
    ----------
    basket_ids   : product_id strings already in the basket (e.g. ["P0001", "P0003"])
    pairings     : dict loaded from load_pairings()
    catalogue_df : cleaned product catalogue with product_id and title columns
    k            : maximum number of results to return
    exclude_ids  : additional product_ids to exclude beyond the basket items

    Returns
    -------
    list of dicts, each with keys:
        product_id, product_name, reason, matched_basket_id, matched_basket_name
    """
    if not basket_ids or not pairings:
        return []

    exclude = set(basket_ids)
    if exclude_ids:
        exclude.update(exclude_ids)

    valid_in_catalogue: "set[str] | None" = None
    if "product_id" in catalogue_df.columns:
        valid_in_catalogue = set(catalogue_df["product_id"].astype(str))

    bid_to_idx = {bid: i for i, bid in enumerate(basket_ids)}

    # product_id -> {score, first-match fields, _bid_rank}
    candidates: dict[str, dict] = {}

    for bid in basket_ids:
        entry = pairings.get(bid, {})
        basket_name = entry.get("product_name", bid)
        new_count = 0  # position among new candidates introduced by this basket item
        for p in entry.get("pairings", []):
            pid = str(p.get("product_id", ""))
            if not pid or pid in exclude:
                continue
            if valid_in_catalogue is not None and pid not in valid_in_catalogue:
                continue
            if pid not in candidates:
                candidates[pid] = {
                    "product_id":          pid,
                    "product_name":        str(p.get("product_name", pid)),
                    "reason":              str(p.get("reason", "")),
                    "matched_basket_id":   bid,
                    "matched_basket_name": basket_name,
                    "score":               0,
                    "_bid_rank":           new_count,
                }
                new_count += 1
            candidates[pid]["score"] += 1

    if not candidates:
        return []

    # Sort primary: descending score (multi-basket suggestions rank first).
    # Sort secondary: round-robin within equal-score tiers so all basket items
    # are represented — (_bid_rank, bid_to_idx) interleaves as:
    #   basket[0][0], basket[1][0], basket[2][0], basket[0][1], basket[1][1], …
    ranked = sorted(
        candidates.values(),
        key=lambda c: (
            -c["score"],
            c["_bid_rank"],
            bid_to_idx.get(c["matched_basket_id"], len(basket_ids)),
        ),
    )

    # Enrich product_name from catalogue (more reliable than cached name)
    if "product_id" in catalogue_df.columns and "title" in catalogue_df.columns:
        id_to_title = dict(zip(
            catalogue_df["product_id"].astype(str),
            catalogue_df["title"].fillna(""),
        ))
        for c in ranked:
            title = str(id_to_title.get(c["product_id"], ""))
            if title:
                c["product_name"] = title

    return [
        {key: val for key, val in c.items() if key not in ("score", "_bid_rank")}
        for c in ranked[:k]
    ]
