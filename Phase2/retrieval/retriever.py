"""
Phase 2 — FAISS-based candidate retriever.

Usage
-----
from Phase2.retrieval.retriever import Retriever

retriever = Retriever(
    index_dir="data/processed",
    catalogue_df=pd.read_excel("data/clean/amanda_products_clean.xlsx"),
    users_df=pd.read_excel("data/clean/amanda_users_clean.xlsx"),
)
results = retriever.retrieve("user_001", mode="what_you_might_like", k=50)
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(ROOT))

import re

from Phase1.encoders.user_encoder import user_struct_vec, user_text_repr
from Phase1.encoders.item_encoder import product_struct_vec, product_text_repr
from Phase1.constraints.filter import ConstraintFilter
from Phase1.constraints.expander import (
    load_expanded_constraints, ExpandedConstraintFilter,
)

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

RETRIEVAL_CANDIDATES       = 50    # default candidates retrieved from each FAISS index
HISTORY_BLEND_WEIGHT       = 0.5   # user-profile / purchase-history vector blend ratio
HISTORY_DIVERSITY_PENALTY  = 0.15  # down-weight for items too similar to the history cluster


class Retriever:
    """FAISS-based candidate retriever combining structured and text similarity search."""

    def __init__(
        self,
        index_dir: str,
        catalogue_df: pd.DataFrame,
        users_df: pd.DataFrame,
        encoder: SentenceTransformer | None = None,
        item_embeddings: np.ndarray | None = None,
    ) -> None:
        """Load FAISS indices, product-id mapping, constraint filter, and sentence encoder."""
        _t_total = time.perf_counter()

        idx = Path(index_dir)
        struct_path = idx / "faiss_struct_534.index"
        text_path   = idx / "faiss_text_534.index"
        ids_path    = idx / "index_product_ids_534.json"

        logger.debug("Retriever: looking for index at: %s", idx.resolve())
        missing = [p.name for p in (struct_path, text_path, ids_path) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Index not found at {idx.resolve()}. "
                f"Run Phase2/build/01_build_index.py first. Missing: {missing}"
            )

        _t0 = time.perf_counter()
        self._index_struct = faiss.read_index(str(struct_path))
        self._index_text   = faiss.read_index(str(text_path))
        logger.debug("Retriever: load FAISS indices %.2fs", time.perf_counter() - _t0)

        with open(ids_path, encoding="utf-8") as fh:
            self._product_ids: list[str] = json.load(fh)

        logger.info(
            "Loaded indices: struct=%d vectors, text=%d vectors.",
            self._index_struct.ntotal, self._index_text.ntotal,
        )

        # Assign product_ids using the same generation logic as index_builder.py
        self._catalogue = catalogue_df.copy().reset_index(drop=True)
        if "product_id" not in self._catalogue.columns:
            self._catalogue.insert(
                0, "product_id",
                [f"P{i + 1:04d}" for i in range(len(self._catalogue))]
            )
        self._id_to_name: dict[str, str] = (
            self._catalogue.set_index("product_id")["title"].to_dict()
        )

        _t0 = time.perf_counter()
        _expanded_path = ROOT / "data" / "processed" / "expanded_constraints_534.json"
        try:
            expanded = load_expanded_constraints(str(_expanded_path))
            self._cf = ExpandedConstraintFilter(
                self._catalogue, users_df, expanded
            )
            logging.info("[Constraints] Loaded expanded constraints for %d users",
                         len(expanded))
        except FileNotFoundError:
            logging.warning(
                "[Constraints] expanded_constraints_534.json not found — "
                "falling back to static ConstraintFilter. "
                "Run Phase1/build/03_expand.py to generate it."
            )
            self._cf = ConstraintFilter(self._catalogue, users_df)
        logger.debug("Retriever: constraint filter %.2fs", time.perf_counter() - _t0)

        if encoder is not None:
            self._encoder = encoder
            logger.debug("Retriever: using shared sentence encoder")
        else:
            _t0 = time.perf_counter()
            self._encoder = SentenceTransformer(_DEFAULT_MODEL)
            logger.debug("Retriever: load sentence encoder %.2fs", time.perf_counter() - _t0)

        # Pre-computed item embeddings for fast history blending (optional)
        self._item_embeddings = item_embeddings
        if item_embeddings is not None:
            self._pid_to_cat_idx: dict[str, int] = {
                str(self._catalogue.at[i, "product_id"]): i
                for i in self._catalogue.index
            }
            logger.debug("Retriever: item embeddings cache (%d vectors)", len(item_embeddings))
        else:
            self._pid_to_cat_idx = {}

        logger.info(
            "Retriever ready (%d products, %d users).",
            len(self._catalogue), len(users_df),
        )
        logger.debug("Retriever loaded in %.1fs", time.perf_counter() - _t_total)

    def _match_history_rows(self, history: list[str]) -> list[pd.Series]:
        """Return catalogue rows for each history product title (case-insensitive match)."""
        if "title" not in self._catalogue.columns:
            return []
        titles = self._catalogue["title"].str.lower().str.strip()
        rows: list[pd.Series] = []
        for item in history:
            item_l = item.lower().strip()

            # 1. Exact title match
            exact = self._catalogue[titles == item_l]
            if not exact.empty:
                rows.append(exact.iloc[0])
                logger.debug("[Phase2._match_history_rows] '%s' -> exact title match", item)
                continue

            # 2. Partial match: catalogue title contains the full item string
            partial = self._catalogue[titles.str.contains(item_l, na=False, regex=False)]
            if not partial.empty:
                rows.append(partial.iloc[0])
                logger.debug("[Phase2._match_history_rows] '%s' -> partial title match", item)
                continue

            # 3. First-word match: fruit/veg type (handles "melon bio - espagne" -> "melon …")
            first_word = item_l.split()[0] if item_l.split() else ""
            if first_word and len(first_word) > 2:
                fw = self._catalogue[titles.str.startswith(first_word, na=False)]
                if not fw.empty:
                    rows.append(fw.iloc[0])
                    logger.debug("[Phase2._match_history_rows] '%s' -> first-word match '%s'", item, first_word)
                    continue

            # 4. Product-ID normalisation: "prod_042" -> "P0042" -> catalogue product_id lookup
            pid_m = re.match(r"^prod_(\d+)$", item_l)
            if pid_m and "product_id" in self._catalogue.columns:
                norm_pid = f"P{int(pid_m.group(1)):04d}"
                pid_rows = self._catalogue[
                    self._catalogue["product_id"].astype(str) == norm_pid
                ]
                if not pid_rows.empty:
                    rows.append(pid_rows.iloc[0])
                    logger.debug("[Phase2._match_history_rows] '%s' -> product_id match '%s'", item, norm_pid)
                    continue

            logger.debug("[Phase2._match_history_rows] '%s' -> NO MATCH", item)
        return rows

    def retrieve(
        self,
        user_id: str,
        mode: str,
        k: int = RETRIEVAL_CANDIDATES,
        history: list[str] | None = None,
        basket_ids: list[str] | None = None,
    ) -> list[dict]:
        """
        Return top candidates for user_id, filtered by hard constraints.

        Parameters
        ----------
        user_id  : str
        mode     : str  reserved for future scoring/reranking strategies
        k        : int  candidates retrieved from each index before merging
        history    : product title strings from user's recent purchases;
                     when provided the user query vectors are blended 50/50
                     with the average history-product vectors
        basket_ids : product_ids already in the basket; excluded from results
                     before FAISS search so they never enter the pipeline

        Returns
        -------
        list of dicts [{product_id, product_name, struct_score, text_score}]
        sorted by (struct_score + text_score) descending.
        Hard-blocked products, basket items, and history items are excluded.
        """
        logger.debug("[Phase2.retriever] user=%s, history=%r", user_id, history)
        user_row = self._cf.users.loc[user_id]

        # ── user vectors ──────────────────────────────────────────────────────────
        struct_q = user_struct_vec(user_row).reshape(1, -1).astype(np.float32)

        text_str = user_text_repr(user_row)
        text_q   = self._encoder.encode(
            [text_str],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        # ── history blending (50 % user profile / 50 % history average) ──────────
        history_pids: set[str] = set()
        hist_text_avg: np.ndarray | None = None
        if history:
            hist_rows = self._match_history_rows(history)
            logger.debug("[Phase2.retriever] matched %d/%d history items", len(hist_rows), len(history))
            if hist_rows:
                hist_struct_vecs: list[np.ndarray] = []
                hist_text_vecs:   list[np.ndarray] = []
                for hrow in hist_rows:
                    history_pids.add(str(hrow.get("product_id", "")))
                    sv = np.nan_to_num(product_struct_vec(hrow), nan=0.0).astype(np.float32)
                    hist_struct_vecs.append(sv)
                    # Use pre-computed embedding if available; encode on-the-fly otherwise
                    _pid = str(hrow.get("product_id", ""))
                    _cat_idx = self._pid_to_cat_idx.get(_pid, -1)
                    if self._item_embeddings is not None and 0 <= _cat_idx < len(self._item_embeddings):
                        tv = self._item_embeddings[_cat_idx]
                    else:
                        tv = self._encoder.encode(
                            [product_text_repr(hrow)],
                            normalize_embeddings=True,
                            convert_to_numpy=True,
                        ).astype(np.float32)[0]
                    hist_text_vecs.append(tv)

                hist_struct_avg = np.mean(hist_struct_vecs, axis=0, keepdims=True).astype(np.float32)
                hist_text_avg   = np.mean(hist_text_vecs,   axis=0, keepdims=True).astype(np.float32)

                struct_q = (
                    HISTORY_BLEND_WEIGHT * struct_q + HISTORY_BLEND_WEIGHT * hist_struct_avg
                ).astype(np.float32)
                text_blended = HISTORY_BLEND_WEIGHT * text_q + HISTORY_BLEND_WEIGHT * hist_text_avg
                norm = np.linalg.norm(text_blended, keepdims=True)
                text_q = (text_blended / (norm + 1e-9)).astype(np.float32)

        # ── constraint filter: build allowed row indices before FAISS search ───────
        safe_df, _, _ = self._cf.filter(user_id)
        if not safe_df.empty and "product_id" in safe_df.columns:
            safe_ids = set(safe_df["product_id"].astype(str))
            safe_row_indices = {
                i for i, pid in enumerate(self._product_ids) if pid in safe_ids
            }
        else:
            safe_row_indices = set(range(len(self._product_ids)))
            if safe_df.empty:
                logger.warning("ConstraintFilter returned empty safe set for %s.", user_id)
            else:
                logger.warning("product_id absent from safe_df — skipping constraint filter.")

        blocked = len(self._product_ids) - len(safe_row_indices)
        logger.info(
            "[Retriever] %d/%d products blocked before FAISS search",
            blocked, len(self._product_ids),
        )

        # ── basket row indices: exclude before FAISS search ──────────────────────
        basket_set = set(basket_ids) if basket_ids else set()
        basket_row_indices = {
            i for i, pid in enumerate(self._product_ids) if pid in basket_set
        }
        if basket_row_indices:
            logger.info(
                "[Retriever] %d basket items excluded before search",
                len(basket_row_indices),
            )

        # ── FAISS search ──────────────────────────────────────────────────────────
        D_struct, I_struct = self._index_struct.search(struct_q, k)
        D_text,   I_text   = self._index_text.search(text_q,   k)

        # IndexFlatL2 returns squared L2 distances (lower = better) — negate so
        # higher = better, allowing meaningful addition with text scores.
        struct_map: dict[str, float] = {}
        for dist, idx in zip(D_struct[0], I_struct[0]):
            if idx < 0 or idx not in safe_row_indices or idx in basket_row_indices:
                continue
            struct_map[self._product_ids[idx]] = float(-dist)

        # IndexFlatIP with L2-normalised vectors = cosine similarity (higher = better)
        text_map: dict[str, float] = {}
        for score, idx in zip(D_text[0], I_text[0]):
            if idx < 0 or idx not in safe_row_indices or idx in basket_row_indices:
                continue
            text_map[self._product_ids[idx]] = float(score)

        # History diversity penalty: down-weight items too similar to the purchase history cluster
        if hist_text_avg is not None and self._item_embeddings is not None:
            hist_avg_vec = hist_text_avg.flatten()
            for pid in list(text_map.keys()):
                cat_idx = self._pid_to_cat_idx.get(pid)
                if cat_idx is not None and 0 <= cat_idx < len(self._item_embeddings):
                    sim = float(np.dot(hist_avg_vec, self._item_embeddings[cat_idx]))
                    text_map[pid] = max(0.0, text_map[pid] - HISTORY_DIVERSITY_PENALTY * sim)

        # ── union merge (missing score -> 0.0) ────────────────────────────────────
        all_pids = set(struct_map) | set(text_map)
        candidates = {
            pid: {
                "product_id":   pid,
                "product_name": self._id_to_name.get(pid, ""),
                "struct_score": struct_map.get(pid, 0.0),
                "text_score":   text_map.get(pid,   0.0),
            }
            for pid in all_pids
        }

        # ── exclude history items ─────────────────────────────────────────────────
        filtered = [c for c in candidates.values() if c["product_id"] not in history_pids]

        # ── sort by combined score ────────────────────────────────────────────────
        filtered.sort(key=lambda c: c["struct_score"] + c["text_score"], reverse=True)
        return filtered


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    catalogue = pd.read_excel(ROOT / "data" / "clean" / "amanda_products_clean.xlsx")
    users     = pd.read_excel(ROOT / "data" / "clean" / "amanda_users_clean.xlsx")

    retriever = Retriever(
        index_dir=str(ROOT / "data" / "processed"),
        catalogue_df=catalogue,
        users_df=users,
    )

    results = retriever.retrieve("user_001", mode="what_you_might_like", k=20)

    print(f"\nTop 10 results for user_001:")
    print(f"{'#':<4} {'product_id':<12} {'struct':>10} {'text':>10}  product_name")
    print("─" * 72)
    for i, r in enumerate(results[:10], 1):
        print(
            f"{i:<4} {r['product_id']:<12}"
            f" {r['struct_score']:>10.4f}"
            f" {r['text_score']:>10.4f}"
            f"  {r['product_name']}"
        )
    print(f"\nTotal candidates after filtering: {len(results)}")
