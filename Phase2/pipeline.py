"""
Phase 2 end-to-end recommendation pipeline.

Wires together Retriever → Scorer → Reranker into a single recommend() call
that follows the same output contract as the Phase 1 baselines.

Usage
-----
from Phase2.pipeline import RecommendationPipeline

pipeline = RecommendationPipeline(
    catalogue_path="data/clean/amanda_products_clean.xlsx",
    users_path="data/clean/amanda_users_clean.xlsx",
)
results = pipeline.recommend("user_001", mode="what_you_might_like", k=10)
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))

from Phase1.encoders.user_encoder import user_struct_vec, user_text_repr
from Phase2.retrieval.retriever import Retriever, RETRIEVAL_CANDIDATES
from Phase2.reranking.reranker import Reranker
from Phase2.scoring.scorer import Scorer

logger = logging.getLogger(__name__)

_DEFAULT_INDEX_DIR  = str(ROOT / "data" / "processed")
_DEFAULT_PAIRINGS   = str(ROOT / "data" / "processed" / "flavour_pairings_534.json")
_DEFAULT_CACHE_PATH = str(ROOT / "baselines" / "goal_weights_cache_534.json")


class RecommendationPipeline:
    """
    Full Phase 2 pipeline: FAISS retrieval → adaptive scoring → diversity reranking.

    Parameters
    ----------
    catalogue_path          : path to amanda_products_clean.xlsx
    users_path              : path to amanda_users_clean.xlsx
    index_dir               : directory with faiss_struct_534.index / faiss_text_534.index
    pairings_path           : path to flavour_pairings_534.json
    goal_weights_cache_path : path to goal_weights_cache_534.json
    """

    def __init__(
        self,
        catalogue_path: str,
        users_path: str,
        index_dir: str = _DEFAULT_INDEX_DIR,
        pairings_path: str = _DEFAULT_PAIRINGS,
        goal_weights_cache_path: str = _DEFAULT_CACHE_PATH,
        encoder=None,
        item_embeddings: np.ndarray | None = None,
    ) -> None:
        """Load the catalogue/users data and initialise the Retriever, Scorer, and Reranker."""
        _t_total = time.perf_counter()

        _t0 = time.perf_counter()
        self._catalogue = pd.read_excel(catalogue_path)
        self._users_df  = pd.read_excel(users_path)
        logger.debug("Phase2Pipeline: load data %.2fs", time.perf_counter() - _t0)

        self._retriever = Retriever(
            index_dir=index_dir,
            catalogue_df=self._catalogue,
            users_df=self._users_df,
            encoder=encoder,
            item_embeddings=item_embeddings,
        )

        _t0 = time.perf_counter()
        self._scorer = Scorer(
            catalogue_df=self._catalogue,
            goal_weights_cache_path=goal_weights_cache_path,
        )
        logger.debug("Phase2Pipeline: scorer %.2fs", time.perf_counter() - _t0)

        _t0 = time.perf_counter()
        self._reranker = Reranker(
            catalogue_df=self._catalogue,
            pairings_path=pairings_path,
            users_df=self._users_df,
        )
        logger.debug("Phase2Pipeline: reranker %.2fs", time.perf_counter() - _t0)

        # Reuse the encoder already loaded by the retriever — avoids double load
        self._encoder = self._retriever._encoder
        # Users DataFrame indexed by user_id (same object as inside Retriever)
        self._users_idx = self._retriever._cf.users

        logger.info("RecommendationPipeline ready.")
        logger.debug("Phase2Pipeline loaded in %.1fs", time.perf_counter() - _t_total)

    def recommend(
        self,
        user_id: str,
        mode: str = "what_you_might_like",
        k: int = 10,
        history: list[str] | None = None,
        basket: list[str] | None = None,
        target_days: float = 3.0,
    ) -> list[dict]:
        """
        End-to-end recommendation for one user.

        Parameters
        ----------
        user_id : str  (e.g. "user_001")
        mode    : kept for backward compat; ignored internally — weights are always
                  derived from the user profile via get_personalised_weights()
        k       : number of final recommendations to return
        history : purchase history titles; when provided, retriever blends 50/50
                  user profile / history-product vectors
        basket  : product_ids already in user's basket; triggers pairing boost and
                  basket-item exclusion in the reranker regardless of mode

        Returns
        -------
        list of up to k dicts:
          { rank, product_id, product_name, score, reason }
        """
        basket_ids = list(basket) if basket else []

        # ── Step 1: Retrieve FAISS candidates ────────────────────────────────
        candidates = self._retriever.retrieve(
            user_id, mode=mode, k=RETRIEVAL_CANDIDATES, history=history, basket_ids=basket_ids
        )

        # ── Build user vectors ────────────────────────────────────────────────
        user_row = self._users_idx.loc[user_id]
        u_sv = user_struct_vec(user_row).astype(np.float32)
        u_tv = self._encoder.encode(
            [user_text_repr(user_row)],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)[0]

        # ── Step 2: Score with adaptive weights ───────────────────────────────
        scored = self._scorer.score(
            candidates, user_id, mode, u_sv, u_tv,
            user_row=user_row,
            basket=basket_ids or None,
            target_days=target_days,
        )

        # ── Step 3: Diversity reranking ───────────────────────────────────────
        final = self._reranker.rerank(
            scored, user_id, mode, k=k, basket_ids=basket_ids
        )

        # ── Normalise to baseline output format ───────────────────────────────
        return [
            {
                "rank":          r["rank"],
                "product_id":    r["product_id"],
                "product_name":  r["product_name"],
                "score":         r["score"],
                "reason":        r.get("reason", ""),
                "s_struct":      r.get("s_struct"),
                "s_text":        r.get("s_text"),
                "s_nutrition":   r.get("s_nutrition"),
                "s_environment": r.get("s_environment"),
            }
            for r in final
        ]
