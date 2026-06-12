"""
Side-by-side comparison of all recommendation methods:
  - LLMRecommender          (LLM_only.py)
  - ContentBasedRecommender (content_based.py)
  - CollaborativeFilteringRecommender (collaborative_filtering.py)
  - RecommendationPipeline  (Phase2/pipeline.py)

Runs the same three scenarios for every method:
  1. Cold start   — no purchase history
  2. With history — fixed example history list
  3. LLM-only intent modes — query, basket, recipe (skipped if no OPENAI_API_KEY)

Usage:
  python baselines/compare_baselines.py
  python baselines/compare_baselines.py --user user_001 --k 5
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from baselines.content_based import ContentBasedRecommender
from baselines.collaborative_filtering import CollaborativeFilteringRecommender
from baselines.utils import _safe_print

_BASE      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CATALOGUE = os.path.join(_BASE, "data", "clean", "amanda_products_clean.xlsx")
_USERS     = os.path.join(_BASE, "data", "clean", "amanda_users_clean.xlsx")
_HISTORY   = os.path.join(_BASE, "data", "clean", "amanda_purchase_history_clean.xlsx")

_EXAMPLE_HISTORY = ["Banane", "Tomate", "Citron"]  # fallback only
_EXAMPLE_QUERY   = "something sweet for a snack"


def _load_user_history(user_id: str, history_path: str, n: int = 5) -> list[str]:
    """Load the n most recent distinct purchase titles for user_id from the history file."""
    df = pd.read_excel(history_path)
    # Normalise product IDs: prod_042 → P0042 (used for deduplication)
    df["product_id"] = (
        df["product_id"]
        .str.replace("prod_", "", regex=False)
        .str.zfill(4)
        .apply(lambda x: f"P{x}")
    )
    user_rows = df[df["user_id"] == user_id].drop_duplicates("product_id")
    return user_rows["product_title"].head(n).tolist()
_EXAMPLE_BASKET  = ["Banana", "Spinach"]
_EXAMPLE_RECIPE  = "ratatouille"


# ------------------------------------------------------------------
# Formatting helpers
# ------------------------------------------------------------------

def _header(title: str) -> None:
    print(f"\n{'#' * 66}")
    print(f"  {title}")
    print(f"{'#' * 66}")


def _subheader(title: str) -> None:
    print(f"\n  {'— ' * 29}—")
    print(f"  {title}")
    print(f"  {'— ' * 29}—")


def _print_recs(method_name: str, recs: list[dict]) -> None:
    _safe_print(f"\n  [{method_name}]")
    if not recs:
        _safe_print("    (no results)")
        return
    for r in recs:
        score_str = f"  score={r['score']:.4f}" if "score" in r else ""
        _safe_print(f"    #{r['rank']:>2}  [{r['product_id']}]  {r['product_name']}{score_str}")
        _safe_print(f"          {r['reason']}")


def _overlap_summary(results: dict[str, list[dict]]) -> None:
    """Print which product names appear in more than one method's results."""
    name_to_methods: dict[str, list[str]] = {}
    for method, recs in results.items():
        for r in recs:
            name_to_methods.setdefault(r["product_name"], []).append(method)

    shared = {name: methods for name, methods in name_to_methods.items() if len(methods) > 1}
    print(f"\n  Overlap ({len(shared)} product(s) recommended by more than one method):")
    if shared:
        for name, methods in sorted(shared.items()):
            print(f"    * {name}  <-  {', '.join(methods)}")
    else:
        print("    (no overlap)")


def _summary_table(all_results: dict[str, dict[str, list[dict]]]) -> None:
    """Print a compact rank table across all scenarios and methods."""
    _header("FINAL SUMMARY TABLE")

    for scenario_name, results in all_results.items():
        if not results:
            continue

        methods = list(results.keys())

        # Collect all unique products and their best rank per method
        product_ranks: dict[str, dict[str, str]] = {}
        for method, recs in results.items():
            for r in recs:
                name = r["product_name"]
                product_ranks.setdefault(name, {})
                product_ranks[name][method] = f"#{r['rank']}"

        # Sort by best rank seen across any method
        def _best_rank(item):
            ranks = [int(v[1:]) for v in item[1].values()]
            return min(ranks)

        sorted_products = sorted(product_ranks.items(), key=_best_rank)

        # Column widths
        col_w = max(16, max((len(m) for m in methods), default=0) + 2)
        name_w = max(22, max((len(p) for p in product_ranks), default=0) + 2)

        header_row = f"  {'Product':<{name_w}}" + "".join(f"{m:^{col_w}}" for m in methods)
        divider    = "  " + "-" * (name_w + col_w * len(methods))

        _safe_print(f"\n  {scenario_name}")
        _safe_print(divider)
        _safe_print(header_row)
        _safe_print(divider)
        for name, method_map in sorted_products:
            row = f"  {name:<{name_w}}"
            for m in methods:
                cell = method_map.get(m, "-")
                row += f"{cell:^{col_w}}"
            _safe_print(row)
        _safe_print(divider)


# ------------------------------------------------------------------
# Scenario runners
# ------------------------------------------------------------------

def run_scenario_1(cb, cf, llm, user_id: Any, k: int, phase2=None) -> dict[str, list[dict]]:
    """Cold start — no history passed to any method."""
    _header("SCENARIO 1 — Cold Start  (no purchase history)")

    results = {}

    _subheader("Content-Based")
    results["Content-Based"] = cb.recommend(user_id, k=k)

    _subheader("Collaborative Filtering")
    results["Collab. Filtering"] = cf.recommend(user_id, k=k)

    if llm is not None:
        _subheader("LLM  (home mode, no extra history)")
        results["LLM"] = llm.recommend(user_id, "home", k=k)

    if phase2 is not None:
        _subheader("Phase2-Pipeline  (FAISS retrieval + adaptive scoring + reranking)")
        recs = phase2.recommend(user_id, mode="what_you_might_like", k=k)
        results["Phase2-Pipeline"] = recs
        _print_recs("Phase2-Pipeline", recs)

    _overlap_summary(results)
    return results


def run_scenario_2(
    cb, cf, llm, user_id: Any, k: int, phase2=None,
    history: list[str] | None = None,
) -> dict[str, list[dict]]:
    """With history — same history list injected into every method."""
    if not history:
        history = _EXAMPLE_HISTORY
    _header(f"SCENARIO 2 — With History  {history}")

    results = {}

    _subheader("Content-Based")
    results["Content-Based"] = cb.recommend(user_id, k=k, history=history)

    _subheader("Collaborative Filtering")
    results["Collab. Filtering"] = cf.recommend(user_id, k=k, history=history)

    if llm is not None:
        _subheader("LLM  (home mode + history injected into profile)")
        results["LLM"] = llm.recommend(user_id, "home", k=k, history=history)

    if phase2 is not None:
        _subheader("Phase2-Pipeline  (history noted; retrieval is profile-driven)")
        recs = phase2.recommend(user_id, mode="what_you_might_like", k=k, history=history)
        results["Phase2-Pipeline"] = recs
        _print_recs("Phase2-Pipeline", recs)

    _overlap_summary(results)
    return results


def run_scenario_nutritional(cb, cf, llm, user_id: Any, k: int) -> dict[str, list[dict]]:
    """Nutritional goals mode — CB and CF use recommend_nutritional(); LLM uses home mode."""
    _header("SCENARIO: Nutritional Goals Mode")
    results = {}

    _subheader("Content-Based  (weighted nutritional score)")
    results["Content-Based"] = cb.recommend_nutritional(user_id, k=k)

    _subheader("Collaborative Filtering  (goal-weight cosine similarity)")
    results["Collab. Filtering"] = cf.recommend_nutritional(user_id, k=k)

    if llm is not None:
        _subheader("LLM  (home mode with goal weights injected)")
        results["LLM"] = llm.recommend(user_id, "home", k=k)

    _overlap_summary(results)
    return results


def run_scenario_3_llm_intents(llm, user_id: Any, k: int) -> None:
    """LLM intent modes — query, basket, recipe (LLM only)."""
    _header("SCENARIO 3 — LLM Intent Modes  (LLM only)")

    _subheader(f"Query: \"{_EXAMPLE_QUERY}\"")
    llm.recommend(user_id, "query", _EXAMPLE_QUERY, k=k)

    _subheader(f"Basket: {_EXAMPLE_BASKET}")
    llm.recommend(user_id, "basket", _EXAMPLE_BASKET, k=k)

    _subheader(f"Recipe: \"{_EXAMPLE_RECIPE}\"")
    llm.recommend(user_id, "recipe", _EXAMPLE_RECIPE, k=k)


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Compare recommendation baselines.")
    parser.add_argument("--user", default=None, help="User ID or row index (default: first user)")
    parser.add_argument("--k", type=int, default=5, help="Number of recommendations per method")
    parser.add_argument(
        "--mode", default="all", choices=["all", "nutritional"],
        help="Scenarios to run: 'all' (default) or 'nutritional'",
    )
    args = parser.parse_args()

    # Resolve user id
    users_df = pd.read_excel(_USERS)
    if args.user is not None:
        user_id: Any = args.user
        # Try to cast to int if numeric
        try:
            user_id = int(user_id)
        except ValueError:
            pass
    else:
        user_id = 0
        for col in ("user_id", "id", "ID", "User_id", "userId"):
            if col in users_df.columns:
                user_id = users_df[col].iloc[0]
                break

    print(f"\nComparing baselines  |  user={user_id!r}  |  k={args.k}")
    print(f"Catalogue : {_CATALOGUE}")
    print(f"Users     : {_USERS}")

    # Init non-LLM methods (always available)
    print("\nLoading Content-Based and CF recommenders...")
    cb = ContentBasedRecommender(_CATALOGUE, _USERS)
    cf = CollaborativeFilteringRecommender(_CATALOGUE, _USERS, _HISTORY)

    # Init LLM method only if API key is present
    llm = None
    if os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY found — loading LLM recommender...")
        from baselines.LLM_only import LLMRecommender
        llm = LLMRecommender(_CATALOGUE, _USERS)
    else:
        print("OPENAI_API_KEY not set — LLM recommender will be skipped.")

    # Init Phase2 pipeline (requires pre-built FAISS indices; skipped gracefully if missing)
    phase2 = None
    try:
        print("Loading Phase2-Pipeline...")
        from Phase2.pipeline import RecommendationPipeline
        phase2 = RecommendationPipeline(_CATALOGUE, _USERS)
        print("Phase2-Pipeline ready.")
    except FileNotFoundError as exc:
        print(f"Phase2-Pipeline skipped (FAISS indices not found): {exc}")
    except Exception as exc:
        print(f"Phase2-Pipeline skipped ({type(exc).__name__}: {exc})")

    # Resolve user_id to string for Phase2 (handles integer row-index inputs)
    if isinstance(user_id, int) and phase2 is not None:
        for col in ("user_id", "id", "ID", "User_id", "userId"):
            if col in users_df.columns:
                user_id = str(users_df[col].iloc[user_id])
                break

    # Load real purchase history for this user
    history = _load_user_history(str(user_id), _HISTORY)
    print(f"History for {user_id}: {history}")

    # Run scenarios
    all_results: dict[str, dict[str, list[dict]]] = {}

    if args.mode == "nutritional":
        all_results["Nutritional Goals"] = run_scenario_nutritional(cb, cf, llm, user_id, args.k)
    else:
        all_results["Scenario 1 — Cold Start"] = run_scenario_1(cb, cf, llm, user_id, args.k, phase2)
        all_results["Scenario 2 — With History"] = run_scenario_2(
            cb, cf, llm, user_id, args.k, phase2, history=history
        )
        all_results["Scenario 3 — Nutritional Goals"] = run_scenario_nutritional(cb, cf, llm, user_id, args.k)
        if llm is not None:
            run_scenario_3_llm_intents(llm, user_id, args.k)
        else:
            print("\n(LLM intent modes skipped — set OPENAI_API_KEY to include them)")

    _summary_table(all_results)


if __name__ == "__main__":
    main()
