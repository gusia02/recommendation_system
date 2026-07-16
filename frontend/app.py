"""
A/B testing Flask backend for Amanda recommendation system.

Run with:  python frontend/app.py
Then open: http://localhost:5000
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
import warnings
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

# ── CLI flags ─────────────────────────────────────────────────────────────────
# Parsed first so the logging level is known before any (possibly noisy) imports run.
_arg_parser = argparse.ArgumentParser(description="Amanda recommendation system")
_arg_parser.add_argument(
    "--recompute",
    action="store_true",
    help="Ignore all caches and recompute every artefact from scratch",
)
_arg_parser.add_argument(
    "--explanations",
    action="store_true",
    default=False,
    help="Show reason strings in recommendations. "
         "Default: reasons are hidden.",
)
_arg_parser.add_argument(
    "--debug",
    action="store_true",
    default=False,
    help="Verbose startup logging: per-step timings and library diagnostics. "
         "Default: only the startup summary and warnings/errors are shown.",
)
_args, _ = _arg_parser.parse_known_args()
_RECOMPUTE: bool = _args.recompute
_EXPLANATIONS: bool = _args.explanations
_DEBUG: bool = _args.debug or os.environ.get("DEBUG", "").lower() in ("1", "true", "yes")

logging.basicConfig(
    level=logging.DEBUG if _DEBUG else logging.WARNING,
    format="%(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

if not _DEBUG:
    # Silence third-party chatter (HF Hub HTTP requests, model-load diagnostics,
    # FAISS backend notices) that otherwise clutters normal startup.
    for _noisy_logger in ("httpx", "huggingface_hub", "sentence_transformers", "faiss", "faiss.loader", "urllib3"):
        logging.getLogger(_noisy_logger).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", message=r".*unauthenticated requests.*")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))

CATALOGUE    = str(ROOT / "data" / "clean" / "amanda_products_clean.xlsx")
USERS_FILE   = str(ROOT / "data" / "clean" / "amanda_users_clean.xlsx")
HISTORY_FILE = str(ROOT / "data" / "raw" / "amanda_purchase_history_expanded.xlsx")

# ── tunable constants ───────────────────────────────────────────────────────────
DEFAULT_K              = 5
VALID_K_VALUES         = {5, 10}
DEFAULT_TARGET_DAYS    = 3.0

DIVERSITY_GOOD_MIN     = 0.45   # basket diversity_score >= this -> "good"
DIVERSITY_MODERATE_MIN = 0.30   # basket diversity_score >= this -> "moderate", else "low"

NOVELTY_LOW_MAX        = 1.0    # /recommend novelty: mean < this -> "low"
NOVELTY_MEDIUM_MAX     = 3.0    # /recommend novelty: mean < this -> "medium", else "high"

BASKET_NOVELTY_MEDIUM_MIN = 2.0  # basket novelty: mean >= this -> "medium"
BASKET_NOVELTY_HIGH_MIN   = 3.5  # basket novelty: mean >= this -> "high"

PHASE2_BASKET_CANDIDATE_POOL = 30  # candidates fetched from Phase2 for greedy basket building
PHASE2_BASKET_MAX_ITEMS      = 10  # max greedy-fill iterations when assembling a Phase2 basket
MIN_GAP_FILL_PRODUCTS        = 10  # floor on fill_nutritional_gaps() max_products
GAP_FILL_PRODUCTS_PER_DAY    = 4   # estimated products/day used to scale the gap-fill cap

_T_IMPORTS_START = time.perf_counter()
import pandas as pd  # noqa: E402  (after sys.path insertion)

from baselines.evaluate import (  # noqa: E402
    ContentBasedEvaluator,
    CollabFilteringEvaluator,
    LLMEvaluator,
)
from baselines.utils import compute_intra_list_diversity, get_basket_aware_weights  # noqa: E402
from baselines.nutritional_targets import (  # noqa: E402
    compute_basket_coverage,
    compute_nutritional_range,
    compute_incremental_nutritional_range,
    fill_nutritional_gaps,
    get_serving_size_g,
    get_price_per_serving,
    get_item_nutrient_tiers,
    count_fruit_veg,
    MIN_FRUITS,
    MIN_VEGETABLES,
)
_T_IMPORTS_TOTAL = time.perf_counter() - _T_IMPORTS_START
logger.debug("pandas + baselines imports: %.2fs", _T_IMPORTS_TOTAL)

print("[Frontend] Explanations: ON" if _EXPLANATIONS else "[Frontend] Explanations: OFF (default)")

_PROCESSED      = ROOT / "data" / "processed"
_TFIDF_CACHE    = str(_PROCESSED / "tfidf_cache_534.pkl")
_CF_CACHE       = str(_PROCESSED / "cf_matrix_cache_534.pkl")
_EMB_CACHE_NPY  = str(_PROCESSED / "item_embeddings_cache_534.npy")
_EMB_CACHE_IDS  = str(_PROCESSED / "item_embeddings_ids_534.json")

# ── load once at startup ──────────────────────────────────────────────────────
_t_startup = time.perf_counter()
_timing: dict[str, float] = {"pandas + baselines imports": _T_IMPORTS_TOTAL}

_t0 = time.perf_counter()
_products_df = pd.read_excel(CATALOGUE)
if "product_id" not in _products_df.columns:
    _products_df.insert(0, "product_id", [f"P{i + 1:04d}" for i in range(len(_products_df))])
_timing["products_df (Excel)"] = time.perf_counter() - _t0
logger.debug("products_df (Excel): %.2fs", _timing["products_df (Excel)"])

_t0 = time.perf_counter()
_users_df = pd.read_excel(USERS_FILE)
_timing["users_df (Excel)"] = time.perf_counter() - _t0
logger.debug("users_df (Excel): %.2fs", _timing["users_df (Excel)"])

_t0 = time.perf_counter()
_history_df = pd.read_excel(HISTORY_FILE)
_timing["history_df (Excel, shared)"] = time.perf_counter() - _t0
logger.debug("history_df (Excel, shared): %.2fs", _timing["history_df (Excel, shared)"])

_phase1_elapsed = (
    _timing["products_df (Excel)"] + _timing["users_df (Excel)"] + _timing["history_df (Excel, shared)"]
)
print(f"[Phase1] Data loaded in {_phase1_elapsed:.1f}s")

# ── Purchase counts for novelty scoring ───────────────────────────────────────
_purchase_counts: dict[str, int] = {}
_total_users_with_history: int = 0
if (
    _history_df is not None
    and not _history_df.empty
    and "user_id" in _history_df.columns
    and "product_title" in _history_df.columns
):
    _total_users_with_history = int(_history_df["user_id"].nunique())
    # Keys normalised to lowercase+stripped so they match catalogue titles from recommend()
    _purchase_counts = {
        t.lower().strip(): int(n)
        for t, n in _history_df.groupby("product_title")["user_id"].nunique().items()
    }
    logger.debug(
        "purchase_counts: %d products, %d users with history",
        len(_purchase_counts), _total_users_with_history,
    )

# ── sentence encoder (shared across Phase2 + item embeddings) ─────────────────
_encoder = None
_item_embeddings: np.ndarray | None = None
_emb_id_to_index: dict[str, int] = {}
_t_phase2_start = time.perf_counter()
try:
    from sentence_transformers import SentenceTransformer as _SentenceTransformer
    _t0 = time.perf_counter()
    _encoder = _SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    _timing["SentenceTransformer load"] = time.perf_counter() - _t0
    logger.debug("SentenceTransformer load: %.2fs", _timing["SentenceTransformer load"])

    # Item embeddings (pre-computed sentence vectors for all catalogue products)
    _emb_cache_ok = (
        Path(_EMB_CACHE_NPY).exists() and Path(_EMB_CACHE_IDS).exists()
    )
    if not _RECOMPUTE and _emb_cache_ok:
        _t0 = time.perf_counter()
        _item_embeddings = np.load(_EMB_CACHE_NPY)
        _timing["item_embeddings.npy load"] = time.perf_counter() - _t0
        logger.debug("item_embeddings.npy load: %.2fs", _timing["item_embeddings.npy load"])
        _t0 = time.perf_counter()
        with open(_EMB_CACHE_IDS, encoding="utf-8") as _fh:
            _emb_id_to_index = {pid: i for i, pid in enumerate(json.load(_fh))}
        _timing["item_embeddings_ids_534.json load"] = time.perf_counter() - _t0
        logger.debug(
            "item_embeddings_ids_534.json load: %.2fs", _timing["item_embeddings_ids_534.json load"]
        )
    else:
        from Phase1.encoders.item_encoder import product_text_repr as _product_text_repr
        _t0 = time.perf_counter()
        _texts = [_product_text_repr(row) for _, row in _products_df.iterrows()]
        _item_embeddings = _encoder.encode(
            _texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        _PROCESSED.mkdir(parents=True, exist_ok=True)
        np.save(_EMB_CACHE_NPY, _item_embeddings)
        _emb_ids = [str(_products_df.at[i, "product_id"]) for i in _products_df.index]
        with open(_EMB_CACHE_IDS, "w", encoding="utf-8") as _fh:
            json.dump(_emb_ids, _fh)
        _emb_id_to_index = {pid: i for i, pid in enumerate(_emb_ids)}
        logger.debug("Recomputed and saved item embeddings — %.1fs", time.perf_counter() - _t0)
except Exception as _enc_exc:
    logging.warning("Sentence encoder unavailable (%s) — Phase2 will be disabled.", _enc_exc)

# ── baselines ─────────────────────────────────────────────────────────────────
_t0 = time.perf_counter()
_cb_ev  = ContentBasedEvaluator(
    _products_df, _users_df, CATALOGUE, USERS_FILE, HISTORY_FILE,
    tfidf_cache_path=_TFIDF_CACHE, recompute=_RECOMPUTE,
    history_df=_history_df,
)
_timing["ContentBasedEvaluator (total)"] = time.perf_counter() - _t0
logger.debug("ContentBasedEvaluator (total): %.2fs", _timing["ContentBasedEvaluator (total)"])

_t0 = time.perf_counter()
_cf_ev  = CollabFilteringEvaluator(
    _products_df, _users_df, CATALOGUE, USERS_FILE, HISTORY_FILE,
    cf_cache_path=_CF_CACHE, recompute=_RECOMPUTE,
    history_df=_history_df,
)
_timing["CollabFilteringEvaluator (total)"] = time.perf_counter() - _t0
logger.debug("CollabFilteringEvaluator (total): %.2fs", _timing["CollabFilteringEvaluator (total)"])

_t0 = time.perf_counter()
_llm_ev = LLMEvaluator(
    _products_df, _users_df, CATALOGUE, USERS_FILE, HISTORY_FILE,
    history_df=_history_df,
)
_timing["LLMEvaluator (total)"] = time.perf_counter() - _t0
logger.debug("LLMEvaluator (total): %.2fs", _timing["LLMEvaluator (total)"])

print(
    f"[Baselines] All recommenders ready in "
    f"{_timing['ContentBasedEvaluator (total)'] + _timing['CollabFilteringEvaluator (total)'] + _timing['LLMEvaluator (total)']:.1f}s"
)

# _llm_ev._rec is None when OPENAI_API_KEY is absent (LLMEvaluator silently skips init)
_llm_raw: object | None  = _llm_ev._rec
_llm_error: str | None   = None if _llm_raw else "OPENAI_API_KEY not set"

if not _llm_raw:
    logging.warning("LLM unavailable: %s", _llm_error)

# ── Phase2 pipeline ───────────────────────────────────────────────────────────
_phase2_pipeline = None
_phase2_error: str | None = None
try:
    from Phase2.pipeline import RecommendationPipeline as _Phase2Pipeline
    _t0 = time.perf_counter()
    _phase2_pipeline = _Phase2Pipeline(
        CATALOGUE, USERS_FILE,
        encoder=_encoder,
        item_embeddings=_item_embeddings,
    )
    _timing["Phase2Pipeline (total)"] = time.perf_counter() - _t0
    logger.debug("Phase2Pipeline (total): %.2fs", _timing["Phase2Pipeline (total)"])
    print(f"[Phase2] FAISS indices loaded in {time.perf_counter() - _t_phase2_start:.1f}s")
except FileNotFoundError:
    _phase2_error = "FAISS indices not found — run Phase2/build/01_build_index.py first"
    logging.warning("Phase2-Pipeline unavailable: %s", _phase2_error)
except Exception as exc:
    _phase2_error = str(exc)
    logging.warning("Phase2-Pipeline unavailable: %s", exc)

_startup_mode = "recompute" if _RECOMPUTE else "cache hit" if (
    Path(_TFIDF_CACHE).exists() and Path(_CF_CACHE).exists()
) else "first run"
_t_total_startup = time.perf_counter() - _t_startup
logger.debug("Startup complete in %.1fs (%s)", _t_total_startup, _startup_mode)

# ── Startup timing summary (debug only) ─────────────────────────────────────────
if _DEBUG:
    print("\n" + "=" * 52)
    print("STARTUP TIMING SUMMARY")
    print("=" * 52)
    print(f"  {'Step':<38} {'Time(s)':>6}  {'% total':>7}")
    print("-" * 52)
    for _step, _secs in _timing.items():
        _pct = 100.0 * _secs / _t_total_startup if _t_total_startup > 0 else 0.0
        print(f"  {_step:<38} {_secs:>6.2f}   {_pct:>6.1f}%")
    print("-" * 52)
    print(f"  {'TOTAL (post-import startup)':<38} {_t_total_startup:>6.2f}   100.0%")
    print("=" * 52 + "\n")


def _compute_novelty(recs: list[dict]) -> "dict | None":
    """Return novelty metrics for the recommendation list using -log2(|U_i|/|U|)."""
    if not _purchase_counts or _total_users_with_history == 0 or not recs:
        return None
    U = _total_users_with_history
    novelties: list[float] = []
    for r in recs:
        name = str(r.get("product_name", "")).lower().strip()
        n_ui = _purchase_counts.get(name, 1)  # unseen products treated as bought by 1 user
        novelties.append(-math.log2(n_ui / U))
    mean_nov = float(np.mean(novelties))
    if mean_nov < NOVELTY_LOW_MAX:
        interp = "low"
    elif mean_nov < NOVELTY_MEDIUM_MAX:
        interp = "medium"
    else:
        interp = "high"
    return {
        "mean": round(mean_nov, 3),
        "min": round(float(min(novelties)), 3),
        "max": round(float(max(novelties)), 3),
        "interpretation": interp,
    }


def _compute_basket_metrics(products: list, target_days: float) -> dict:
    """Compute diversity and novelty for a generated basket."""
    n = len(products)

    diversity_score  = None
    diversity_interp = None
    if n >= 2 and _item_embeddings is not None and _emb_id_to_index:
        div = compute_intra_list_diversity(
            [p["product_id"] for p in products if p.get("product_id")],
            _products_df, _item_embeddings, _emb_id_to_index,
        )
        if div is not None:
            s = div.get("diversity_score")
            if s is not None:
                diversity_score  = round(float(s), 3)
                diversity_interp = (
                    "good"     if diversity_score >= DIVERSITY_GOOD_MIN else
                    "moderate" if diversity_score >= DIVERSITY_MODERATE_MIN else
                    "low"
                )

    novelty_mean  = None
    novelty_interp = None
    if _purchase_counts and _total_users_with_history > 0 and products:
        U = _total_users_with_history
        novelty_scores = [
            -math.log2(_purchase_counts.get(str(p.get("product_name", "")).lower().strip(), 1) / U)
            for p in products
        ]
        novelty_mean  = round(float(np.mean(novelty_scores)), 3)
        novelty_interp = (
            "high"   if novelty_mean >= BASKET_NOVELTY_HIGH_MIN else
            "medium" if novelty_mean >= BASKET_NOVELTY_MEDIUM_MIN else
            "low"
        )

    return {
        "diversity":  {"score": diversity_score,  "interpretation": diversity_interp},
        "novelty":    {"mean":  novelty_mean,      "interpretation": novelty_interp},
        "n_products": n,
        "target_days": target_days,
    }


def _basket_composition(products: list) -> dict:
    """Fruit/vegetable balance summary for a generated basket."""
    fv_counts = count_fruit_veg(products, _products_df)
    return {
        "n_fruits":     fv_counts["fruit"],
        "n_vegetables": fv_counts["vegetable"],
        "n_other":      fv_counts["other"],
        "balance_ok":   (
            fv_counts["fruit"] >= MIN_FRUITS and fv_counts["vegetable"] >= MIN_VEGETABLES
        ),
    }


def _get_user_row(user_id: str) -> "pd.Series | None":
    """Return the user row for user_id from the global users DataFrame, or None."""
    uid_col = next((c for c in ("user_id", "id", "ID", "User_id") if c in _users_df.columns), None)
    if uid_col is None:
        return None
    mask = _users_df[uid_col].astype(str) == str(user_id)
    return _users_df[mask].iloc[0] if mask.any() else None


def _names_to_product_ids(names: list) -> list:
    """Resolve product title strings to product_id values for Phase2 basket mode."""
    if "product_id" not in _products_df.columns or "title" not in _products_df.columns:
        return []
    lower = {n.lower() for n in names}
    return [
        str(row["product_id"])
        for _, row in _products_df[["product_id", "title"]].iterrows()
        if str(row["title"]).lower() in lower
    ]


def _build_phase2_basket(user_id: str, target_days: float) -> dict:
    """
    Assemble a basket using Phase2 recommendations with greedy nutrient-gap filling.
    At each step picks the candidate that most improves the weakest under-covered nutrient.
    Stops when all 5 basket nutrients reach target_days or 10 products are selected.
    """
    from baselines.nutritional_targets import (
        get_serving_size_g as _gsg,
        get_user_daily_targets,
        is_nutrition_excluded,
        is_disliked,
        has_diabetes,
        is_high_gi,
        BASKET_COVERAGE_NUTRIENTS,
        NUTRIENT_SHORT,
    )

    candidates = _phase2_pipeline.recommend(user_id, k=PHASE2_BASKET_CANDIDATE_POOL)

    user_row = _get_user_row(user_id)
    if user_row is None:
        user_row = pd.Series(dtype=object)

    daily_targets = get_user_daily_targets(user_row)
    prod_lookup   = (
        _products_df.set_index("product_id")
        if "product_id" in _products_df.columns else None
    )

    nutrient_totals: dict[str, float] = {ax: 0.0 for ax in BASKET_COVERAGE_NUTRIENTS}
    products:  list = []
    used_pids: set  = set()

    for _ in range(PHASE2_BASKET_MAX_ITEMS):
        # Stop when every basket nutrient has reached the target
        if all(
            nutrient_totals[ax] / daily_targets[ax] >= target_days
            for ax in BASKET_COVERAGE_NUTRIENTS
            if daily_targets.get(ax, 0) > 0
        ):
            break

        weakest_axis = min(
            BASKET_COVERAGE_NUTRIENTS,
            key=lambda ax: (
                nutrient_totals[ax] / daily_targets[ax]
                if daily_targets.get(ax, 0) > 0 else float("inf")
            ),
        )

        # Pick candidate with highest gain on the weakest nutrient
        best_rec  = None
        best_gain = -1.0
        for rec in candidates:
            pid = str(rec.get("product_id", ""))
            if pid in used_pids or prod_lookup is None or pid not in prod_lookup.index:
                continue
            row = prod_lookup.loc[pid]
            if is_nutrition_excluded(row):
                continue  # skip herbs, spices, condiments — unrealistic basket quantities
            if is_disliked(row, user_row):
                logging.info("[Basket] Skipping %s — disliked by user", row.get("title", ""))
                continue
            if has_diabetes(user_row) and is_high_gi(row):
                logging.info("[Basket] Skipping %s — high GI, user has diabetes", row.get("title", ""))
                continue
            serving_g = _gsg(row)
            if weakest_axis not in row.index:
                continue
            val = pd.to_numeric(row[weakest_axis], errors="coerce")
            if pd.isna(val):
                continue
            gain = (serving_g / 100.0) * float(val)
            if gain > best_gain:
                best_gain = gain
                best_rec  = (rec, pid, row, serving_g)

        if best_rec is None:
            break

        rec, pid, row, serving_g = best_rec
        qty_g = int(serving_g)
        products.append({
            "product_id":           pid,
            "product_name":         rec.get("product_name", str(row.get("title", pid))),
            "quantity_g":           qty_g,
            "quantity_description": f"{qty_g}g",
            "primary_nutrient":     NUTRIENT_SHORT.get(weakest_axis, weakest_axis),
        })
        used_pids.add(pid)

        for ax in BASKET_COVERAGE_NUTRIENTS:
            if ax not in row.index:
                continue
            v = pd.to_numeric(row[ax], errors="coerce")
            if not pd.isna(v):
                nutrient_totals[ax] += (qty_g / 100.0) * float(v)

    from baselines.LLM_only import deduplicate_by_family
    products = deduplicate_by_family(products, _products_df)

    # Gap-fill: add products until every nutrient meets target_days * 0.9 floor
    products = fill_nutritional_gaps(
        products, _products_df, user_row,
        target_days,
        max_products=max(MIN_GAP_FILL_PRODUCTS, round(target_days * GAP_FILL_PRODUCTS_PER_DAY)),
    )

    coverage: dict = {}
    if products:
        try:
            basket_for_cov = [
                {"product_id": p["product_id"], "quantity_g": p["quantity_g"]}
                for p in products
            ]
            coverage = compute_basket_coverage(basket_for_cov, _products_df, user_row)
            coverage["target_days"] = target_days
        except Exception as exc:
            logging.warning("compute_basket_coverage failed for Phase2 basket: %s", exc)

    return {
        "products":           products,
        "basket_explanation": (
            f"Basket assembled using FAISS semantic retrieval and greedy nutrient-gap filling, "
            f"targeting {target_days} days of fiber, vitamin C, potassium, "
            f"beta-carotene, and folate coverage."
        ),
        "nutritional_coverage": coverage,
    }


def _compute_nutritional_range_for_recs(
    recs: list,
    basket: "list[str] | None",
    user_id: str,
) -> "tuple[dict | None, dict | None]":
    """
    Returns (nutritional_range, incremental_range).

    nutritional_range — {score, covered, missing, per_nutrient} for the recs alone.
    incremental_range — {basket_score, rec_score, combined_score, added_score,
                         basket_covered, rec_adds, still_missing} when basket is non-empty,
                        None otherwise.
    """
    if not recs:
        return None, None
    user_row = _get_user_row(user_id)
    if user_row is None:
        user_row = pd.Series(dtype=object)
    try:
        nr = compute_nutritional_range(recs, _products_df, user_row)
    except Exception as exc:
        logging.warning("compute_nutritional_range failed for %s: %s", user_id, exc)
        return None, None

    ir = None
    if basket:
        basket_items = [{"product_id": str(b)} for b in basket]
        try:
            ir = compute_incremental_nutritional_range(
                recs, basket_items, _products_df, user_row
            )
        except Exception as exc:
            logging.warning("compute_incremental_nutritional_range failed for %s: %s", user_id, exc)

    return nr, ir


app  = Flask(__name__, static_folder=None)
app.config["SHOW_EXPLANATIONS"] = _EXPLANATIONS
HERE = Path(__file__).parent


@app.route("/")
def index():
    return send_from_directory(HERE, "index.html")


@app.route("/users")
def users():
    ids = _users_df["user_id"].dropna().tolist()
    return jsonify(ids)


@app.route("/status")
def status():
    return jsonify({
        "llm_available":    _llm_raw         is not None,
        "llm_error":        _llm_error,
        "phase2_available": _phase2_pipeline is not None,
        "phase2_error":     _phase2_error,
    })


@app.route("/products")
def products():
    titles = _products_df["title"].dropna().tolist() if "title" in _products_df.columns else []
    return jsonify(titles)


@app.route("/products_with_ids")
def products_with_ids():
    if "product_id" not in _products_df.columns or "title" not in _products_df.columns:
        return jsonify([])
    price_col = next(
        (c for c in ("price", "prix", "unit_price", "Price", "Prix", "price_eur")
         if c in _products_df.columns),
        None,
    )
    extra_cols = []
    if price_col:
        extra_cols.append(price_col)
    if "type" in _products_df.columns:
        extra_cols.append("type")
    cols = ["product_id", "title"] + extra_cols
    rows = _products_df[cols].dropna(subset=["product_id", "title"])
    result = []
    for _, r in rows.iterrows():
        price_per_kg = 0.0
        if price_col:
            raw = pd.to_numeric(r.get(price_col), errors="coerce")
            if pd.notna(raw):
                price_per_kg = round(float(raw), 2)
        pps = get_price_per_serving(r, _products_df) if price_per_kg > 0 else 0.0
        result.append({
            "id":               str(r["product_id"]),
            "title":            str(r["title"]),
            "price":            price_per_kg,
            "price_per_serving": pps,
        })
    return jsonify(result)


@app.route("/basket_nutrition", methods=["POST"])
def basket_nutrition():
    body    = request.get_json(force=True)
    user_id = body.get("user_id", "")

    # Accept new format (items) or legacy format (product_ids)
    raw_items = body.get("items")
    if raw_items is not None:
        item_list = [
            {
                "product_id":    str(it.get("product_id", "")),
                "quantity_units": max(1, int(it.get("quantity_units") or 1)),
            }
            for it in raw_items if it.get("product_id")
        ]
    else:
        item_list = [
            {"product_id": str(p), "quantity_units": 1}
            for p in body.get("product_ids", []) if p
        ]

    if not item_list:
        return jsonify({"error": "No product_ids provided"}), 400

    user_row = _get_user_row(user_id)
    if user_row is None:
        return jsonify({"error": f"User {user_id!r} not found"}), 404

    if "product_id" not in _products_df.columns:
        return jsonify({"error": "Catalogue missing product_id column"}), 500

    price_col = next(
        (c for c in ("price", "prix", "unit_price", "Price", "Prix", "price_eur")
         if c in _products_df.columns),
        None,
    )

    pid_series = _products_df["product_id"].astype(str)
    products: list = []
    quantities: dict = {}
    item_meta: dict = {}
    for item in item_list:
        pid = item["product_id"]
        qty = item["quantity_units"]
        mask = pid_series == pid
        if mask.any():
            row   = _products_df[mask].iloc[0]
            title = str(row["title"]) if "title" in row.index else ""
            products.append({"product_id": pid, "product_name": title})
            quantities[pid] = qty
            sg  = int(get_serving_size_g(row))
            pps = get_price_per_serving(row, _products_df)
            ppkg = 0.0
            if price_col and price_col in row.index:
                raw = pd.to_numeric(row.get(price_col), errors="coerce")
                if pd.notna(raw):
                    ppkg = round(float(raw), 2)
            item_meta[pid] = {
                "product_name":      title,
                "price_per_kg":      ppkg,
                "serving_size_g":    sg,
                "price_per_serving": pps,
            }

    if not products:
        return jsonify({"error": "None of the product_ids found in catalogue"}), 404

    try:
        coverage = compute_basket_coverage(products, _products_df, user_row, quantities=quantities)
    except Exception as exc:
        logging.warning("basket_nutrition: compute_basket_coverage failed: %s", exc)
        return jsonify({"error": str(exc)}), 500

    coverage["items"] = [
        {"product_id": pid, **meta}
        for pid, meta in item_meta.items()
    ]
    return jsonify(coverage)


@app.route("/user/<user_id>")
def user_profile(user_id):
    _SKIP = {"", "aucune", "aucun", "none", "n/a", "na", "-", "nan"}

    _FIELD_ALIASES = {
        "name":                  ["name", "nom", "prenom", "first_name", "username"],
        "diet_type":             ["diet_type", "type_de_regime", "regime", "diet", "type_regime"],
        "taste_profile":         ["taste_profile", "taste", "gout", "tastes", "taste_preferences", "profil_gustatif"],
        "liked_foods":           ["liked_foods", "aliments_aimes", "likes", "foods_liked", "preferred_foods", "aimes"],
        "disliked_foods":        ["disliked_foods", "aliments_non_aimes", "dislikes", "foods_disliked"],
        "allergies":             ["allergies", "allergie", "food_allergies", "allergy"],
        "intolerances":          ["intolerances", "intolerance", "food_intolerances", "intolerances_alimentaires"],
        "strict_exclusions":     ["strict_exclusions", "exclusions_strictes", "exclusions", "strict_exclusion"],
        "religious_constraints": ["religious_constraints", "contraintes_religieuses", "religious_diet", "religion"],
        "medical_conditions":    ["medical_conditions", "conditions_medicales", "health_conditions", "medical", "sante"],
        "main_goal":             ["main_goal", "objectif_principal", "goal", "objectif", "goals"],
        "activity_level":        ["activity_level", "niveau_activite", "activite", "activity"],
    }

    def _norm(s: str) -> str:
        return str(s).lower().strip().replace(" ", "_").replace("-", "_")

    col_lookup = {_norm(c): c for c in _users_df.columns}

    uid_col = next((c for c in ("user_id", "id", "ID", "User_id") if c in _users_df.columns), None)
    if uid_col is None:
        return jsonify({"error": "user_id column not found"}), 404

    mask = _users_df[uid_col].astype(str) == str(user_id)
    if not mask.any():
        return jsonify({"error": f"User {user_id!r} not found"}), 404
    row = _users_df[mask].iloc[0]

    result: dict = {"user_id": user_id}
    for field, aliases in _FIELD_ALIASES.items():
        for alias in aliases:
            actual = col_lookup.get(_norm(alias))
            if actual and actual in row.index:
                val = row[actual]
                if pd.isna(val):
                    break
                val_str = str(val).strip()
                if val_str.lower() in _SKIP:
                    break
                result[field] = val_str
                break

    # ── purchase history stats ────────────────────────────────────────────────
    hist_items = 0
    hist_transactions = 0
    if "user_id" in _history_df.columns:
        user_hist = _history_df[_history_df["user_id"].astype(str) == str(user_id)]
        hist_items = len(user_hist)
        if "transaction_id" in _history_df.columns:
            hist_transactions = int(user_hist["transaction_id"].nunique())
        else:
            hist_transactions = hist_items
    result["history_transactions"] = hist_transactions
    result["history_items"] = hist_items
    result["has_history"] = hist_items > 0

    return jsonify(result)


@app.route("/recommend", methods=["POST"])
def recommend():
    body        = request.get_json(force=True)
    user_id     = body["user_id"]
    method      = body["method"]
    mode        = body["mode"]          # "cold_start" | "with_history"
    k           = int(body.get("k", DEFAULT_K))
    if k not in VALID_K_VALUES:
        k = DEFAULT_K
    target_days = float(body.get("target_days", DEFAULT_TARGET_DAYS))
    # Basket contents — always sent; non-empty basket triggers basket-aware logic internally
    basket_items = [s.strip() for s in body.get("basket_items", []) if str(s).strip()]

    # Resolve purchase history for with_history mode
    history = (
        _cb_ev._parse_user_history(user_id) or None
        if mode == "with_history"
        else None
    )

    t0 = time.perf_counter()
    try:
        if method == "content_based":
            recs = _cb_ev._rec.recommend(
                user_id, k=k, history=history,
                basket=basket_items or None, mode=mode,
            )
        elif method == "collaborative_filtering":
            if mode == "cold_start":
                logging.warning("[CF] cold_start not supported — using with_history")
            cf_history = _cf_ev._parse_user_history(user_id) or None
            recs = _cf_ev._rec.recommend(
                user_id, k=k, history=cf_history,
                basket=basket_items or None,
            )
        elif method == "llm":
            if _llm_raw is None:
                return jsonify({"error": f"LLM unavailable: {_llm_error}"}), 503
            recs = _llm_raw.recommend(
                user_id, k=k, history=history,
                basket=basket_items or None, mode=mode,
            )
        elif method == "phase2":
            if _phase2_pipeline is None:
                return jsonify({"error": f"Phase2-Pipeline unavailable: {_phase2_error}"}), 503
            basket_pids = _names_to_product_ids(basket_items) if basket_items else []
            recs = _phase2_pipeline.recommend(
                user_id, k=k,
                history=history,
                basket=basket_pids or None,
                target_days=target_days,
            )
        else:
            return jsonify({"error": f"Unknown method: {method!r}"}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    latency_ms = (time.perf_counter() - t0) * 1000
    diversity = None
    if isinstance(recs, list) and len(recs) >= 2 and _item_embeddings is not None and _emb_id_to_index:
        diversity = compute_intra_list_diversity(
            [r["product_id"] for r in recs if r.get("product_id")],
            _products_df,
            _item_embeddings,
            _emb_id_to_index,
        )

    novelty = _compute_novelty(recs) if isinstance(recs, list) else None

    constraint_respect: "dict | None" = None
    _cb_rec = getattr(_cb_ev, "_rec", None)
    _constraint_filt = getattr(_cb_rec, "_constraint_filter", None) if _cb_rec else None
    if _constraint_filt is not None and isinstance(recs, list) and recs:
        try:
            _, blocked_df, _ = _constraint_filt.filter(str(user_id))
            blocked_pids: set[str] = set()
            if not blocked_df.empty and "product_id" in blocked_df.columns:
                blocked_pids = set(blocked_df["product_id"].astype(str))
            rec_pids = [str(r.get("product_id", "")) for r in recs]
            n_violations = sum(1 for pid in rec_pids if pid in blocked_pids)
            score_cr = 1.0 - (n_violations / len(rec_pids))
            if n_violations > 0:
                logging.warning(
                    "[ALERT] Constraint violation in recommendations for user %s: %d items blocked",
                    user_id, n_violations,
                )
            constraint_respect = {
                "score": round(score_cr, 3),
                "n_violations": n_violations,
                "interpretation": "perfect" if n_violations == 0 else "violations found",
            }
        except Exception as _cr_exc:
            logging.warning("constraint_respect check failed: %s", _cr_exc)

    # Compute basket coverage state for frontend banner
    basket_coverage_state = "no basket"
    weight_adjustment: "dict | None" = None
    if basket_items:
        user_row_for_cov = _get_user_row(user_id)
        try:
            baw = get_basket_aware_weights(
                user_row_for_cov, basket_items, _products_df, target_days
            )
            basket_coverage_state = baw.get("coverage_state", "no basket")
            _cs = basket_coverage_state
            weight_adjustment = {
                "taste":         round(baw["taste"], 3),
                "nutrition":     round(baw["nutrition"], 3),
                "environmental": round(baw["environmental"], 3),
                "note": (
                    "Boosting nutrition — basket is low on some nutrients."
                    if _cs == "low"
                    else "Boosting taste — basket nutrition is well covered."
                    if _cs == "high"
                    else "Balanced weights."
                ),
            }
        except Exception as _baw_exc:
            logging.warning("basket_aware_weights failed: %s", _baw_exc)

    nutritional_range, incremental_range = _compute_nutritional_range_for_recs(
        recs if isinstance(recs, list) else [],
        basket_items or None,
        user_id,
    )

    # Annotate each recommendation with two-tier nutrient information
    if isinstance(recs, list) and recs and "product_id" in _products_df.columns:
        _user_row_nt = _get_user_row(user_id)
        if _user_row_nt is None:
            _user_row_nt = pd.Series(dtype=object)
        _pid_lookup_nt = _products_df.set_index("product_id")
        _empty_tiers   = {"great": [], "good": [], "per_nutrient": {}}
        for rec in recs:
            _pid_nt = str(rec.get("product_id", "") or "").strip()
            if _pid_nt and _pid_nt in _pid_lookup_nt.index:
                try:
                    rec["nutrient_tiers"] = get_item_nutrient_tiers(
                        _pid_lookup_nt.loc[_pid_nt], _user_row_nt
                    )
                except Exception:
                    rec["nutrient_tiers"] = _empty_tiers
            else:
                rec["nutrient_tiers"] = _empty_tiers

    response: dict = {
        "recommendations": recs,
        "diversity": diversity,
        "novelty": novelty,
        "constraint_respect": constraint_respect,
        "latency_ms": round(latency_ms, 1),
        "basket_coverage_state": basket_coverage_state,
        "weight_adjustment": weight_adjustment,
        "nutritional_range": nutritional_range,
        "incremental_range": incremental_range,
    }
    if method == "collaborative_filtering":
        _cf_rec = getattr(_cf_ev, "_rec", None)
        _n_hist = len(getattr(_cf_rec, "_product_titles", []))
        _n_cat  = len(_products_df)
        if _n_hist and _n_cat:
            response["method_note"] = (
                f"⚠️ CF recommendations are limited to products appearing in purchase history "
                f"({_n_hist} of {_n_cat} products)"
            )

    if not app.config.get("SHOW_EXPLANATIONS", False):
        for rec in response["recommendations"]:
            rec["reason"] = None

    return jsonify(response)


@app.route("/create_basket", methods=["POST"])
def create_basket():
    body        = request.get_json(force=True)
    user_id     = body["user_id"]
    target_days = float(body.get("target_days", DEFAULT_TARGET_DAYS))
    method      = body.get("method", "llm")

    if method == "phase2":
        if _phase2_pipeline is None:
            return jsonify({"error": f"Phase2-Pipeline unavailable: {_phase2_error}"}), 503
        t0 = time.perf_counter()
        try:
            result = _build_phase2_basket(user_id, target_days)
        except Exception as exc:
            logging.exception("Phase2 basket failed for user %s", user_id)
            return jsonify({"error": str(exc)}), 500
        result["basket_metrics"] = _compute_basket_metrics(result.get("products", []), target_days)
        result["basket_composition"] = _basket_composition(result.get("products", []))
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return jsonify(result)

    if _llm_raw is None:
        return jsonify({"error": "Basket generation unavailable — OPENAI_API_KEY not set"}), 503

    t0 = time.perf_counter()
    try:
        result = _llm_raw.create_basket(user_id, target_days)
    except Exception:
        logging.exception("LLM basket failed for user %s", user_id)
        return jsonify({"error": "Basket generation failed — please try again"}), 500

    # Belt-and-suspenders: validate product_ids against server-side catalogue
    valid_pids   = set(_llm_raw._catalogue["product_id"].astype(str))
    before_count = len(result["products"])
    result["products"] = [p for p in result["products"] if p.get("product_id", "") in valid_pids]
    removed = before_count - len(result["products"])
    if removed:
        logging.warning("[Basket/LLM] Removed %d products with invalid product_ids", removed)

    if not result.get("basket_explanation", "").strip():
        result["basket_explanation"] = (
            f"This basket was built to cover {target_days} days of your nutritional needs "
            "across fiber, vitamin C, potassium, beta-carotene, and folate."
        )

    result["basket_metrics"] = _compute_basket_metrics(result.get("products", []), target_days)
    result["basket_composition"] = _basket_composition(result.get("products", []))
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return jsonify(result)


@app.route("/export", methods=["POST"])
def export():
    ratings_dir = HERE / "ratings"
    ratings_dir.mkdir(exist_ok=True)

    filename = f"session_{int(time.time())}.json"
    with open(ratings_dir / filename, "w", encoding="utf-8") as fh:
        json.dump(request.get_json(force=True), fh, indent=2, ensure_ascii=False)

    return jsonify({"filename": filename})


if __name__ == "__main__":
    print("[Frontend] Running on http://localhost:5000")
    app.run(debug=False, port=5000)
