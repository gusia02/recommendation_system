"""
A/B testing Flask backend for Amanda recommendation system.

Run with:  python frontend/app.py
Then open: http://localhost:5000
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

# ── project root ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))

CATALOGUE    = str(ROOT / "data" / "clean" / "amanda_products_clean.xlsx")
USERS_FILE   = str(ROOT / "data" / "clean" / "amanda_users_clean.xlsx")
HISTORY_FILE = str(ROOT / "data" / "clean" / "amanda_purchase_history_clean.xlsx")

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

import pandas as pd  # noqa: E402  (after sys.path insertion)

from baselines.evaluate import (  # noqa: E402
    ContentBasedEvaluator,
    CollabFilteringEvaluator,
    LLMEvaluator,
)

# ── load once at startup ──────────────────────────────────────────────────────
logging.info("Loading recommenders...")

_products_df = pd.read_excel(CATALOGUE)
if "product_id" not in _products_df.columns:
    _products_df.insert(0, "product_id", [f"P{i + 1:04d}" for i in range(len(_products_df))])
_users_df = pd.read_excel(USERS_FILE)

_cb_ev  = ContentBasedEvaluator(_products_df, _users_df, CATALOGUE, USERS_FILE, HISTORY_FILE)
_cf_ev  = CollabFilteringEvaluator(_products_df, _users_df, CATALOGUE, USERS_FILE, HISTORY_FILE)
_llm_ev = LLMEvaluator(_products_df, _users_df, CATALOGUE, USERS_FILE, HISTORY_FILE)

# _llm_ev._rec is None when OPENAI_API_KEY is absent (LLMEvaluator silently skips init)
_llm_raw: object | None  = _llm_ev._rec
_llm_error: str | None   = None if _llm_raw else "OPENAI_API_KEY not set"

if _llm_raw:
    logging.info("LLM recommender ready.")
else:
    logging.info("LLM unavailable: %s", _llm_error)

# Init Phase2 pipeline (requires pre-built FAISS indices)
_phase2_pipeline = None
_phase2_error: str | None = None
try:
    from Phase2.pipeline import RecommendationPipeline as _Phase2Pipeline
    _phase2_pipeline = _Phase2Pipeline(CATALOGUE, USERS_FILE)
    logging.info("Phase2-Pipeline ready.")
except FileNotFoundError:
    _phase2_error = "FAISS indices not found — run Phase2/build/01_build_index.py first"
    logging.info("Phase2-Pipeline unavailable: %s", _phase2_error)
except Exception as exc:
    _phase2_error = str(exc)
    logging.info("Phase2-Pipeline unavailable: %s", exc)

logging.info("All recommenders loaded. Starting server...")


_NUTRI_COLS = [
    "energy_kcal_per_100g",
    "proteins_per_100g",
    "fiber_per_100g",
    "sugars_per_100g",
    "vitamin_c_mg_per_100g",
    "potassium_mg_per_100g",
    "folate_ug_per_100g",
    "beta_carotene_ug_per_100g",
    "magnesium_mg_per_100g",
    "iron_mg_per_100g",
    "salt_per_100g",
]

_NUTRI_HIGHLIGHTS = [
    ("vitamin_c_mg_per_100g",     lambda v: v > 30,  "High in Vitamin C"),
    ("fiber_per_100g",            lambda v: v > 2.5, "Good source of Fiber"),
    ("potassium_mg_per_100g",     lambda v: v > 250, "High in Potassium"),
    ("folate_ug_per_100g",        lambda v: v > 30,  "Good source of Folate"),
    ("beta_carotene_ug_per_100g", lambda v: v > 300, "Rich in Beta-carotene"),
    ("magnesium_mg_per_100g",     lambda v: v > 15,  "Good source of Magnesium"),
    ("iron_mg_per_100g",          lambda v: v > 0.5, "Good source of Iron"),
    ("sugars_per_100g",           lambda v: v < 5,   "Low in Sugar"),
    ("salt_per_100g",             lambda v: v < 0.1, "Low in Salt"),
]


def _compute_nutritional_summary(products: list, products_df: pd.DataFrame) -> dict:
    """Compute per-100g price-weighted nutritional averages across basket products."""
    if not products or "product_id" not in products_df.columns:
        print(f"[Nutrition] Early exit: products={bool(products)}, has_product_id={'product_id' in products_df.columns}")
        return {}

    basket_pids = [str(p.get("product_id", "")) for p in products]
    print(f"[Nutrition] Basket product IDs: {basket_pids}")
    print(f"[Nutrition] Catalogue product IDs (first 5): {products_df['product_id'].head().tolist()}")
    nutri_present = [c for c in _NUTRI_COLS if c in products_df.columns]
    print(f"[Nutrition] Nutritional columns found in catalogue ({len(nutri_present)}/{len(_NUTRI_COLS)}): {nutri_present}")

    # Normalise both sides to guard against case/whitespace mismatches
    df_copy = products_df.copy()
    df_copy["_pid_norm"] = df_copy["product_id"].astype(str).str.strip().str.upper()
    prod_lookup = df_copy.set_index("_pid_norm")

    totals: dict[str, float] = {}
    weights: dict[str, float] = {}
    matched_count = 0

    for p in products:
        pid   = str(p.get("product_id", "")).strip().upper()
        price = float(p.get("price", 0.0) or 0.0)
        w     = price if price > 0 else 1.0

        if pid not in prod_lookup.index:
            print(f"[Nutrition] No catalogue match for product_id: {p.get('product_id', '')!r}")
            continue

        matched_count += 1
        row = prod_lookup.loc[pid]
        for col in _NUTRI_COLS:
            if col not in row.index:
                continue
            val = pd.to_numeric(row[col], errors="coerce")
            if pd.isna(val):
                continue
            totals[col]  = totals.get(col, 0.0)  + float(val) * w
            weights[col] = weights.get(col, 0.0) + w

    print(f"[Nutrition] Matched rows: {matched_count}/{len(products)}")

    if not totals:
        return {}

    summary = {
        col: round(totals[col] / weights[col], 1)
        for col in totals
        if weights.get(col, 0) > 0
    }

    highlights = [
        label
        for col, check, label in _NUTRI_HIGHLIGHTS
        if col in summary and check(summary[col])
    ]

    return {"nutritional_summary": summary, "nutritional_highlights": highlights}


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


def _build_phase2_basket(user_id: str, min_price: float, max_price: float) -> dict:
    """Assemble a priced basket using Phase2 what_you_might_like recommendations."""
    candidates = _phase2_pipeline.recommend(user_id, mode="what_you_might_like", k=30)

    price_col = next(
        (c for c in ("price", "prix", "unit_price", "Price", "Prix", "price_eur")
         if c in _products_df.columns),
        None,
    )
    prod_lookup = (
        _products_df.set_index("product_id")
        if "product_id" in _products_df.columns
        else None
    )

    def _price_for(pid: str) -> float:
        if prod_lookup is not None and pid in prod_lookup.index and price_col:
            raw = prod_lookup.at[pid, price_col]
            if pd.notna(raw):
                return float(raw)
        return 0.0

    products: list = []
    total = 0.0
    used_pids: set = set()

    for rec in candidates:
        pid   = str(rec.get("product_id", ""))
        price = _price_for(pid)
        if price > 0 and total + price > max_price + 0.005:
            continue
        products.append({
            "product_id":   pid,
            "product_name": rec.get("product_name", ""),
            "price":        round(price, 2),
            "reason":       rec.get("reason", ""),
        })
        used_pids.add(pid)
        total += price
        if len(products) >= 10:
            break

    # If under min_price, add highest-scoring remaining candidates that fit
    remaining = [c for c in candidates if str(c.get("product_id", "")) not in used_pids]
    for rec in remaining:
        if total >= min_price:
            break
        pid   = str(rec.get("product_id", ""))
        price = _price_for(pid)
        if price <= 0 or total + price > max_price + 0.005:
            continue
        products.append({
            "product_id":   pid,
            "product_name": rec.get("product_name", ""),
            "price":        round(price, 2),
            "reason":       rec.get("reason", ""),
        })
        used_pids.add(pid)
        total += price

    # If still over max_price, remove most expensive until under
    while total > max_price + 0.005 and products:
        most_exp = max(products, key=lambda p: p.get("price", 0))
        products.remove(most_exp)
        total = round(sum(p.get("price", 0) for p in products), 2)

    total = round(total, 2)
    return {
        "products":           products,
        "total_price":        total,
        "budget_used_pct":    round(total / max_price * 100, 1) if max_price > 0 else 0.0,
        "basket_explanation": (
            "Basket assembled using FAISS semantic retrieval and diversity reranking, "
            "personalised for your nutritional profile and taste preferences."
        ),
    }


# ── Flask app ─────────────────────────────────────────────────────────────────
app  = Flask(__name__, static_folder=None)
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


@app.route("/user/<user_id>")
def user_profile(user_id):
    _SKIP = {"", "aucune", "aucun", "none", "n/a", "na", "-", "nan"}

    _FIELD_ALIASES = {
        "name":               ["name", "nom", "prenom", "first_name", "username"],
        "diet_type":          ["diet_type", "type_de_regime", "regime", "diet", "type_regime"],
        "taste_profile":      ["taste_profile", "taste", "gout", "tastes", "taste_preferences", "profil_gustatif"],
        "liked_foods":        ["liked_foods", "aliments_aimes", "likes", "foods_liked", "preferred_foods", "aimes"],
        "disliked_foods":     ["disliked_foods", "aliments_non_aimes", "dislikes", "foods_disliked"],
        "allergies":          ["allergies", "allergie", "food_allergies", "allergy"],
        "medical_conditions": ["medical_conditions", "conditions_medicales", "health_conditions", "medical", "sante"],
        "main_goal":          ["main_goal", "objectif_principal", "goal", "objectif", "goals"],
        "activity_level":     ["activity_level", "niveau_activite", "activite", "activity"],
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

    return jsonify(result)


@app.route("/recommend", methods=["POST"])
def recommend():
    body    = request.get_json(force=True)
    user_id = body["user_id"]
    method  = body["method"]
    mode    = body["mode"]          # "cold_start" | "with_history" | "basket"
    k       = int(body.get("k", 5))
    # Explicit product names typed in the UI (used for with_history and basket modes)
    items   = [s.strip() for s in body.get("items", []) if str(s).strip()]

    # Resolve the history list to pass to each recommender
    if mode == "cold_start":
        history = None                              # recommender uses its own cold-start path
    elif mode == "with_history":
        # Prefer what the user typed; fall back to purchase history from data files
        history = items or _cf_ev._parse_user_history(user_id) or None
    elif mode == "nutritional":
        history = None
    else:  # basket
        history = items or None

    t0 = time.perf_counter()
    try:
        if method == "content_based":
            if mode == "basket":
                recs = _cb_ev._rec.recommend_basket(items, k=k)
            elif mode == "nutritional":
                recs = _cb_ev._rec.recommend_nutritional(user_id, k=k)
            else:
                recs = _cb_ev._rec.recommend(user_id, k=k, history=history)
        elif method == "collaborative_filtering":
            if mode == "basket":
                recs = _cf_ev._rec.recommend_basket(items, k=k)
            elif mode == "nutritional":
                recs = _cf_ev._rec.recommend_nutritional(user_id, k=k)
            else:
                recs = _cf_ev._rec.recommend(user_id, k=k, history=history)
        elif method == "llm":
            if _llm_raw is None:
                return jsonify({"error": f"LLM unavailable: {_llm_error}"}), 503
            if mode == "basket":
                recs = _llm_raw.recommend(user_id, mode="basket", context=items or [], k=k)
            elif mode == "nutritional":
                recs = _llm_raw.recommend(user_id, mode="nutritional_goals", k=k)
            else:
                recs = _llm_raw.recommend(user_id, mode="home", k=k, history=history)
        elif method == "phase2":
            if _phase2_pipeline is None:
                return jsonify({"error": f"Phase2-Pipeline unavailable: {_phase2_error}"}), 503
            basket_pids = _names_to_product_ids(items) if items else []
            if mode == "basket":
                recs = _phase2_pipeline.recommend(user_id, mode="basket_complement", k=k, basket=basket_pids)
            elif mode == "nutritional":
                recs = _phase2_pipeline.recommend(user_id, mode="nutritional_goals", k=k)
            else:
                recs = _phase2_pipeline.recommend(user_id, mode="what_you_might_like", k=k, history=history)
        else:
            return jsonify({"error": f"Unknown method: {method!r}"}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    latency_ms = (time.perf_counter() - t0) * 1000
    return jsonify({"recommendations": recs, "latency_ms": round(latency_ms, 1)})


@app.route("/chat", methods=["POST"])
def chat():
    if _llm_raw is None:
        return jsonify({"error": "LLM unavailable"}), 503

    body    = request.get_json(force=True)
    user_id = body.get("user_id", "")
    message = body["message"]

    t0 = time.perf_counter()
    try:
        recs = _llm_raw.recommend(user_id, mode="query", context=message, k=5)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    latency_ms = (time.perf_counter() - t0) * 1000
    return jsonify({"reply": recs, "latency_ms": round(latency_ms, 1)})


@app.route("/create_basket", methods=["POST"])
def create_basket():
    body      = request.get_json(force=True)
    user_id   = body["user_id"]
    min_price = float(body.get("min_price", 0.0))
    max_price = float(body["max_price"])
    method    = body.get("method", "llm")

    if method == "phase2":
        if _phase2_pipeline is None:
            return jsonify({"error": f"Phase2-Pipeline unavailable: {_phase2_error}"}), 503
        t0 = time.perf_counter()
        try:
            result = _build_phase2_basket(user_id, min_price, max_price)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500
        result.update(_compute_nutritional_summary(result["products"], _products_df))
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return jsonify(result)

    if _llm_raw is None:
        return jsonify({"error": "Basket generation failed — please try again"}), 503

    t0 = time.perf_counter()
    try:
        result = _llm_raw.create_basket(user_id, min_price, max_price)
    except Exception:
        return jsonify({"error": "Basket generation failed — please try again"}), 500

    # Validation 1: remove products whose product_id is not in the catalogue
    valid_pids = set(_llm_raw._catalogue["product_id"].astype(str))
    before_count = len(result["products"])
    for p in result["products"]:
        pid = p.get("product_id", "")
        print(f"[Basket/LLM] product_id={pid!r} valid={pid in valid_pids} name={p.get('product_name', '')!r}")
    result["products"] = [p for p in result["products"] if p.get("product_id", "") in valid_pids]
    print(f"[Basket/LLM] {before_count} products from LLM, {len(result['products'])} passed ID validation")

    # Validation 2: enforce max_price — remove most expensive until under budget
    while result.get("total_price", 0) > max_price + 0.005 and result["products"]:
        most_exp = max(result["products"], key=lambda p: p.get("price", 0))
        result["products"].remove(most_exp)
        result["total_price"] = round(sum(p.get("price", 0) for p in result["products"]), 2)

    # Validation 3: enforce min_price — add highest-price catalogue items that fit
    if result.get("total_price", 0) < min_price - 0.005 and "product_id" in _products_df.columns:
        price_col = next(
            (c for c in ("price", "prix", "unit_price", "Price", "Prix", "price_eur")
             if c in _products_df.columns),
            None,
        )
        if price_col:
            basket_pids = {p["product_id"] for p in result["products"]}
            extras = (
                _products_df[~_products_df["product_id"].astype(str).isin(basket_pids)]
                .assign(_p=pd.to_numeric(_products_df[price_col], errors="coerce"))
                .dropna(subset=["_p"])
                .sort_values("_p", ascending=False)
            )
            for _, row in extras.iterrows():
                if result.get("total_price", 0) >= min_price - 0.005:
                    break
                price = float(row["_p"])
                if price <= 0 or result.get("total_price", 0) + price > max_price + 0.005:
                    continue
                result["products"].append({
                    "product_id":           str(row["product_id"]),
                    "product_name":         str(row.get("title", "")),
                    "quantity_description": "",
                    "price":                round(price, 2),
                })
                result["total_price"] = round(
                    sum(p.get("price", 0) for p in result["products"]), 2
                )

    result["budget_used_pct"] = (
        round(result["total_price"] / max_price * 100, 1) if max_price > 0 else 0.0
    )

    # Validation 4: fallback explanation
    if not result.get("basket_explanation", "").strip():
        result["basket_explanation"] = (
            "This basket was selected to match your nutritional goals and taste preferences."
        )

    result.update(_compute_nutritional_summary(result["products"], _products_df))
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
    app.run(debug=False, port=5000)
