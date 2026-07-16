"""
LLM-powered recommendation module for Amanda (fruits & vegetables shop).
Uses the OpenAI API to generate context-aware, ranked product recommendations.

recommend()        — delegates to recommend_personalised(); single primary path
                     basket awareness triggers automatically when basket is non-empty
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parent.parent))
from Phase1.pairings.pairing_filter import load_pairings
from baselines import goal_weights_cache as _gwc
from baselines.nutritional_targets import (
    get_basket_daily_targets,
    compute_basket_coverage,
    get_gap_filling_products,
    GAP_FILL_TARGET_FLOOR,
)
from baselines.utils import get_basket_aware_weights, match_items_to_catalogue, get_family

logger = logging.getLogger(__name__)


_MAX_CATALOGUE_CHARS = 24000
MAX_RESPONSE_TOKENS = 1500       # LLM response length cap for _call_llm()
MIN_BASKET_PRODUCTS = 10         # floor on create_basket()'s max_products cap
BASKET_PRODUCTS_PER_DAY = 4      # estimated products/day used to scale the basket product cap
MAX_MATCHED_SAMPLE   = 60        # profile-matched products sampled into the basket catalogue slice
MAX_UNMATCHED_SAMPLE  = 40       # unmatched products sampled in for variety
# Extra catalogue columns added for personalised mode (env + key micronutrients)
_PERSONALISED_EXTRA_COLS = [
    "co2_kg_per_kg", "env_score_mpt", "is_bio", "is_local",
    "vitamin_c_mg_per_100g", "potassium_mg_per_100g",
    "folate_ug_per_100g", "beta_carotene_ug_per_100g",
    "magnesium_mg_per_100g", "iron_mg_per_100g",
]

# Columns treated as purchase / behavioural history in users.xlsx
_HISTORY_COLS = {"purchase_history", "last_purchases", "history", "bought", "orders",
                 "purchases", "past_purchases", "bought_items", "order_history"}
# Columns treated as preferences / dietary info
_PREF_COLS = {"preferences", "dietary", "diet", "likes", "dislikes"}
# Fields surfaced as hard/soft constraints in a dedicated prompt section
_CONSTRAINT_FIELDS = {
    "allergies", "allergens", "intolerances", "strict_exclusions",
    "diet_type", "religious_constraints", "disliked_foods",
}
_CONSTRAINT_EMPTY = {"", "none", "aucune", "nan", "n/a", "no"}
_CONSTRAINT_LABELS = {
    "allergies":            "Allergies",
    "allergens":            "Allergens",
    "intolerances":         "Intolerances",
    "strict_exclusions":    "Strict exclusions",
    "diet_type":            "Diet type",
    "religious_constraints":"Religious constraints",
    "disliked_foods":       "Soft dislikes (avoid if possible)",
}
# Columns treated as nutritional goals or health targets
_NUTRITION_COLS = {
    "nutritional_goals", "nutrition_goals", "health_goals", "caloric_target",
    "calorie_target", "protein_target", "fiber_target", "nutrient_needs",
    "health_conditions", "bmi", "activity_level", "goal",
}
# Nutritional columns to include from the catalogue
_CATALOGUE_NUTRITION_COLS = [
    "energy_kcal_per_100g", "proteins_per_100g", "carbohydrates_per_100g",
    "sugars_per_100g", "fat_per_100g", "fiber_per_100g", "salt_per_100g",
    "vitamin_c_mg_per_100g", "potassium_mg_per_100g", "folate_ug_per_100g",
    "beta_carotene_ug_per_100g", "magnesium_mg_per_100g", "iron_mg_per_100g",
    "nutritional_benefits",
]


def deduplicate_by_family(products: list[dict], products_df: pd.DataFrame) -> list[dict]:
    """
    Removes duplicate product families from a basket (e.g. three strawberry
    varieties collapse to one). Keeps the first occurrence of each family.
    """
    seen_families: dict[str, str] = {}
    deduplicated: list[dict] = []
    removed: list[str] = []

    for product in products:
        pid = product.get("product_id", "")
        rows = products_df[products_df["product_id"] == pid]
        if len(rows) == 0:
            deduplicated.append(product)
            continue

        title  = rows.iloc[0].get("title", "")
        family = get_family(title)

        if family not in seen_families:
            seen_families[family] = title
            deduplicated.append(product)
        else:
            removed.append(title)
            logger.info(
                "[Basket dedup] Removed %s — same family as %s (%s)",
                title, seen_families[family], family,
            )

    if removed:
        logger.info(
            "[Basket dedup] Removed %d duplicate family products: %s",
            len(removed), removed,
        )

    return deduplicated


class LLMRecommender:
    """OpenAI-powered product recommender for the Amanda shop."""

    def __init__(
        self,
        catalogue_path: str,
        users_path: str,
        model: str = "gpt-4o-mini",
        pairings_path: str = "",
    ) -> None:
        _t_total = time.perf_counter()

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY environment variable is not set.")
        self.model = model

        _t0 = time.perf_counter()
        self._client = OpenAI(api_key=api_key)
        logger.debug("LLM: OpenAI client %.2fs", time.perf_counter() - _t0)

        _t0 = time.perf_counter()
        self._catalogue = self._load_catalogue(catalogue_path)
        logger.debug("LLM: load catalogue %.2fs", time.perf_counter() - _t0)

        _t0 = time.perf_counter()
        self._users = self._load_users(users_path)
        logger.debug("LLM: load users %.2fs", time.perf_counter() - _t0)

        _t0 = time.perf_counter()
        _ppath = pairings_path or str(
            Path(catalogue_path).parent.parent / "processed" / "flavour_pairings_534.json"
        )
        self._pairings = load_pairings(_ppath)
        if self._pairings:
            logger.info("Loaded flavour pairings for %d products.", len(self._pairings))
        logger.debug("LLM: load pairings %.2fs", time.perf_counter() - _t0)

        _t0 = time.perf_counter()
        _cache_path = str(Path(__file__).parent / "goal_weights_cache_534.json")
        self._goal_weights_cache = _gwc.load_or_rebuild(_cache_path, self._users)
        logger.debug("LLM: goal weights cache %.2fs", time.perf_counter() - _t0)

        logger.debug("LLM loaded in %.1fs", time.perf_counter() - _t_total)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _load_catalogue(self, path: str) -> pd.DataFrame:
        """Load catalogue from Excel and assign P-format product IDs."""
        df = pd.read_excel(path)
        df.insert(0, "product_id", [f"P{i + 1:04d}" for i in range(len(df))])
        return df

    def _load_users(self, path: str) -> pd.DataFrame:
        """Load user profiles from Excel."""
        return pd.read_excel(path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def recommend(
        self,
        user_id: Any,
        k: int = 5,
        history: list[str] | None = None,
        basket: list[str] | None = None,
        mode: str = "with_history",
    ) -> list[dict]:
        """
        Delegate to recommend_personalised().

        mode="cold_start"   → profile-only; history argument is ignored
        mode="with_history" → history passed through as-is (default)
        """
        effective_history = None if mode == "cold_start" else history
        return self.recommend_personalised(user_id, k=k, history=effective_history, basket=basket)

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------

    def _get_user_goal_weights(self, user_id: Any) -> dict | None:
        """
        Return goal weights for the user if they differ from defaults (i.e. they
        have specific nutritional goals).  Returns None if the user is unknown or
        has only default weights, so the caller can skip injecting the section.
        """
        uid_str = str(user_id)
        weights = self._goal_weights_cache.get(uid_str)
        if not weights:
            return None
        defaults = _gwc.default_weights()
        has_specific = any(
            abs(weights.get(k, 0.0) - defaults.get(k, 0.0)) > 0.01
            for k in _gwc.ALL_AXES
        )
        return weights if has_specific else None

    def _catalogue_snippet(self) -> str:
        """Catalogue CSV (slim columns) for the personalised-mode prompt, truncated if oversized."""
        slim_cols = ["product_id", "title", "type", "tags"] + _CATALOGUE_NUTRITION_COLS
        cols = [c for c in slim_cols if c in self._catalogue.columns]
        snippet = self._catalogue[cols].to_csv(index=False)
        if len(snippet) > _MAX_CATALOGUE_CHARS:
            full_lines = snippet.count("\n")
            trunc_lines = snippet[:_MAX_CATALOGUE_CHARS].count("\n")
            cut_products = max(0, full_lines - trunc_lines)
            logger.warning(
                "Catalogue truncated at %d chars (~%d products cut off). "
                "Consider raising _MAX_CATALOGUE_CHARS.",
                _MAX_CATALOGUE_CHARS, cut_products,
            )
            snippet = snippet[:_MAX_CATALOGUE_CHARS] + "\n... (catalogue truncated)"
        return snippet

    def _user_profile(self, user_id: Any, extra_history: list[str] | None) -> str:
        """Build the user-profile prompt section, bucketed into demographics/nutrition/prefs/constraints/history."""
        row = None
        for col in ("user_id", "id", "ID", "User_id", "userId"):
            if col in self._users.columns:
                match = self._users[self._users[col] == user_id]
                if not match.empty:
                    row = match.iloc[0]
                break

        if row is None:
            try:
                row = self._users.iloc[int(user_id)]
            except (IndexError, ValueError):
                pass

        if row is None:
            return f"User ID {user_id!r} not found — no profile available."

        data = row.dropna().to_dict()

        # Split into demographic, preferences, constraints, and history buckets
        prefs, hist, nutrition, constraints, other = {}, {}, {}, {}, {}
        for k, v in data.items():
            k_lower = k.lower()
            if k_lower in _CONSTRAINT_FIELDS:
                constraints[k] = v
            elif k_lower in _HISTORY_COLS:
                hist[k] = v
            elif k_lower in _NUTRITION_COLS:
                nutrition[k] = v
            elif k_lower in _PREF_COLS:
                prefs[k] = v
            else:
                other[k] = v

        def _fmt(d: dict) -> str:
            return "\n".join(f"    {k}: {v}" for k, v in d.items())

        sections = [f"  [Demographics & general info]\n{_fmt(other)}"] if other else []
        if nutrition:
            sections.append(f"  [Nutritional goals & health targets]\n{_fmt(nutrition)}")
        if prefs:
            sections.append(f"  [Preferences & dietary]\n{_fmt(prefs)}")
        if constraints:
            constraint_lines = []
            for k, v in constraints.items():
                if str(v).strip().lower() not in _CONSTRAINT_EMPTY:
                    label = _CONSTRAINT_LABELS.get(k.lower(), k)
                    constraint_lines.append(f"    {label}: {v}")
            if constraint_lines:
                sections.append("  [Hard Constraints]\n" + "\n".join(constraint_lines))
        if hist:
            sections.append(f"  [Purchase history]\n{_fmt(hist)}")
        if extra_history:
            sections.append(
                "  [Recent purchases (session)]\n    items: " + ", ".join(extra_history)
            )

        return "\n".join(sections)

    # ------------------------------------------------------------------
    # Basket creation (budget-constrained, nutrition-first)
    # ------------------------------------------------------------------

    def _get_user_row(self, user_id: Any) -> "pd.Series | None":
        """Return the user row for user_id, or None if not found."""
        for col in ("user_id", "id", "ID", "User_id", "userId"):
            if col in self._users.columns:
                match = self._users[self._users[col] == user_id]
                if not match.empty:
                    return match.iloc[0]
                break
        try:
            return self._users.iloc[int(user_id)]
        except (IndexError, ValueError):
            return None

    def _catalogue_snippet_basket(self, catalogue_df: "pd.DataFrame | None" = None) -> str:
        """Catalogue CSV with 5 basket-coverage nutrients + typical serving size per product."""
        from baselines.nutritional_targets import get_serving_size_g as _gsg
        source = catalogue_df if catalogue_df is not None else self._catalogue
        nutrient_cols = [
            "fiber_per_100g", "vitamin_c_mg_per_100g", "potassium_mg_per_100g",
            "beta_carotene_ug_per_100g", "folate_ug_per_100g",
        ]
        want = ["product_id", "title", "type"] + nutrient_cols
        cols = [c for c in want if c in source.columns]
        df = source[cols].copy()
        df["typical_serving_g"] = [
            int(_gsg(row)) for _, row in source.iterrows()
        ]
        snippet = df.to_csv(index=False)
        if len(snippet) > _MAX_CATALOGUE_CHARS:
            snippet = snippet[:_MAX_CATALOGUE_CHARS] + "\n... (catalogue truncated)"
        return snippet

    def create_basket(self, user_id: Any, target_days: float = 3.0) -> dict:
        """
        Ask the LLM to build a basket covering target_days of nutritional needs.

        Returns {"products": [...], "basket_explanation": str, "nutritional_coverage": dict}
        """
        from baselines.nutritional_targets import (
            is_nutrition_excluded,
            has_diabetes,
            DAILY_TARGETS_ADULT,
            NUTRIENT_DISPLAY,
            fill_nutritional_gaps,
        )

        user_row     = self._get_user_row(user_id)
        user_profile = self._user_profile(user_id, None)

        # Extract taste/preference fields for personalisation
        _skip = {"", "none", "aucune", "nan", "n/a", "no"}

        def _field(row, *aliases) -> str:
            if row is None:
                return ""
            for alias in aliases:
                for col in row.index:
                    if col.lower().replace(" ", "_").replace("-", "_") == alias:
                        val = row[col]
                        if pd.notna(val) and str(val).strip().lower() not in _skip:
                            return str(val).strip()
            return ""

        liked_foods        = _field(user_row, "liked_foods", "aliments_aimes", "likes", "foods_liked", "preferred_foods", "aimes")
        disliked_foods     = _field(user_row, "disliked_foods", "aliments_non_aimes", "dislikes", "foods_disliked")
        taste_profile      = _field(user_row, "taste_profile", "taste", "gout", "tastes", "taste_preferences", "profil_gustatif")
        preferred_cuisines = _field(user_row, "preferred_cuisines", "cuisines", "cuisine")
        diet_type          = _field(user_row, "diet_type", "type_de_regime", "regime", "diet", "type_regime")

        # Remove disliked products from catalogue before sending to LLM
        catalogue_for_basket = self._catalogue.copy()
        dislike_words = [w.strip().lower() for w in disliked_foods.split(",") if w.strip()] if disliked_foods else []
        if dislike_words:
            mask = ~catalogue_for_basket["title"].str.lower().apply(
                lambda t: any(dw in str(t) for dw in dislike_words)
            )
            catalogue_for_basket = catalogue_for_basket[mask]

        # Weight catalogue toward profile-matched products, then shuffle
        profile_words = []
        for field_val in (liked_foods, taste_profile):
            if field_val:
                profile_words.extend(
                    w.lower() for w in field_val.replace(",", " ").split()
                    if len(w.strip()) > 2
                )
        profile_words = list(set(profile_words))

        if profile_words and len(catalogue_for_basket) > 20:
            titles_lower = catalogue_for_basket["title"].str.lower()
            matched_mask = titles_lower.apply(lambda t: any(pw in str(t) for pw in profile_words))
            matched   = catalogue_for_basket[matched_mask]
            unmatched = catalogue_for_basket[~matched_mask]
            n_matched   = min(len(matched),   MAX_MATCHED_SAMPLE)
            n_unmatched = min(len(unmatched), MAX_UNMATCHED_SAMPLE)
            parts: list = []
            if n_matched   > 0: parts.append(matched.sample(n_matched,   random_state=None))
            if n_unmatched > 0: parts.append(unmatched.sample(n_unmatched, random_state=None))
            catalogue_for_basket = pd.concat(parts).sample(frac=1, random_state=None).reset_index(drop=True)
        else:
            catalogue_for_basket = catalogue_for_basket.sample(frac=1, random_state=None).reset_index(drop=True)

        catalogue_text = self._catalogue_snippet_basket(catalogue_for_basket)

        _fallback_row = pd.Series(dtype=object)
        basket_targets = get_basket_daily_targets(user_row if user_row is not None else _fallback_row)
        daily_targets_for_prompt = {
            NUTRIENT_DISPLAY[k]: f"{v} {DAILY_TARGETS_ADULT[k]['unit']}/day"
            for k, v in basket_targets.items()
        }
        daily_targets_json = json.dumps(daily_targets_for_prompt, indent=2, ensure_ascii=False)

        min_days     = round(target_days * GAP_FILL_TARGET_FLOOR, 1)
        max_products = max(MIN_BASKET_PRODUCTS, round(target_days * BASKET_PRODUCTS_PER_DAY))
        fiber_min  = round(basket_targets.get("fiber_per_100g",              12.5) * min_days, 1)
        vitc_min   = round(basket_targets.get("vitamin_c_mg_per_100g",      104.5) * min_days, 1)
        k_min      = round(basket_targets.get("potassium_mg_per_100g",     2100.0) * min_days, 0)
        bc_min     = round(basket_targets.get("beta_carotene_ug_per_100g", 3990.0) * min_days, 0)
        folate_min = round(basket_targets.get("folate_ug_per_100g",         181.5) * min_days, 1)

        # Taste profile section prepended to prompt
        taste_lines = []
        if liked_foods:        taste_lines.append(f"Liked foods: {liked_foods}")
        if disliked_foods:     taste_lines.append(f"Disliked foods: {disliked_foods}")
        if taste_profile:      taste_lines.append(f"Taste profile: {taste_profile}")
        if preferred_cuisines: taste_lines.append(f"Preferred cuisines: {preferred_cuisines}")
        if diet_type:          taste_lines.append(f"Diet type: {diet_type}")
        taste_section = ""
        if taste_lines:
            taste_section = (
                "USER TASTE PROFILE:\n"
                + "\n".join(taste_lines)
                + "\n\nThe basket MUST reflect these preferences. "
                "Do not default to generic healthy vegetables (broccoli, carrots, spinach) "
                "if they do not match the user's taste profile. A user who likes tropical fruits "
                "should receive mangoes, papayas, and passion fruit — not broccoli and carrots.\n\n"
            )

        medical_rule_section = ""
        if has_diabetes(user_row if user_row is not None else pd.Series(dtype=object)):
            medical_rule_section = """
MEDICAL RULE — MANDATORY:
This user has type 2 diabetes. Do NOT include dried fruits (dates, dried apricots, raisins,
dried figs), high-sugar fruits (grapes, very ripe bananas), or any product with high
glycaemic index. Prioritise low-GI vegetables, legumes, and fresh fruits with moderate sugar
content (berries, citrus, kiwi).
"""

        system_prompt = f"""You are an expert nutritionist building a shopping basket of fruits and vegetables.

{taste_section}Customer profile:
{user_profile}

Expected fruit and vegetable contribution to daily nutritional targets (INCA3/ANSES, 2017):
{daily_targets_json}
These targets represent the expected contribution of fruit and vegetables to daily nutritional needs, not the full daily requirement. Other food groups (grains, legumes, dairy, meat) cover the remainder.

TARGET: Build a basket where EVERY ONE of the 5 nutrients reaches at least {min_days:.1f} days (= {target_days} × 0.9). This is a per-nutrient floor, not an average.

Per-nutrient minimum contributions required in the basket:
- Fiber:         >= {fiber_min:.1f}g total
- Vitamin C:     >= {vitc_min:.1f}mg total
- Potassium:     >= {k_min:.0f}mg total
- Beta-carotene: >= {bc_min:.0f}µg total
- Folate:        >= {folate_min:.1f}µg total

Available products with nutritional values per 100g and typical serving sizes:
{catalogue_text}

Rules:
1. Select 5-{max_products} products that together meet the per-nutrient minimums above
2. For each product, specify a realistic quantity in grams based on typical grocery purchases:
   - A fruit: 150-300g (1-2 pieces)
   - A vegetable: 200-500g (1 portion)
   - A leafy green: 100-200g (1 bag)
3. Prioritise variety — each product should contribute a DIFFERENT primary nutrient
4. Respect the customer's dietary constraints, allergies, and dislikes listed in their profile
5. Never include products matching the user's disliked foods listed in their profile, even if they would fill a nutritional gap.

EXCLUSION RULE — MANDATORY:
Do NOT include herbs, spices, dried powders, or condiments as basket items. This includes
but is not limited to: thyme, curcuma, paprika, soumbala, coriander, ginger powder, cinnamon,
muscade, saffron, and any other flavouring agent.

These products are consumed in quantities of 5-20g per use, not 150g portions. Including
them as basket items is unrealistic and unhelpful.

Only include products that are consumed as standalone food items in realistic portion sizes:
fruits (100-300g), vegetables (150-300g), legumes (100-200g), salad leaves (100-150g).

DIVERSITY RULE — MANDATORY:
Each product in the basket must be from a completely different product family.

FORBIDDEN: multiple varieties of the same product (e.g. fraise gariguette AND fraise charlotte
AND fraise primo — these are all strawberries and count as ONE family slot).

Before returning your JSON, check every pair of products. If any two share the same base
product type, remove the lower-scoring one and replace it with a product from a completely
different family.

BALANCE RULE — MANDATORY:
The basket MUST contain at least 2 fruit products and at least 2 vegetable products.

Examples of fruits: apple, mango, strawberry, kiwi, orange, banana, grape, peach, pear.

Examples of vegetables: spinach, carrot, broccoli, pepper, courgette, tomato, cauliflower, beetroot.

Do not count herbs, spices, or dried products as fruits or vegetables for this rule.
{medical_rule_section}
Before returning your JSON, verify each nutrient against the minimums above. If any is below its minimum, add one more product targeting that specific gap. Only return JSON when ALL 5 nutrients meet their minimum, or you have reached {max_products} products.

Return ONLY valid JSON:
{{
  "products": [
    {{
      "product_id": "...",
      "product_name": "...",
      "quantity_g": 200,
      "quantity_description": "e.g. 2 pieces (200g)",
      "primary_nutrient": "vitamin_c"
    }}
  ],
  "basket_explanation": "2-3 sentences explaining the nutritional rationale of this basket."
}}"""

        user_message = (
            f"Build a basket covering {target_days} days of my nutritional needs. "
            "Return ONLY the JSON object."
        )

        raw    = self._call_llm(system_prompt, user_message)
        result = self._parse_basket_response(raw)

        products = result.get("products", [])

        # Validate product_ids exist in catalogue
        valid_pids   = set(self._catalogue["product_id"].astype(str))
        before_count = len(products)
        products     = [p for p in products if p.get("product_id", "") in valid_pids]
        if before_count - len(products):
            logger.warning(
                "[LLM Basket] Removed %d products with invalid product_ids",
                before_count - len(products),
            )

        # Remove herbs/spices/condiments the LLM picked despite the exclusion-rule
        # prompt instruction — these are consumed in 5-20g quantities, not realistic
        # basket portions, so they are dropped entirely rather than quantity-capped.
        cat_by_pid   = self._catalogue.set_index("product_id")
        before_count = len(products)
        kept_products = []
        for p in products:
            pid = str(p.get("product_id", ""))
            if pid in cat_by_pid.index and is_nutrition_excluded(cat_by_pid.loc[pid]):
                logger.warning(
                    "[LLM Basket] Removed excluded herb/spice/condiment: %s",
                    p.get("product_name", pid),
                )
                continue
            kept_products.append(p)
        products = kept_products
        if before_count - len(products):
            logger.info(
                "[LLM Basket] Removed %d herb/spice/condiment item(s)",
                before_count - len(products),
            )

        # Collapse multiple varieties of the same product family (e.g. three
        # strawberry cultivars) down to one, before gap-filling tops the basket
        # back up with non-duplicate products if needed.
        products = deduplicate_by_family(products, self._catalogue)
        result["products"] = products

        # Gap-fill: add products until every nutrient meets target_days * 0.9 floor
        if user_row is not None:
            catalogue_for_fill = self._catalogue.copy()
            if dislike_words:
                fill_mask = ~catalogue_for_fill["title"].str.lower().apply(
                    lambda t: any(dw in str(t) for dw in dislike_words)
                )
                catalogue_for_fill = catalogue_for_fill[fill_mask]
            products = fill_nutritional_gaps(
                products, catalogue_for_fill, user_row, target_days, max_products=max_products
            )
            result["products"] = products

        # Compute nutritional coverage using actual quantity_g values
        if user_row is not None and products:
            try:
                basket_for_coverage = [
                    {"product_id": p["product_id"], "quantity_g": p.get("quantity_g", 150)}
                    for p in products
                ]
                coverage = compute_basket_coverage(basket_for_coverage, self._catalogue, user_row)
                coverage["target_days"] = target_days
                result["nutritional_coverage"] = coverage
            except Exception as exc:
                logger.warning("compute_basket_coverage failed: %s", exc)

        return result

    def _parse_basket_response(self, raw: str) -> dict:
        """Parse LLM basket JSON (quantity_g + primary_nutrient format)."""
        text = raw
        if "```" in text:
            start = text.find("{")
            end   = text.rfind("}") + 1
            text  = text[start:end] if start != -1 and end > 0 else text

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            start = raw.find("{")
            end   = raw.rfind("}") + 1
            if start == -1 or end <= 0:
                return {"products": [], "basket_explanation": ""}
            data = json.loads(raw[start:end])

        products: list[dict] = []
        for item in data.get("products", []):
            qty_g = item.get("quantity_g")
            try:
                qty_g = max(1, int(float(qty_g))) if qty_g is not None else 150
            except (ValueError, TypeError):
                qty_g = 150
            products.append({
                "product_id":           str(item.get("product_id", "")),
                "product_name":         str(item.get("product_name", "")),
                "quantity_g":           qty_g,
                "quantity_description": str(item.get("quantity_description", f"{qty_g}g")),
                "primary_nutrient":     str(item.get("primary_nutrient", "")),
            })

        return {
            "products":           products,
            "basket_explanation": str(data.get("basket_explanation", "")).strip(),
        }

    # ------------------------------------------------------------------
    # Personalised mode
    # ------------------------------------------------------------------

    def _catalogue_snippet_personalised(self) -> str:
        """Catalogue CSV with base nutrition cols + environmental + key micronutrient cols."""
        slim_cols = (
            ["product_id", "title", "type", "tags"]
            + _CATALOGUE_NUTRITION_COLS
            + [c for c in _PERSONALISED_EXTRA_COLS if c not in _CATALOGUE_NUTRITION_COLS]
        )
        cols = [c for c in slim_cols if c in self._catalogue.columns]
        snippet = self._catalogue[cols].to_csv(index=False)
        if len(snippet) > _MAX_CATALOGUE_CHARS:
            snippet = snippet[:_MAX_CATALOGUE_CHARS] + "\n... (catalogue truncated)"
        return snippet

    def _build_personalised_prompt(
        self,
        user_text: str,
        weights: dict,
        goal_weights: dict,
        days_covered: "dict | None",
        basket_products: "list[dict] | None",
        history: "list[str] | None" = None,
        k: int = 5,
    ) -> str:
        """Build a system prompt for personalised mode."""
        taste_w = weights["taste"]
        nutr_w  = weights["nutrition"]
        env_w   = weights["environmental"]

        # Hard rule block + sec5 reinforcement — generated when basket items are present
        hard_rule_block = ""
        sec5 = ""
        if basket_products:
            blocked_lines = "\n".join(
                f"  - {p['product_id']}: {p['title']}" for p in basket_products
            )
            hard_rule_block = (
                f"HARD RULE — DO NOT RECOMMEND ANY OF THESE ITEMS UNDER ANY CIRCUMSTANCES. "
                f"They are already in the user's basket:\n{blocked_lines}\n\n"
                f"This rule overrides all other instructions. If you recommend any item from "
                f"this list, the response is invalid. Check every product_id in your JSON "
                f"response against this list before returning.\n\n---\n\n"
            )
            sec5 = (
                f"\n## Basket — already added items (BLOCKED)\n"
                f"These product IDs are already in the basket. You MUST NOT include them "
                f"in the JSON response under any circumstances:\n"
                f"{blocked_lines}\n"
                f"(Repeats the hard rule at the very top of this prompt.)"
            )

        # [CONSTRAINTS] — history exclusion bullet (present only when history is provided)
        if history:
            history_list = ", ".join(history)
            history_exclusion_block = (
                f"\n• Exclude from recommendations any product the user has already "
                f"purchased. These are listed under [Recent purchases (session)] in the "
                f"profile above and include: {history_list}."
            )
        else:
            history_exclusion_block = ""

        # [TASTE] — history-aware reason instruction
        if history:
            taste_history_note = (
                "\n• When recommending based on taste, reference at least one past purchase "
                "from the user's purchase history in the reason string to explain why this "
                "product matches their taste profile."
            )
        else:
            taste_history_note = ""

        # [NUTRITION] — goal weights JSON (always shown) + basket coverage (when present)
        nonzero_gw = {k: round(float(v), 3) for k, v in goal_weights.items() if v != 0}
        gw_json = json.dumps(nonzero_gw, indent=2)

        if basket_products and days_covered is not None:
            dc_json = json.dumps(
                {k: round(float(v), 3) for k, v in days_covered.items()}, indent=2
            )
            basket_nutrition_context = (
                f"\nCurrent basket nutritional coverage (days of daily needs):\n{dc_json}\n"
                f"Axes below 1.0 day are under-covered — prioritise items that fill these "
                f"gaps while respecting the nutrition weight above."
            )
        else:
            basket_nutrition_context = ""

        catalogue_text = self._catalogue_snippet_personalised()

        sec7 = (
            "NEVER recommend products that violate the user's allergies, intolerances, "
            "strict exclusions, diet type, or religious constraints listed above. "
            "These are hard rules that override all other scoring signals.\n\n"
            "For each recommendation, reason must follow this template:\n"
            " '[Product] scores well on [dominant signal: taste/nutrition/environment] "
            "for you because [specific reason]. It also [secondary signal mention].'\n\n"
            "Always cite at least one specific value (nutrient value with unit, CO2 value, "
            "or profile field) in each reason.\n"
            "Never use generic phrases like 'a great choice' without specifics.\n"
            f"Verify your {k} recommendations cover {k} different product categories "
            f"before returning.\n"
            "Return ONLY valid JSON array. No explanation outside JSON."
        )

        diversity_rule_block = (
            f"DIVERSITY RULE — THIS IS MANDATORY: Each of the {k} recommendations must "
            f"be from a completely different product category. Forbidden: multiple varieties "
            f"of the same product (e.g. two types of tomatoes, two types of apples). "
            f"Required: replace the second item of any repeated product type with a product "
            f"from a different category. Before returning JSON, check every pair of "
            f"recommendations — if any two share the same product type, replace the "
            f"lower-scoring one with something from a different category.\n\n---\n\n"
        )

        coverage_state   = weights.get("coverage_state", "")
        coverage_note    = (
            "Focus on filling nutritional gaps — basket is low on some nutrients."
            if coverage_state == "low"
            else "Basket nutrition is well covered — focus on taste and variety."
            if coverage_state == "high"
            else "Balance taste and nutrition equally."
            if coverage_state == "medium"
            else ""
        )
        weights_header   = (
            "Recommendation priority weights for this user (adjusted based on current basket coverage):"
            if coverage_state
            else "Recommendation priority weights for this user:"
        )
        coverage_note_line = f"\n{coverage_note}" if coverage_note else ""

        return f"""{hard_rule_block}{diversity_rule_block}You are a personal shopper for Amanda, an online fresh fruit and vegetable shop.

## User profile
{user_text}

## Recommendation priority weights
{weights_header}
  Taste / preference fit: {taste_w:.0%}
  Nutritional alignment:  {nutr_w:.0%}
  Environmental impact:   {env_w:.0%}{coverage_note_line}
Rank products so that the final recommendation reflects these priorities. Do not apply equal weight to all three — the weights above define the relative importance for THIS user.

## Scoring signals

[CONSTRAINTS] — apply first; these rules override all scoring signals
• Hard-remove any product that violates the user's allergies, allergens, intolerances, strict exclusions, diet type, or religious constraints listed in the profile above.
• Soft-deprioritise (do NOT hard-remove) items matching "Soft dislikes (avoid if possible)" — they may appear only if no suitable alternative exists, and must rank below non-disliked products.{history_exclusion_block}

[TASTE] — weight {taste_w:.0%}
• Favour products that match the user's liked foods, preferred cuisines, and diet type.
• Never recommend a product that matches any hard constraint listed above.{taste_history_note}

[NUTRITION] — weight {nutr_w:.0%}
• Use the goal weights below to favour products scoring well on high-weight axes.
  Positive weight = the user wants MORE of this nutrient (higher catalogue value = better score).
  Negative weight = the user wants LESS of this nutrient (lower catalogue value = better score).
• Reference the user's main goal in at least one reason string.
• Do not recommend dried herbs, spices, or condiments (thyme, curcuma, paprika,
  muscade, etc.) as primary nutritional recommendations. These have extreme per-100g
  values but are consumed in tiny quantities and do not meaningfully contribute to
  daily nutrition at realistic serving sizes. They may be included only as flavour
  additions if they genuinely match the user's taste profile.
Nutritional goal weights:
{gw_json}
{basket_nutrition_context}
[ENVIRONMENT] — weight {env_w:.0%}
• Prefer products with a lower co2_kg_per_kg value (lower CO2 = better).
• Prefer products with a higher env_score_mpt value (higher = better).
• Where those signals are equal, use is_bio=1 then is_local=1 as tiebreakers.
• Apply environmental scoring proportionally to the environmental weight above.{sec5}

## Available catalogue
Only recommend products from this catalogue. The first column is product_id.
{catalogue_text}

## Output instructions
{sec7}

## Output format
Return ONLY a valid JSON array — no prose, no markdown, no extra text.
Each element must have exactly these keys:
    "rank"         : integer starting at 1
    "product_id"   : string (e.g. "P0001")
    "product_name" : string, the product title from the catalogue
    "section"      : "Personalised"
    "reason"       : 1–2 sentences following the template above
"""

    def recommend_personalised(
        self,
        user_id: Any,
        k: int = 5,
        history: "list[str] | None" = None,
        basket: "list[str] | None" = None,
    ) -> list[dict]:
        """
        Return up to k personalised recommendations combining taste, nutrition, and
        environmental signals weighted by the user's profile.

        When basket is provided the prompt includes a hard rule blocking basket items
        and basket nutritional coverage (gaps) for complementary selection.
        """
        user_row = self._get_user_row(user_id)

        weights  = get_basket_aware_weights(user_row, basket, self._catalogue)
        taste_w  = weights["taste"]
        nutr_w   = weights["nutrition"]
        env_w    = weights["environmental"]

        uid_str      = str(user_id)
        goal_weights = self._goal_weights_cache.get(uid_str) or _gwc.default_weights()

        # Match basket item names to catalogue rows (exact → partial → first-word fallback)
        basket_products = match_items_to_catalogue(basket, self._catalogue) if basket else []
        basket_aware    = bool(basket_products)

        if basket and not basket_aware:
            logger.warning(
                "[LLM] recommend_personalised: no basket items matched catalogue — "
                "proceeding without basket context"
            )

        # Compute basket nutritional coverage when items were resolved
        days_covered: "dict | None" = None
        if basket_products:
            safe_row = user_row if user_row is not None else pd.Series(dtype=object)
            try:
                cov = compute_basket_coverage(
                    [{"product_id": p["product_id"]} for p in basket_products],
                    self._catalogue, safe_row,
                )
                days_covered = cov.get("days_covered", {})
            except Exception as exc:
                logger.warning(
                    "[LLM] recommend_personalised: basket coverage failed: %s — "
                    "proceeding without basket context", exc,
                )

        user_text = self._user_profile(user_id, history)
        system_prompt = self._build_personalised_prompt(
            user_text=user_text,
            weights=weights,
            goal_weights=goal_weights,
            days_covered=days_covered,
            basket_products=basket_products,
            history=history,
            k=k,
        )

        user_message = (
            f"Please recommend {k} products for this user in personalised mode, "
            f"balancing taste ({taste_w:.0%}), nutrition ({nutr_w:.0%}), and "
            f"environmental impact ({env_w:.0%}) according to the priorities above."
        )

        raw  = self._call_llm(system_prompt, user_message)

        recs = self._parse_response(raw)

        # Post-LLM safety filter: remove basket items the LLM recommended despite the hard rule
        if basket_products:
            basket_pids = {p["product_id"] for p in basket_products}
            filtered    = [r for r in recs if r["product_id"] not in basket_pids]
            removed     = len(recs) - len(filtered)
            if removed:
                logger.warning(
                    "[LLM] Removed %d basket item(s) from recommendations despite "
                    "explicit hard-rule prompt instruction",
                    removed,
                )
            recs = filtered

        # Gap-filling slots (only when basket items were resolved)
        if basket_products:
            n_gap    = max(2, k // 5 + 1)
            n_normal = k - n_gap
            recs     = recs[:n_normal]
            _already = {r["product_id"] for r in recs}
            _basket_items = [{"product_id": p["product_id"]} for p in basket_products]
            _safe_row = user_row if user_row is not None else pd.Series(dtype=object)
            try:
                _gap_items = get_gap_filling_products(
                    _basket_items, self._catalogue, _safe_row,
                    _already, n_gap,
                )
                for gi in _gap_items:
                    recs.append({
                        "rank":         len(recs) + 1,
                        "product_id":   gi["product_id"],
                        "product_name": gi["product_name"],
                        "section":      "Nutritional Gap",
                        "score":        0.0,
                        "reason":       gi["reason"],
                        "gap_fill":     True,
                        "gap_nutrient": gi["gap_nutrient"],
                    })
            except Exception as exc:
                logger.warning("[LLM] Gap-filling failed: %s", exc)

        return [
            {
                **rec,
                "taste_weight":     round(taste_w, 4),
                "nutrition_weight": round(nutr_w,  4),
                "env_weight":       round(env_w,   4),
                "basket_aware":     basket_aware,
            }
            for rec in recs
        ]

    # ------------------------------------------------------------------
    # LLM call & response parsing
    # ------------------------------------------------------------------

    def _call_llm(self, system_prompt: str, user_message: str) -> str:
        """Send a chat completion request and return the raw response text."""
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0,
            max_tokens=MAX_RESPONSE_TOKENS,
        )
        return response.choices[0].message.content.strip()

    def _parse_response(self, raw: str) -> list[dict]:
        """Parse the JSON array from the LLM response, tolerating minor noise."""
        text = raw

        # Strip markdown code fences if present
        if "```" in text:
            start = text.find("[")
            end = text.rfind("]") + 1
            text = text[start:end] if start != -1 and end > 0 else text

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            start = raw.find("[")
            end = raw.rfind("]") + 1
            if start == -1 or end <= 0:
                raise ValueError(f"LLM response is not valid JSON:\n{raw}")
            data = json.loads(raw[start:end])

        required = {"rank", "product_id", "product_name", "reason"}
        cleaned = [
            {
                "rank":         int(item["rank"]),
                "product_id":   str(item["product_id"]),
                "product_name": str(item["product_name"]),
                "section":      str(item.get("section", "")),
                "score":        0.0,
                "reason":       str(item["reason"]),
            }
            for item in data
            if required.issubset(item.keys())
        ]
        return sorted(cleaned, key=lambda x: x["rank"])


# ------------------------------------------------------------------
# Stand-alone test — run with: python baselines/LLM_only.py
# ------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _CATALOGUE = os.path.join(_BASE, "data", "clean", "amanda_products_clean.xlsx")
    _USERS = os.path.join(_BASE, "data", "clean", "amanda_users_clean.xlsx")

    recommender = LLMRecommender(_CATALOGUE, _USERS)

    # Resolve the first available user identifier
    _users_df = pd.read_excel(_USERS)
    _first_user: Any = 0
    for _col in ("user_id", "id", "ID", "User_id", "userId"):
        if _col in _users_df.columns:
            _first_user = _users_df[_col].iloc[0]
            break

    print(f"Running examples for user: {_first_user!r}\n")

    # --- Example 1: personalised — cold start (no history) ---
    print(">>> recommend() — personalised, cold start")
    p_recs = recommender.recommend(_first_user, k=5)
    if p_recs:
        r0 = p_recs[0]
        print(
            f"  Weights: taste={r0['taste_weight']:.0%}  "
            f"nutrition={r0['nutrition_weight']:.0%}  "
            f"env={r0['env_weight']:.0%}"
        )
        for r in p_recs:
            print(f"  #{r['rank']}  [{r['product_id']}]  {r['product_name']}\n       {r['reason']}")

    # --- Example 2: personalised — basket-aware ---
    print("\n>>> recommend() — personalised, with basket")
    b_recs = recommender.recommend(
        _first_user, k=5,
        basket=["melon jaune - maroc", "gingembre - chine"],
    )
    if b_recs:
        r0 = b_recs[0]
        print(
            f"  basket_aware={r0.get('basket_aware')}  "
            f"Weights: taste={r0['taste_weight']:.0%}  "
            f"nutrition={r0['nutrition_weight']:.0%}  "
            f"env={r0['env_weight']:.0%}"
        )
        for r in b_recs:
            print(f"  #{r['rank']}  [{r['product_id']}]  {r['product_name']}\n       {r['reason']}")

    # --- Example 3: basket-aware personalised (basket triggers complement logic internally) ---
    print("\n>>> recommend() — basket-aware personalised")
    recommender.recommend(_first_user, basket=["Banana", "Spinach", "Lemon"], k=5)
