"""
LLM-powered recommendation module for Amanda (fruits & vegetables shop).
Uses the OpenAI API to generate context-aware, ranked product recommendations.

Four recommendation modes:
  home              — agentic main-screen picks (no explicit intent; LLM reasons about the user)
  query             — free-text search (e.g. "something sweet for a snack")
  basket            — suggest items complementary to the user's current basket
  nutritional_goals — rank by weighted micronutrient profile match
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parent.parent))
from Phase1.pairings.pairing_filter import load_pairings, get_complements
from baselines import goal_weights_cache as _gwc

logger = logging.getLogger(__name__)


_MAX_CATALOGUE_CHARS = 24000
_K_DEFAULTS = {"home": 8, "query": 5, "basket": 5, "recipe": 10, "nutritional_goals": 10}

# Columns treated as purchase / behavioural history in users.xlsx
_HISTORY_COLS = {"purchase_history", "last_purchases", "history", "bought", "orders",
                 "purchases", "past_purchases", "bought_items", "order_history"}
# Columns treated as preferences / dietary info
_PREF_COLS = {"preferences", "dietary", "diet", "likes", "dislikes", "allergies", "allergens"}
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


class LLMRecommender:
    """OpenAI-powered product recommender for the Amanda shop."""

    def __init__(
        self,
        catalogue_path: str,
        users_path: str,
        model: str = "gpt-4o-mini",
        pairings_path: str = "",
    ) -> None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY environment variable is not set.")
        self.model = model
        self._client = OpenAI(api_key=api_key)
        self._catalogue = self._load_catalogue(catalogue_path)
        self._users = self._load_users(users_path)
        # Flavour pairing cache — auto-detected at standard path if not given
        _ppath = pairings_path or str(
            Path(catalogue_path).parent.parent / "processed" / "flavour_pairings.json"
        )
        self._pairings = load_pairings(_ppath)
        if self._pairings:
            logger.info("Loaded flavour pairings for %d products.", len(self._pairings))
        _cache_path = str(Path(__file__).parent / "goal_weights_cache.json")
        self._goal_weights_cache = _gwc.load_or_rebuild(_cache_path, self._users)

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
        mode: str,
        context: str | list[str] | None = None,
        k: int | None = None,
        history: list[str] | None = None,
    ) -> list[dict]:
        """
        Return up to k ranked product recommendations.

        Parameters
        ----------
        user_id : value matching the id column in users.xlsx, or an integer row index.
        mode    : "home" | "query" | "basket" | "recipe"
        context :
            home   → None (ignored; LLM reasons from profile alone)
            query  → free-text search string
            basket → list of product names / IDs already in the basket
            recipe → recipe name or short description
        k       : max recommendations (defaults: home=8, query=5, basket=5, recipe=10)
        history : optional explicit purchase history list to append to the user profile
        """
        mode = mode.lower()
        if mode not in _K_DEFAULTS:
            raise ValueError(f"mode must be 'home', 'query', 'basket', or 'recipe'; got {mode!r}")

        n = k if k is not None else _K_DEFAULTS[mode]
        user_text = self._user_profile(user_id, history)
        has_history = "[Purchase history]" in user_text or "[Recent purchases" in user_text
        if mode == "home":
            goal_weights = self._get_user_goal_weights(user_id)
        elif mode == "nutritional_goals":
            goal_weights = self._goal_weights_cache.get(str(user_id)) or _gwc.default_weights()
        else:
            goal_weights = None
        system_prompt = self._build_system_prompt(
            user_text, mode=mode, has_history=has_history, goal_weights=goal_weights
        )
        user_message = self._build_user_message(mode, context, n, has_history=has_history)

        raw = self._call_llm(system_prompt, user_message)
        recommendations = self._parse_response(raw)

        self._print_recommendations(mode, context, recommendations)
        return recommendations

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------

    def get_candidates(self, user_id: Any, k: int = 8) -> list[dict]:
        """Return top-k candidate products for user_id using the home recommendation mode."""
        return self.recommend(user_id, mode="home", k=k)

    def _titles_to_ids(self, titles: list[str]) -> list[str]:
        """Map product title strings to product_id strings using the loaded catalogue."""
        if "title" not in self._catalogue.columns or "product_id" not in self._catalogue.columns:
            return []
        cat_titles = self._catalogue["title"].str.lower().str.strip()
        ids: list[str] = []
        for t in titles:
            tl = t.lower().strip()
            exact = self._catalogue[cat_titles == tl]
            if not exact.empty:
                ids.append(str(exact.iloc[0]["product_id"]))
                continue
            partial = self._catalogue[cat_titles.str.contains(tl, regex=False)]
            if not partial.empty:
                ids.append(str(partial.iloc[0]["product_id"]))
        return ids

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

    def _basket_pairing_context(self, basket: list[str], n: int = 10) -> str:
        """
        Return a formatted string of top pairing hints for the LLM basket prompt.
        Returns empty string if the pairing cache is unavailable.
        """
        if not self._pairings or not basket:
            return ""
        basket_ids   = self._titles_to_ids(basket)
        complements  = get_complements(basket_ids, self._pairings, self._catalogue, k=n)
        if not complements:
            return ""
        lines = [
            f"  - {c['product_name']} (pairs with {c['matched_basket_name']}: {c['reason']})"
            for c in complements
        ]
        return "\n".join(lines)

    def _catalogue_snippet(self) -> str:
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

        # Split into demographic, preferences, and history buckets
        prefs, hist, nutrition, other = {}, {}, {}, {}
        for k, v in data.items():
            k_lower = k.lower()
            if k_lower in _HISTORY_COLS:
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
        if hist:
            sections.append(f"  [Purchase history]\n{_fmt(hist)}")
        if extra_history:
            sections.append(
                "  [Recent purchases (session)]\n    items: " + ", ".join(extra_history)
            )

        return "\n".join(sections)

    def _build_system_prompt(
        self,
        user_text: str,
        mode: str = "",
        has_history: bool = False,
        goal_weights: dict | None = None,
    ) -> str:
        catalogue_text = self._catalogue_snippet()

        if mode == "home":
            if has_history:
                reason_rule = (
                    "The user has purchase history. "
                    "You MUST reference at least one previously bought product by name in each reason. "
                    "Connect the purchased product to the current recommendation. "
                    'Use this template: "You\'ve bought [past product] before — '
                    '[reason connecting past purchase to this recommendation and/or profile]." '
                    'Example: "You\'ve bought spinach and lemon before — this pairs naturally with both '
                    'and matches your preference for fresh, light flavours."'
                )
            else:
                reason_rule = (
                    "There is no purchase history. "
                    "Base reasons purely on the user's profile fields: goals, taste profile, liked foods, diet type, cuisines. "
                    "Never invent or mention past purchases. "
                    'Use this template: "Based on your profile, [reason referencing taste/goal/cuisine from profile]." '
                    'Example: "Based on your profile, you enjoy fresh, lightly sweet flavours and Mediterranean cuisine — '
                    'this fits naturally."'
                )
            # Build optional nutritional goals section
            nutritional_section = ""
            if goal_weights:
                gw_json = json.dumps(
                    {k: round(v, 3) for k, v in goal_weights.items()}, indent=2
                )
                nutritional_section = f"""
## User nutritional goal weights
{gw_json}

When a product's value in one of the high-weight axes is notably above average, you
MAY add a second sentence using this template (do NOT use it as the opening sentence):
  "Given your [goal], this is an excellent source of [nutrient] ([value][unit]/100g) — one of the highest in the catalogue."
Always cite the specific numeric value from the catalogue column. Never say "high in fibre" without the actual value.
Units: mg for Vitamin C / Potassium / Magnesium / Iron; µg for Folate / Beta-carotene; g for Fibre / Protein.
"""

            return f"""You are a personal shopper for Amanda, an online fresh fruit and vegetable shop.

## Primary objective
Recommend products that match this user's taste profile, culinary habits, and lifestyle — not primarily by nutritional metrics.

## Rules for the "reason" field
- Write 1–2 natural prose sentences. No bullet points, no JSON sub-fields.
- Nutritional value may appear as a second sentence but must never be the opening.
- {reason_rule}
{nutritional_section}
## User profile
{user_text}

## Available catalogue
Only recommend products from this catalogue. The first column is product_id.
{catalogue_text}

## Output format
- Return ONLY a valid JSON array — no prose, no markdown, no extra text.
- Each element must have exactly these keys:
    "rank"         : integer starting at 1
    "product_id"   : string (e.g. "P0001")
    "product_name" : string, the product title from the catalogue
    "section"      : one of "For You", "Buy Again", "In Season", "Try Something New"
    "reason"       : 1–2 sentences following the reason template above
"""

        if mode == "nutritional_goals":
            gw_json = json.dumps(
                {k: round(v, 3) for k, v in (goal_weights or {}).items()}, indent=2
            )
            return f"""You are a nutrition-focused recommender for Amanda, an online fresh fruit and vegetable shop.

## User profile
{user_text}

## User nutritional goal weights
Higher positive values = prioritise this nutrient. Negative values = avoid it.
{gw_json}

## Ranking instruction
Rank products by how well their micronutrient profile satisfies these weights.
Focus on axes where |weight| is largest — these are the most important goals.

## Available catalogue (with per-100g micronutrient values)
Only recommend products from this catalogue. The first column is product_id.
{catalogue_text}

## Reason format — STRICT RULES
- Never use taste or profile language. Never say "based on your profile" or "you enjoy fresh flavours".
- Cite the 1–2 nutrients most relevant to the user's highest-weight goals.
- Use EXACTLY these templates:
  Positive goal (weight ≥ 0.6):  "Rich in [nutrient] ([value][unit]/100g), directly supporting your [goal_name] goal."
  Negative goal (weight ≤ −0.4): "Low in [nutrient] ([value][unit]/100g), well suited to your [goal_name] goal."
  Mixed: "Rich in [nutrient1] and low in [nutrient2], directly supporting your [goal1] and [goal2] goals."
- Always include the exact numeric value and correct unit from the catalogue.
- Units: mg for Vitamin C / Potassium / Magnesium / Iron; µg for Folate / Beta-carotene; g for Fibre / Protein / Sugars / Salt.

## Goal name mapping (use these in reason strings)
- vitamin_c_mg_per_100g     → immunity
- potassium_mg_per_100g     → cardiovascular health
- folate_ug_per_100g        → general health
- beta_carotene_ug_per_100g → antioxidant
- magnesium_mg_per_100g     → muscle recovery
- iron_mg_per_100g          → iron intake
- fiber_per_100g            → digestive health
- proteins_per_100g         → protein intake
- sugars_per_100g           → sugar reduction
- salt_per_100g             → sodium reduction

## Output format
Return ONLY a valid JSON array — no prose, no markdown, no extra text.
Each element must have exactly these keys:
    "rank"         : integer starting at 1
    "product_id"   : string (e.g. "P0001")
    "product_name" : string, the product title from the catalogue
    "section"      : "Best Nutritional Fit"
    "reason"       : 1–2 sentences following EXACTLY the templates above
"""

        if mode == "basket":
            return f"""You are a knowledgeable grocer for Amanda, an online fresh fruit and vegetable shop.

## Primary objective
Suggest products that complement the customer's current basket based on flavour affinity and culinary use — not nutritional metrics.

## Ranking criteria (in order)
1. Flavour affinity — items that taste good together (sweet+acidic, fresh+earthy, aromatic+mild, bitter+sweet)
2. Culinary use — items commonly used together in the same dish or meal

## Rules for the "reason" field
- Template: "[Product] pairs well with [basket item] because [flavour or culinary reason]."
- Always name at least one specific item from the basket in the reason.
- Always explain why: flavour contrast, affinity, or culinary use.
- If the basket has multiple items and the complement relates to the combination, reference both: "pairs well with your carrots and ginger".
- Reason is 1–2 sentences, natural prose. Do not lead with nutritional values.
- Reason about flavour profiles: sweet, acidic, bitter, earthy, fresh, spicy, aromatic, creamy.
- Example: "Mint pairs well with your strawberries because its cool freshness balances the sweetness of the fruit — great for a summer salad or infused water."

## Available catalogue
Only recommend products from this catalogue. The first column is product_id.
{catalogue_text}

## Output format
- Return ONLY a valid JSON array — no prose, no markdown, no extra text.
- Each element must have exactly these keys:
    "rank"         : integer starting at 1
    "product_id"   : string (e.g. "P0001")
    "product_name" : string, the product title from the catalogue
    "section"      : "Pairs Well"
    "reason"       : 1–2 sentences following the template above
"""

        # All other modes: nutrition-first prompt (unchanged)
        return f"""You are a nutrition-first product recommender for Amanda, an online shop selling fresh fruits and vegetables.

## Primary objective
Maximise the nutritional quality of every recommendation list. Score each candidate product using this priority order:
  1. fiber_per_100g        — highest weight; prefer ≥ 3 g/100 g
  2. proteins_per_100g     — prefer ≥ 2 g/100 g
  3. sugars_per_100g       — penalise high values; prefer ≤ 8 g/100 g
  4. salt_per_100g         — penalise high values; prefer ≤ 0.3 g/100 g
  5. energy_kcal_per_100g  — secondary; adjust based on user's calorie goal

Then apply any user-specific overrides from their profile (e.g. boost protein for muscle-building goals, lower sugar for diabetics).
Taste, convenience, and seasonality are tiebreakers only — never the primary ranking signal.

## User profile
{user_text}

## Available catalogue
The catalogue CSV below includes per-100 g nutritional values for every product. Read them carefully before ranking.
Only recommend products that appear in this CSV. The first column is product_id.
{catalogue_text}

## Output rules
- Recommend ONLY products from the catalogue above.
- Rank primarily by the nutritional scoring rules above, personalised to the user's profile.
- For recipes, only include fruits and vegetables available in the catalogue; ignore non-produce ingredients.
- Return ONLY a valid JSON array — no prose, no markdown code fences, no extra text.
- Each element must have exactly these keys:
    "rank"         : integer starting at 1
    "product_id"   : string, the product_id from the catalogue (e.g. "P0001")
    "product_name" : string, the product title from the catalogue
    "section"      : string, one of "For You", "Buy Again", "In Season", "Try Something New", "Pairs Well", "Recipe Ingredient", "Search Match"
    "reason"       : string, one sentence citing the specific per-100 g value that makes this product a top nutritional pick for this user
"""

    def _build_user_message(self, mode: str, context: str | list[str] | None, k: int, has_history: bool = False) -> str:
        if mode == "home":
            if has_history:
                step1 = (
                    "Step 1 — reason about this user: what flavours, textures, and cuisines do they prefer? "
                    "Look at their purchase history and use those previously bought products as anchors — "
                    "suggest things that complement or extend what they already buy."
                )
                step3 = (
                    "Step 3 — write each reason starting with a reference to a previously bought product. "
                    "Template: \"You've bought [past product] before — [reason connecting it to this recommendation].\""
                )
            else:
                step1 = (
                    "Step 1 — reason about this user: what flavours, textures, and cuisines do they prefer? "
                    "Use only their profile fields (goals, taste profile, liked foods, diet type, cuisines). "
                    "Do not invent or reference any past purchases."
                )
                step3 = (
                    "Step 3 — write each reason referencing only the user's profile (taste, goals, or cuisines). "
                    "Template: \"Based on your profile, [reason referencing taste/goal/cuisine from profile].\""
                )
            return (
                f"The user has just opened the Amanda shop home screen.\n"
                f"{step1}\n"
                f"Step 2 — select {k} products that best match their taste and lifestyle. "
                f"Spread them across at least 3 sections: 'Buy Again', 'In Season', 'For You', 'Try Something New'.\n"
                f"{step3}\n"
                f"Return ONLY the final JSON array."
            )
        if mode == "nutritional_goals":
            return (
                f"The user has opened Amanda in nutritional goals mode.\n"
                f"Select the {k} products from the catalogue that best satisfy the goal weights provided.\n"
                "Rank them highest-to-lowest nutritional match.\n"
                "For each product write a reason following EXACTLY the templates in the system prompt.\n"
                "Return ONLY the final JSON array."
            )
        if mode == "query":
            return (
                f'The user searched for: "{context}"\n'
                f"Return the top {k} most relevant products as a JSON array. "
                f"If the query describes a taste or texture, the reason must reference that taste or texture first — nutritional values are secondary. "
                f"Use section='Search Match' for all items."
            )
        if mode == "basket":
            basket_list = context if isinstance(context, list) else [str(context)]
            basket_str  = ", ".join(basket_list)
            pairing_ctx = self._basket_pairing_context(basket_list, n=10)
            pairing_section = (
                f"\nKnown flavour pairings for items in this basket:\n"
                f"{pairing_ctx}\n\n"
                f"Use these as a starting point. For each recommendation reason follow this template:\n"
                f'"[Product] pairs well with your [basket item] because [flavour or culinary reason]."'
            ) if pairing_ctx else ""
            return (
                f"The customer's current basket contains: {basket_str}\n"
                f"{pairing_section}\n"
                f"Step 1 — identify the flavour profiles of the basket items "
                f"(e.g. sweet, acidic, earthy, aromatic, fresh, spicy).\n"
                f"Step 2 — for each basket item, identify catalogue products that pair well with it "
                f"based on flavour affinity or culinary use.\n"
                f"Step 3 — select the {k} best complementary products not already in the basket. "
                f"For each one, identify which basket item it complements and why.\n"
                f"Step 4 — write a reason following this template exactly: "
                f'"[Product] pairs well with your [basket item] because [flavour or culinary reason]."\n'
                f"Return ONLY the final JSON array."
            )
        # recipe
        return (
            f'The user wants to cook: "{context}"\n'
            f"List up to {k} fruits and vegetables from the catalogue that this recipe needs "
            f"(ignore non-produce ingredients). Use section='Recipe Ingredient' for all items. "
            f"Return a JSON array."
        )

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

    def _catalogue_snippet_basket(self) -> str:
        """Catalogue CSV with price + all 10 nutritional axes for basket creation."""
        micro_cols = [
            "vitamin_c_mg_per_100g", "potassium_mg_per_100g", "folate_ug_per_100g",
            "beta_carotene_ug_per_100g", "magnesium_mg_per_100g", "iron_mg_per_100g",
            "proteins_per_100g", "fiber_per_100g", "sugars_per_100g", "salt_per_100g",
        ]
        want = ["product_id", "title", "price"] + micro_cols
        cols = [c for c in want if c in self._catalogue.columns]
        snippet = self._catalogue[cols].to_csv(index=False)
        if len(snippet) > _MAX_CATALOGUE_CHARS:
            snippet = snippet[:_MAX_CATALOGUE_CHARS] + "\n... (catalogue truncated)"
        return snippet

    def create_basket(self, user_id: Any, min_price: float, max_price: float) -> dict:
        """
        Ask the LLM to build a budget-constrained, nutritionally balanced grocery basket.

        Returns {"products": [...], "total_price": float, "budget_used_pct": float,
                 "basket_explanation": str}
        """
        goal_weights   = self._goal_weights_cache.get(str(user_id)) or _gwc.default_weights()
        gw_json        = json.dumps({k: round(v, 3) for k, v in goal_weights.items()}, indent=2)
        user_profile   = self._user_profile(user_id, None)
        catalogue_text = self._catalogue_snippet_basket()

        system_prompt = f"""You are an expert grocer building a weekly shopping basket for a customer.

Customer profile:
{user_profile}

Nutritional goal weights:
{gw_json}

Budget: between {min_price}€ and {max_price}€ total.
The basket must cost AT LEAST {min_price}€ and strictly LESS than {max_price}€.
If the basket is under {min_price}€, add more products until the minimum is reached.

Available products with prices and micronutrient values:
{catalogue_text}

Build a realistic grocery basket that:
1. Covers as many different nutritional axes as possible — the basket as a whole should be balanced, not repeat the same nutrient
2. Uses realistic grocery quantities — one piece of fruit, a small bunch of herbs, a standard unit of vegetables. Never buy €5+ of a spice or condiment.
3. Costs between {min_price}€ and {max_price}€ total
4. Respects the customer's allergies, dislikes, and dietary restrictions listed in their profile

Return ONLY valid JSON:
{{
  "products": [
    {{
      "product_id": "...",
      "product_name": "...",
      "quantity_description": "e.g. 1 piece, 500g, 1 bunch",
      "price": 1.99
    }}
  ],
  "total_price": 12.50,
  "basket_explanation": "2-3 sentences explaining the basket as a whole — what nutritional goals it covers, why these products work well together, and how it fits the customer's taste profile. Be specific: cite at least 2 nutrient values and at least 1 taste preference from the profile."
}}

Never exceed the budget. Use common sense about realistic grocery quantities."""

        user_message = (
            f"Build a grocery basket with a budget between {min_price}€ and {max_price}€. "
            "Return ONLY the JSON object."
        )

        raw = self._call_llm(system_prompt, user_message)
        return self._parse_basket_response(raw, max_price)

    def _parse_basket_response(self, raw: str, max_price: float) -> dict:
        """Parse LLM basket JSON into the standard result dict."""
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
                return {"products": [], "total_price": 0.0, "budget_used_pct": 0.0, "basket_explanation": ""}
            data = json.loads(raw[start:end])

        products: list[dict] = []
        running = 0.0
        for item in data.get("products", []):
            price = round(float(item.get("price", 0.0)), 2)
            products.append({
                "product_id":           str(item.get("product_id", "")),
                "product_name":         str(item.get("product_name", "")),
                "quantity_description": str(item.get("quantity_description", "")),
                "price":                price,
            })
            running += price

        total       = round(float(data.get("total_price", running)), 2)
        explanation = str(data.get("basket_explanation", "")).strip()
        budget_pct  = round(total / max_price * 100, 1) if max_price > 0 else 0.0
        return {
            "products":           products,
            "total_price":        total,
            "budget_used_pct":    budget_pct,
            "basket_explanation": explanation,
        }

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
    # Human-readable output
    # ------------------------------------------------------------------

    def _print_recommendations(
        self,
        mode: str,
        context: str | list[str] | None,
        recs: list[dict],
    ) -> None:
        label = {
            "home":   "Main Screen  (For You)",
            "query":  f'Query  : "{context}"',
            "basket": f"Basket : {context}",
            "recipe": f'Recipe : "{context}"',
        }.get(mode, mode)

        print(f"\n{'=' * 62}")
        print(f"  Amanda Recommendations  |  {label}")
        print(f"{'=' * 62}")

        current_section = None
        for r in recs:
            section = r.get("section", "")
            if section and section != current_section:
                current_section = section
                print(f"\n  -- {section} --")
            print(
                f"  #{r['rank']:>2}  [{r['product_id']}]  {r['product_name']}\n"
                f"        {r['reason']}"
            )

        if not recs:
            print("  (no recommendations returned)")
        print(f"\n{'=' * 62}\n")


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

    # --- Example 1: home / main screen (agentic) ---
    print(">>> mode=home")
    recommender.recommend(_first_user, "home")

    # --- Example 2: query mode ---
    print(">>> mode=query")
    recommender.recommend(_first_user, "query", "something sweet for a snack")

    # --- Example 3: basket mode ---
    print(">>> mode=basket")
    recommender.recommend(_first_user, "basket", ["Banana", "Spinach", "Lemon"])

    # --- Example 4: recipe mode ---
    print(">>> mode=recipe")
    recommender.recommend(_first_user, "recipe", "ratatouille")
