"""
LLM-powered expansion of hard constraints, run once offline per user.

Solves what ConstraintFilter misses:
  - Ambiguous free-text: "je ne mange pas de viande rouge" → blocks beef/lamb
    but not chicken — regex cannot distinguish.
  - Medical implications: "diabète" logically implies blocking alcohol and
    ultra-processed categories.
  - Cultural/personal restrictions in natural language not covered by
    CATEGORY_BLOCKLIST.

How it works:
  1. Relevant free-text fields are packed into a prompt per user.
  2. The LLM returns extra blocked categories, allergen tokens, and strict
     keyword tokens on top of what the static rules catch.
  3. Results are cached to data/processed/expanded_constraints.json and never
     re-called unless the user base changes.
  4. ExpandedConstraintFilter subclasses ConstraintFilter and merges these
     extras at filter time with no changes to the base class.

Offline run (once, or when users change):
    cd Phase1
    python constraint_expander.py

In pipeline:
    from Phase1.constraint_expander import load_expanded_constraints, ExpandedConstraintFilter
    expanded = load_expanded_constraints("data/processed/expanded_constraints.json")
    cf = ExpandedConstraintFilter(products_df, users_df, expanded)
    safe, blocked, disliked = cf.filter("user_001")
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from Phase1.constraints.filter import (
    ConstraintFilter,
    _parse_set,
    _blocked_categories,
    _item_search_text,
    _token_match,
)


_PRODUCT_CATEGORIES = [
    "viandes",
    "poissons & fruits de mer",
    "charcuterie",
    "produits laitiers",
    "oeufs",
    "miel",
    "alcools & vins",
    "fruits de mer",
]

_EXPANSION_PROMPT = """\
You are a food safety analyst for a personalised grocery recommendation system.

Your task: given a user profile, identify ADDITIONAL hard constraints — product \
categories or ingredients this user must NEVER receive.

Focus only on what static rules miss:
  • Ambiguous free-text restrictions (e.g. "je ne mange pas de viande rouge" \
→ blocks beef/lamb but NOT chicken or fish)
  • Medical conditions that imply dietary blocks (e.g. liver disease → no \
alcohol; severe diabetes → block alcools & vins)
  • Cultural or personal restrictions expressed in natural language that do not \
map to an explicit diet_type or religious_constraints field

Do NOT repeat what the static rules already cover:
  • Allergens already listed in the allergies / intolerances fields
  • Category blocks already implied by diet_type (vegan, vegetarien, halal, etc.)
  • Tokens already present in strict_exclusions

Available product categories you may block (use exact strings only):
  {categories}

Return ONLY valid JSON. No explanation outside the JSON. Format:
{{
  "extra_blocked_categories": ["..."],   // exact strings from the list above
  "extra_allergen_tokens":    ["..."],   // matched against product allergen field
  "extra_strict_tokens":      ["..."],   // matched against product name/tags/allergens
  "reasoning":                "..."      // one sentence explaining what was inferred
}}

Return empty lists if nothing new is inferred. Never invent constraints not \
supported by the profile text.

User profile:
{profile}
"""

_EMPTY_EXPANSION = {
    "extra_blocked_categories": [],
    "extra_allergen_tokens":    [],
    "extra_strict_tokens":      [],
    "reasoning":                "no additional constraints inferred",
}


def _build_profile_text(row: pd.Series) -> str:
    """Pack relevant user fields into a compact text for the LLM prompt."""
    fields = [
        ("diet_type",             "Régime alimentaire"),
        ("religious_constraints", "Contraintes religieuses"),
        ("medical_conditions",    "Conditions médicales"),
        ("dietary_precautions",   "Précautions alimentaires"),
        ("allergies",             "Allergies"),
        ("intolerances",          "Intolérances"),
        ("strict_exclusions",     "Exclusions strictes"),
        ("disliked_foods",        "Aliments non souhaités"),
        ("main_goal",             "Objectif principal"),
        ("motivation",            "Motivation"),
    ]
    skip = {"nan", "aucune", "aucun", "none", "null", ""}
    parts = [
        f"{label}: {str(row.get(field, '')).strip()}"
        for field, label in fields
        if str(row.get(field, "")).strip().lower() not in skip
    ]
    return "\n".join(parts) if parts else "No specific constraints provided."


def expand_user_constraints(
    user_row: pd.Series,
    client,
    model: str = "llama-3.3-70b-versatile",
    max_retries: int = 3,
) -> dict:
    """
    Call the LLM to infer constraints not caught by static rules.

    Args:
        user_row:    one row from the users DataFrame
        client:      openai.OpenAI() instance (Groq, Mistral, Ollama, etc.)
        model:       model name for the chosen provider
        max_retries: retry on transient errors

    Returns:
        dict with keys: extra_blocked_categories, extra_allergen_tokens,
        extra_strict_tokens, reasoning
    """
    prompt = _EXPANSION_PROMPT.format(
        categories="\n  ".join(_PRODUCT_CATEGORIES),
        profile=_build_profile_text(user_row),
    )

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                max_tokens=400,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.choices[0].message.content.strip()

            # Strip markdown code fences if the model wraps output
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]

            parsed = json.loads(raw)

            valid_cats = set(_PRODUCT_CATEGORIES)
            parsed["extra_blocked_categories"] = [
                c for c in parsed.get("extra_blocked_categories", [])
                if c in valid_cats
            ]
            parsed["extra_allergen_tokens"] = [
                t.lower().strip() for t in parsed.get("extra_allergen_tokens", []) if t.strip()
            ]
            parsed["extra_strict_tokens"] = [
                t.lower().strip() for t in parsed.get("extra_strict_tokens", []) if t.strip()
            ]
            parsed.setdefault("reasoning", "")
            return parsed

        except (json.JSONDecodeError, KeyError) as e:
            print(f"    Parse error on attempt {attempt + 1}: {e}")
            if attempt == max_retries - 1:
                return _EMPTY_EXPANSION.copy()
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"    API error, retrying in {wait}s: {e}")
                time.sleep(wait)
            else:
                print(f"    Failed after {max_retries} attempts: {e}")
                return _EMPTY_EXPANSION.copy()

    return _EMPTY_EXPANSION.copy()


def expand_all_users(
    users_df: pd.DataFrame,
    client,
    cache_path: str = "data/processed/expanded_constraints.json",
    model: str = "llama-3.3-70b-versatile",
    force: bool = False,
) -> dict[str, dict]:
    """
    Expand constraints for all users and persist to cache.
    Incremental: users already in the cache are skipped unless force=True.

    Returns {user_id: expanded_constraint_dict}.
    """
    cache_file = Path(cache_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, dict] = {}
    if cache_file.exists() and not force:
        with open(cache_file, encoding="utf-8") as f:
            existing = json.load(f)
        print(f"  Loaded {len(existing)} cached expansions from {cache_path}")

    results = dict(existing)
    to_process = [
        row for _, row in users_df.iterrows()
        if force or str(row.get("user_id", "")) not in existing
    ]

    if not to_process:
        print("  All users already cached — nothing to do.")
        return results

    print(f"  Expanding constraints for {len(to_process)} users...")
    for i, row in enumerate(to_process):
        user_id = str(row.get("user_id", f"user_{i}"))
        print(f"  [{i+1}/{len(to_process)}] {user_id}...", end=" ", flush=True)
        expansion = expand_user_constraints(row, client, model=model)
        results[user_id] = expansion
        added = (
            len(expansion["extra_blocked_categories"])
            + len(expansion["extra_allergen_tokens"])
            + len(expansion["extra_strict_tokens"])
        )
        print(f"+{added} constraints — {expansion['reasoning'][:60]}")

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n  Saved → {cache_path}")

    return results


def load_expanded_constraints(
    cache_path: str = "../data/processed/expanded_constraints.json",
) -> dict[str, dict]:
    """
    Load cached expansions from disk.
    Run expand_all_users() first if the file doesn't exist.
    """
    p = Path(cache_path)
    if not p.exists():
        raise FileNotFoundError(
            f"No cached expansions at {cache_path}.\n"
            "Run: python Phase1/constraint_expander.py"
        )
    with open(p, encoding="utf-8") as f:
        return json.load(f)


class ExpandedConstraintFilter(ConstraintFilter):
    """
    Drop-in replacement for ConstraintFilter with LLM-expanded constraints.

    Adds extra blocked categories, allergen tokens, and strict tokens on top of
    what the static rules produce. Everything else is inherited unchanged.
    """

    def __init__(
        self,
        products_df: pd.DataFrame,
        users_df: pd.DataFrame,
        expanded_constraints: dict[str, dict],
    ):
        super().__init__(products_df, users_df)
        self._expanded = expanded_constraints

    def filter(
        self, user_id: str
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Same contract as ConstraintFilter.filter() but with LLM extras merged in."""
        user = self._get_user(user_id)

        allergen_set = _parse_set(user.get("allergies")) | _parse_set(user.get("intolerances"))
        strict_set   = _parse_set(user.get("strict_exclusions"))
        dislike_set  = _parse_set(user.get("disliked_foods"))
        diet_type    = str(user.get("diet_type", "")).strip().lower()
        religious    = str(user.get("religious_constraints", "")).strip().lower()
        cat_blocked  = _blocked_categories(diet_type, religious)

        extra = self._expanded.get(user_id, {})
        cat_blocked  |= set(extra.get("extra_blocked_categories", []))
        allergen_set |= set(extra.get("extra_allergen_tokens", []))
        strict_set   |= set(extra.get("extra_strict_tokens", []))

        blocked_rows, disliked_rows, safe_rows = [], [], []

        for _, item in self.products.iterrows():
            reason = self._hard_reason(item, allergen_set, strict_set, cat_blocked)
            if reason:
                blocked_rows.append({**item.to_dict(), "block_reason": reason})
                continue

            dislike_reason = self._dislike_reason(item, dislike_set)
            if dislike_reason:
                disliked_rows.append({**item.to_dict(), "dislike_reason": dislike_reason})

            safe_rows.append(item.to_dict())

        safe     = pd.DataFrame(safe_rows)     if safe_rows     else pd.DataFrame()
        blocked  = pd.DataFrame(blocked_rows)  if blocked_rows  else pd.DataFrame()
        disliked = pd.DataFrame(disliked_rows) if disliked_rows else pd.DataFrame()

        return safe, blocked, disliked

    def expansion_summary(self, user_id: str) -> None:
        """Print what the LLM added on top of static rules for one user."""
        extra = self._expanded.get(user_id)
        if not extra:
            print(f"  {user_id}: no expanded constraints (not in cache)")
            return
        print(f"\n  {user_id} — LLM expansion")
        print(f"    reasoning       : {extra.get('reasoning', '')}")
        print(f"    extra categories: {extra.get('extra_blocked_categories', [])}")
        print(f"    extra allergens : {extra.get('extra_allergen_tokens', [])}")
        print(f"    extra strict    : {extra.get('extra_strict_tokens', [])}")


# Run via Phase1/build/03_expand.py
