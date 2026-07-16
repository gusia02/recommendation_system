"""
Applies hard constraints and soft dislike flags to a product catalogue for a given user.

Hard constraints remove items from results entirely.
Soft dislikes flag items for score penalisation but keep them in the safe set.

Usage:
    import pandas as pd
    from features.constraint_filter import ConstraintFilter

    cf = ConstraintFilter(
        pd.read_excel("amanda_products_clean.xlsx"),
        pd.read_excel("amanda_users_clean.xlsx"),
    )

    safe, blocked, disliked = cf.filter("user_001")
    cf.check("user_001", verbose=True)
    cf.check_all()
"""

from __future__ import annotations
import re
import pandas as pd


CATEGORY_BLOCKLIST: dict[str, set[str]] = {
    "vegetarien":  {"viandes", "poissons & fruits de mer", "charcuterie"},
    "vegetarian":  {"viandes", "poissons & fruits de mer", "charcuterie"},
    "vegan":       {"viandes", "poissons & fruits de mer", "charcuterie",
                    "produits laitiers", "oeufs", "miel"},
    "pescetarien": {"viandes", "charcuterie"},
    "pescetarian": {"viandes", "charcuterie"},
    "halal":       {"charcuterie", "alcools & vins"},
    "casher":      {"charcuterie", "fruits de mer"},
    "kosher":      {"charcuterie", "fruits de mer"},
}

# Maps strict-exclusion tokens that imply full category blocks
TOKEN_TO_CATEGORY: dict[str, set[str]] = {
    "produits animaux": {"viandes", "poissons & fruits de mer", "charcuterie",
                         "produits laitiers", "oeufs"},
}

_NONE_TOKENS = {"aucune", "aucun", "none", "null", "nan", ""}
_SEP = re.compile(r"[,;]+")

TITLE_DISPLAY_LEN = 50  # chars of product title shown in the audit report


def _parse_set(raw: object) -> set[str]:
    """Parse a comma/semicolon cell into a set of clean tokens."""
    if raw is None or (isinstance(raw, float) and str(raw) == "nan"):
        return set()
    s = str(raw).strip().lower()
    if s in _NONE_TOKENS:
        return set()
    parts = _SEP.split(s)
    return {p.strip() for p in parts if p.strip() and p.strip() not in _NONE_TOKENS}


def _item_search_text(row: pd.Series) -> str:
    """Concatenate allergens + title + tags for dislike matching."""
    return " ".join([
        str(row.get("allergens", "")),
        str(row.get("title",     "")),
        str(row.get("tags",      "")),
    ]).lower()


def _token_match(token: str, text: str) -> bool:
    """Whole-word match: 'melon' hits 'melon jaune' but not 'citronmelon'."""
    return bool(re.search(r"\b" + re.escape(token) + r"\b", text))


def _blocked_categories(diet_type: str, religious: str) -> set[str]:
    """Return union of blocked categories for a user's diet + religion."""
    blocked: set[str] = set()
    for key in [diet_type.strip(), religious.strip()]:
        blocked |= CATEGORY_BLOCKLIST.get(key, set())
    return blocked


class ConstraintFilter:

    def __init__(self, products_df: pd.DataFrame, users_df: pd.DataFrame):
        self.products = products_df.copy()
        self.users    = users_df.set_index("user_id")

    def filter(
        self, user_id: str
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Apply all constraints for one user.

        Returns
        -------
        safe     : products the user can receive
        blocked  : products removed by hard constraints, with 'block_reason'
        disliked : products flagged as disliked (not removed), with 'dislike_reason'
        """
        user = self._get_user(user_id)
        allergen_set = _parse_set(user.get("allergies")) | _parse_set(user.get("intolerances"))
        strict_set   = _parse_set(user.get("strict_exclusions"))
        dislike_set  = _parse_set(user.get("disliked_foods"))
        diet_type    = str(user.get("diet_type", "")).strip().lower()
        religious    = str(user.get("religious_constraints", "")).strip().lower()
        cat_blocked  = _blocked_categories(diet_type, religious)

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

    def check(self, user_id: str, verbose: bool = True) -> dict:
        """
        Human-readable audit for one user.
        Returns a dict with counts and details; prints a report if verbose=True.
        """
        user = self._get_user(user_id)
        safe, blocked, disliked = self.filter(user_id)

        result = {
            "user_id":        user_id,
            "name":           f"{user.get('first_name', '')} {user.get('last_name', '')}",
            "diet":           user.get("diet_type", ""),
            "total":          len(self.products),
            "safe":           len(safe),
            "blocked":        len(blocked),
            "disliked":       len(disliked),
            "blocked_items":  blocked[["title", "block_reason"]].to_dict("records") if len(blocked) else [],
            "disliked_items": disliked[["title", "dislike_reason"]].to_dict("records") if len(disliked) else [],
        }

        if verbose:
            print(f"\n{'─'*60}")
            print(f"  {user_id} — {result['name']}")
            print(f"  diet: {result['diet']}"
                  f" | allergies: {user.get('allergies', 'aucune')}"
                  f" | intolerances: {user.get('intolerances', 'aucune')}")
            print(f"  strict exclusions: {user.get('strict_exclusions', 'aucune')}")
            print(f"  dislikes: {user.get('disliked_foods', 'aucune')}")
            print(f"  {'─'*56}")
            print(f"  total products : {result['total']}")
            print(f"  ✓ safe         : {result['safe']}")
            print(f"  ✗ blocked      : {result['blocked']}")
            print(f"  ~ disliked     : {result['disliked']}  (in safe, penalised)")

            if result["blocked_items"]:
                print(f"\n  BLOCKED:")
                for item in result["blocked_items"]:
                    print(f"    ✗ {item['title'][:TITLE_DISPLAY_LEN]:<{TITLE_DISPLAY_LEN}}  [{item['block_reason']}]")

            if result["disliked_items"]:
                print(f"\n  DISLIKED (still in safe, score penalised):")
                for item in result["disliked_items"]:
                    print(f"    ~ {item['title'][:TITLE_DISPLAY_LEN]:<{TITLE_DISPLAY_LEN}}  [{item['dislike_reason']}]")

        return result

    def check_all(self, verbose: bool = True) -> pd.DataFrame:
        """Run check() for every user and return a summary DataFrame."""
        rows = [
            {k: self.check(uid, verbose=verbose)[k]
             for k in ("user_id", "name", "diet", "safe", "blocked", "disliked")}
            for uid in self.users.index
        ]
        summary = pd.DataFrame(rows)
        if verbose:
            print(f"\n{'═'*60}")
            print("SUMMARY")
            print(summary.to_string(index=False))
        return summary

    def _get_user(self, user_id: str) -> pd.Series:
        if user_id not in self.users.index:
            raise KeyError(f"User '{user_id}' not found.")
        return self.users.loc[user_id]

    def _hard_reason(
        self,
        item: pd.Series,
        allergen_set: set[str],
        strict_set: set[str],
        cat_blocked: set[str],
    ) -> str:
        """Returns a block reason string, or empty string if the item is safe."""
        item_allergens = str(item.get("allergens", "")).lower()
        item_type      = str(item.get("type", "")).lower()

        for token in allergen_set:
            if _token_match(token, item_allergens):
                return f"allergen: {token}"

        if item_type in cat_blocked:
            return f"blocked category: {item_type}"

        for token in strict_set:
            if token in TOKEN_TO_CATEGORY:
                if item_type in TOKEN_TO_CATEGORY[token]:
                    return f"strict exclusion (category): {token}"
            if _token_match(token, item_allergens):
                return f"strict exclusion: {token}"

        return ""

    def _dislike_reason(self, item: pd.Series, dislike_set: set[str]) -> str:
        """Returns matched dislike tokens as a string, or empty string if none."""
        search_text = _item_search_text(item)
        matched = [t for t in dislike_set if _token_match(t, search_text)]
        return ", ".join(matched) if matched else ""


if __name__ == "__main__":
    import sys
    from pathlib import Path

    ROOT = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(ROOT))

    products = pd.read_excel(ROOT / "data" / "clean" / "amanda_products_clean.xlsx")
    users    = pd.read_excel(ROOT / "data" / "clean" / "amanda_users_clean.xlsx")

    ConstraintFilter(products, users).check_all(verbose=True)
