"""Critic agent: independently verifies the Recommender's output before the user sees it.

It does NOT trust the Recommender. It re-derives the safe pool from the raw
context and checks that every pick is (1) a real catalog dish, (2) inside that
pool, (3) not making false claims in its explanation, and (4) well-formed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Sequence

from ..filters import eligible_dishes, violations
from ..schemas import Dish, UserContext, Weather

_CLAIMS = [
    (r"\bvegan\b", lambda d: d.diet == "vegan", "vegan"),
    (r"(?<!non[- ])\bvegetarian\b", lambda d: d.diet in ("vegan", "vegetarian"), "vegetarian"),
    (r"\bgluten[- ]free\b", lambda d: "gluten" not in d.allergens, "gluten-free"),
    (r"\b(dairy|lactose)[- ]free\b", lambda d: "dairy" not in d.allergens, "dairy-free"),
    (r"\b(peanut|nut)[- ]free", lambda d: not ({"peanut", "tree_nut"} & set(d.allergens)), "nut-free"),
    (r"\begg[- ]free\b", lambda d: "egg" not in d.allergens, "egg-free"),
    *[(rf"\b{label}[- ]free\b", lambda d, a=allergen: a not in d.allergens, f"{label}-free")
      for label, allergen in (("soy", "soy"), ("sesame", "sesame"), ("fish", "fish"),
                              ("shellfish", "shellfish"))],
    (r"\ballergen[- ]free\b", lambda d: not d.allergens, "allergen-free"),
]


@dataclass
class Verdict:
    ok: bool
    issues: List[Dict[str, str]] = field(default_factory=list)
    flagged_ids: List[str] = field(default_factory=list)
    pool_size: int = 0
    action: str = "approve"  # approve | revise | fallback


def check_claims(reason: str, dish: Dish) -> List[str]:
    low = (reason or "").lower()
    return [label for pat, ok, label in _CLAIMS if re.search(pat, low) and not ok(dish)]


def review(
    candidates: Sequence[Dict[str, Any]], catalog: Dict[str, Dish], ctx: UserContext,
    weather: Optional[Weather], ratings: Optional[Dict[str, int]] = None,
) -> Verdict:
    pool = eligible_dishes(catalog, ctx, weather, ratings)
    pool_ids = {d.id for d in pool}
    issues: List[Dict[str, str]] = []
    flagged: List[str] = []

    def flag(dish_id: str, code: str, detail: str) -> None:
        issues.append({"dish_id": dish_id, "code": code, "detail": detail})
        if dish_id not in flagged:
            flagged.append(dish_id)

    seen = set()
    for index, c in enumerate(candidates):
        if not isinstance(c, Mapping):
            flag(f"item:{index}", "malformed_candidate", "pick must be an object")
            continue
        did = c.get("id")
        if not isinstance(did, str) or not did.strip():
            flag(f"item:{index}", "invalid_id", "dish id must be a non-empty string")
            continue
        reason = c.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            flag(did, "invalid_reason", "explanation must be a non-empty string")
            reason = ""
        if did in seen:
            flag(did, "duplicate", "dish listed twice")
            continue
        seen.add(did)
        dish = catalog.get(did)
        if dish is None:
            flag(str(did), "unknown_dish", "not in the catalog (hallucinated)")
            continue
        if did not in pool_ids:
            vs = violations(dish, ctx, ratings)
            if vs:
                for v in vs:
                    flag(did, v.code, f"{dish.name} {v.detail}")
            else:
                flag(did, "weather_mismatch", f"{dish.name} clashes with the current weather")
            continue
        for label in check_claims(reason, dish):
            flag(did, "false_claim", f"explanation says {label} but {dish.name} is not")
    if len(candidates) > 3:
        issues.append({"dish_id": "-", "code": "too_many", "detail": "more than 3 picks"})
    if not candidates and pool:
        issues.append({"dish_id": "-", "code": "empty_but_options_exist",
                       "detail": f"{len(pool)} safe dishes exist but none were picked"})
    ok = not issues
    return Verdict(ok=ok, issues=issues, flagged_ids=flagged, pool_size=len(pool),
                   action="approve" if ok else "revise")
