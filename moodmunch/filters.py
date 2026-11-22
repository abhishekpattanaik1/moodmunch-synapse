"""Deterministic constraint engine.

Allergies, diet, budget and the other hard constraints are enforced HERE, in
code, never left to an LLM. Both the Recommender (to build its candidate pool)
and the Critic (to independently verify the final picks) call the same
functions, so "safe" has exactly one definition.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .schemas import DIET_RANK, Dish, UserContext, Weather

KNOWN_ALLERGENS = {"peanut", "tree_nut", "dairy", "gluten", "soy", "egg", "shellfish", "fish", "sesame"}

# ---- violations ------------------------------------------------------------------
@dataclass
class Violation:
    code: str  # allergen | diet | budget | spice | cuisine | dislike | rejected | low_rating
    detail: str


def _haystack(d: Dish) -> str:
    return " ".join([d.name, d.cuisine, " ".join(d.ingredients), " ".join(d.tags)]).lower()


def _singular(word: str) -> str:
    w = word.lower().strip()
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def cuisine_labels(dish: Dish) -> List[str]:
    """A dish's cuisine plus broader families it belongs to ('Indian' also covers South Indian / Street Food)."""
    extra = ["Indian"] if dish.cuisine in ("South Indian", "Street Food") else []
    return [c.lower() for c in [dish.cuisine] + extra]


def violations(dish: Dish, ctx: UserContext, ratings: Optional[Dict[str, int]] = None) -> List[Violation]:
    """All HARD constraint violations of `dish` under `ctx` (empty list = safe)."""
    out: List[Violation] = []
    hay = _haystack(dish)
    if ctx.requested_diet == "non_veg" and dish.diet != "non_veg":
        out.append(Violation("requested_diet", "is not the non-vegetarian meal requested"))
    elif ctx.requested_diet and DIET_RANK.get(dish.diet, 3) > DIET_RANK.get(ctx.requested_diet, 3):
        out.append(Violation("requested_diet", "does not match the requested dietary choice"))
    if ctx.item_type and dish.item_type != ctx.item_type:
        out.append(Violation("item_type", f"is {dish.item_type}, but you requested {ctx.item_type}"))
    if ctx.serving_temperature and f"{ctx.serving_temperature}_served" not in dish.tags:
        out.append(Violation("serving_temperature", f"is not served {ctx.serving_temperature} as requested"))
    for a in ctx.allergies:
        if a in KNOWN_ALLERGENS:
            if a in dish.allergens:
                out.append(Violation("allergen", f"contains {a.replace('_', ' ')} (listed as an allergy)"))
        elif _singular(a) in hay:
            out.append(Violation("allergen", f"may contain {a} (listed as an allergy)"))
    if ctx.diet and DIET_RANK.get(dish.diet, 3) > DIET_RANK.get(ctx.diet, 3):
        out.append(Violation("diet", f"is {dish.diet.replace('_', '-')}, but diet is {ctx.diet.replace('_', '-')}"))
    if ctx.budget is not None and dish.price > ctx.budget:
        out.append(Violation("budget", f"costs ₹{dish.price}, above the ₹{ctx.budget} budget"))
    if ctx.max_spice is not None and dish.spice > ctx.max_spice:
        out.append(Violation("spice", "is spicier than requested"))
    if ctx.cuisines and not set(cuisine_labels(dish)) & {c.lower() for c in ctx.cuisines}:
        out.append(Violation("cuisine", f"is {dish.cuisine}, not one of the requested cuisines"))
    for dl in ctx.dislikes:
        if _singular(dl) in hay:
            out.append(Violation("dislike", f"includes '{dl}' which you dislike"))
    if dish.id in ctx.excluded_ids:
        out.append(Violation("rejected", "was already rejected in this chat"))
    if ratings and ratings.get(dish.id, 5) <= 2:
        out.append(Violation("low_rating", "you rated it poorly before"))
    return out


def is_safe(dish: Dish, ctx: UserContext, ratings: Optional[Dict[str, int]] = None) -> bool:
    return not violations(dish, ctx, ratings)


# ---- weather suitability ---------------------------------------------------------
def weather_misfit(dish: Dish, weather: Optional[Weather], needs: Sequence[str]) -> bool:
    """True if the dish clearly clashes with the current weather (e.g. hot stew in a heat wave)."""
    if weather is None or not weather.known:
        return False
    tags = set(dish.tags)
    if weather.bucket == "hot" and "hot_served" in tags and "hot" not in dish.weather_fit:
        return "hot_served" not in needs
    if weather.bucket == "cold" and "cold_served" in tags:
        return "cold_served" not in needs
    return False


def eligible_dishes(
    catalog: Dict[str, Dish],
    ctx: UserContext,
    weather: Optional[Weather] = None,
    ratings: Optional[Dict[str, int]] = None,
) -> List[Dish]:
    """Dishes that satisfy every hard constraint, preferring weather-appropriate ones."""
    safe = [d for d in catalog.values() if is_safe(d, ctx, ratings)]
    fitting = [d for d in safe if not weather_misfit(d, weather, ctx.needs)]
    # If weather would leave fewer than 3 options we keep misfits (they're ranked last).
    return fitting if len(fitting) >= 3 else safe


# ---- ranking ---------------------------------------------------------------------
# The ranker is linear: score = RANK_WEIGHTS · dish_features(...). The default weights are
# hand-set priors; keeping features and weights separate lets a learner (learning-to-rank
# or a contextual bandit trained on the experience log) replace the weights without
# touching the safety filters above.
RANK_FEATURES = ("weather_fit", "rain_fit", "weather_misfit", "need_matches", "want_matches",
                 "favorite", "liked")
RANK_WEIGHTS: Dict[str, float] = {"weather_fit": 3.0, "rain_fit": 2.0, "weather_misfit": -5.0,
                                  "need_matches": 2.0, "want_matches": 4.0, "favorite": 1.5, "liked": 1.0}


def dish_features(
    dish: Dish,
    ctx: UserContext,
    weather: Optional[Weather],
    favorites: Iterable[str] = (),
    ratings: Optional[Dict[str, int]] = None,
) -> Dict[str, float]:
    known = weather is not None and weather.known
    hay = _haystack(dish)
    return {
        "weather_fit": float(known and weather.bucket in dish.weather_fit),
        "rain_fit": float(known and weather.rainy and "rainy" in dish.weather_fit),
        "weather_misfit": float(known and weather_misfit(dish, weather, ctx.needs)),
        "need_matches": float(sum(1 for n in ctx.needs
                                  if n in dish.tags or (n == "cold_served" and "cooling" in dish.tags))),
        "want_matches": float(sum(1 for w in ctx.wants if _singular(w) in hay)),
        "favorite": float(dish.id in set(favorites)),
        "liked": float(bool(ratings) and ratings.get(dish.id, 0) >= 4),
    }


def score_dish(
    dish: Dish,
    ctx: UserContext,
    weather: Optional[Weather],
    favorites: Iterable[str] = (),
    ratings: Optional[Dict[str, int]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    w = weights or RANK_WEIGHTS
    feats = dish_features(dish, ctx, weather, favorites, ratings)
    return sum(w.get(k, 0.0) * v for k, v in feats.items())


def rank(
    pool: List[Dish],
    ctx: UserContext,
    weather: Optional[Weather],
    favorites: Iterable[str] = (),
    ratings: Optional[Dict[str, int]] = None,
) -> List[Tuple[Dish, float]]:
    favs = set(favorites)
    scored = [(d, score_dish(d, ctx, weather, favs, ratings)) for d in pool]
    scored.sort(key=lambda t: (-t[1], t[0].price, t[0].name))  # deterministic tie-break
    return scored


# ---- explaining empty results ---------------------------------------------------------
RELAXABLE = ("budget", "max_spice", "cuisines", "dislikes", "excluded_ids")


def relaxation_hints(
    catalog: Dict[str, Dish], ctx: UserContext, weather: Optional[Weather],
    ratings: Optional[Dict[str, int]] = None,
) -> List[str]:
    """Which *relaxable* constraint would unblock results. Allergies and diet are never suggested."""
    hints: List[str] = []
    if eligible_dishes(catalog, ctx, weather, ratings):
        return hints
    for f in RELAXABLE:
        val = getattr(ctx, f)
        if val in (None, []):
            continue
        relaxed = ctx.copy()
        setattr(relaxed, f, None if f in ("budget", "max_spice") else [])
        pool = eligible_dishes(catalog, relaxed, weather, ratings)
        if not pool:
            continue
        if f == "budget":
            cheapest = min(d.price for d in pool)
            hints.append(f"your ₹{ctx.budget} budget (the cheapest matching dish is ₹{cheapest})")
        elif f == "max_spice":
            hints.append("the spice limit")
        elif f == "cuisines":
            hints.append(f"the cuisine filter ({', '.join(ctx.cuisines)})")
        elif f == "dislikes":
            hints.append(f"your dislikes ({', '.join(ctx.dislikes)})")
        else:
            hints.append("the dishes you rejected earlier")
    return hints
