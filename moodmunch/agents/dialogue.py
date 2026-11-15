"""LLM-only Dialogue: understands user prompts and validates structured results.

No regex parser, keyword interpretation, or automatic offline fallback.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

from ..llm import LLMClient, LLMError
from ..schemas import Dish, Parsed, Session, Update

logger = logging.getLogger(__name__)

INTENTS = {
    "greet", "thanks", "recommend", "more", "update_context", "reset", "select_dish", "confirm",
    "decline", "favorite", "feedback", "show_favorites", "show_history", "weather_query", "other",
}
FIELDS = {"city", "diet", "allergies", "dislikes", "budget", "max_spice", "cuisines", "needs",
          "address", "payment"}
NEED_TAGS = ["hot_served", "cold_served", "light", "healthy", "comfort", "spicy", "filling", "sweet",
             "soup", "snack", "quick", "protein"]
CUISINES = {"chinese": "Chinese", "italian": "Italian", "indian": "Indian", "continental": "Continental",
            "desi": "Indian", "thai": "Thai", "japanese": "Japanese", "mexican": "Mexican",
            "mediterranean": "Mediterranean", "south indian": "South Indian", "street food": "Street Food",
            "dessert": "Dessert", "desserts": "Dessert", "beverage": "Beverage", "beverages": "Beverage"}

_SYSTEM = f"""You are the Dialogue agent of MoodMunch, a food recommendation assistant.
Read the user's latest message and return ONLY a JSON object:
{{"intent": one of {sorted(INTENTS)},
 "updates": [{{"field": one of {sorted(FIELDS)}, "op": "set"|"add"|"remove"|"clear", "value": ..., "scope": "saved"|"session"}}],
 "dish_ref": exact catalog dish ID or null, // resolve names and ordinals using the catalog and shown order
 "dish_refs": list of exact catalog dish IDs for multi-dish selection (use [] when none; never include null entries),
 "rating": integer 1-5 or null}}
Rules:
- "select_dish": user asks to order or choose a dish (for example "order the second one"). Use exactly select_dish, never order.
- "recommend": user wants meal suggestions. "update_context": only changes constraints. "more": wants different options.
- Allergies/diet/dislikes stated as lasting facts -> scope "saved". Words like "today", "for now", "this time" -> "session".
- budget/cuisines/needs/max_spice are session scope. budget is an integer in rupees; max_spice is 0-3.
- diet values: vegan | vegetarian | eggetarian | non_veg. allergies are single words like peanut, dairy, gluten, shellfish.
- needs values from: {NEED_TAGS}. hot_served = wants a hot dish, cold_served = wants a cold/cooling dish.
- cuisines are capitalised names such as Chinese, Italian, Indian.
- Normalize allergies to peanut, tree_nut, dairy, gluten, soy, egg, shellfish, fish, sesame; preserve other ingredient allergies as lowercase names.
- Understand the user's intended action and selection semantically from their current message and conversation. Do not require prescribed wording, commands, keywords, or exact example sentences.
- For a purchase selection, resolve the intended set of dishes: a single item, multiple named or position-referenced items, a subset with exclusions, or the complete latest recommendation set. Represent the resulting set as dish_refs using exact catalog IDs, one of each. A collective reference refers to the relevant conversation selection, never the entire catalog.
- For a revision to a pending selection, use the supplied pending items and return select_dish with the complete revised dish_refs. Preserve items not removed by the user. Keep recommendations, selection, and final confirmation distinct.
- Use negation, conditions, corrections, and pronoun references to determine what the user actually wants. Ask for clarification by leaving references empty only when the intended items cannot be resolved from context. Selecting or revising dishes must lead to a new confirmation, not placement.
- Resolve dish references to exact IDs from the supplied catalog. For "the second one", use the second shown ID. If ambiguous, return null instead of guessing.
- Interpret natural language, typos, corrections, and follow-ups from meaning, not keywords.
- Vegetarian (including "vegeterian" or "veg food") excludes eggs, meat and fish. Egg complaints or negations NEVER permit eggs. Only explicit egg permission means eggetarian.
- A request for non-veg changes diet to non_veg. If the user specifically requests non-veg dishes, set wants to ["non_veg"]. When switching back to vegetarian/vegan or no restriction, clear previous non_veg wants.
- Include ALL changes even for "more" requests, such as "show more vegetarian food under 200".
- Confirm only when there is a pending order and the message clearly approves it without changes or conditions. "Yes but make it spicier" is NOT confirmation. Reset and cancellation are also understood by you.
- Never invent updates the user did not state. Preserve existing allergies unless explicitly changed.
"""


def _validate_llm(d: Dict) -> Parsed:
    intent = d.get("intent") if d.get("intent") in INTENTS else "other"
    ups: List[Update] = []
    for u in d.get("updates") or []:
        if not isinstance(u, dict) or u.get("field") not in FIELDS or u.get("op") not in ("set", "add", "remove", "clear"):
            continue
        f, op, val = u["field"], u["op"], u.get("value")
        scope = u.get("scope") if u.get("scope") in ("saved", "session") else "session"
        if f == "budget" and op == "set":
            try:
                val = int(float(str(val).replace("₹", "").replace(",", "")))
            except ValueError:
                continue
        elif f == "max_spice" and op == "set":
            try:
                val = max(0, min(3, int(val)))
            except (TypeError, ValueError):
                continue
        elif f == "diet" and op == "set":
            if val not in ("vegan", "vegetarian", "eggetarian", "non_veg"):
                continue
        elif f == "needs" and op == "set":
            val = [v for v in (val if isinstance(val, list) else [val]) if v in NEED_TAGS]
            if not val:
                continue
        elif f == "cuisines" and op == "set":
            val = [CUISINES.get(str(v).lower(), str(v).title()) for v in (val if isinstance(val, list) else [val])]
        elif f == "allergies" and op in ("add", "remove"):
            vals = [val] if not isinstance(val, list) else val
            for v in vals:
                canon = str(v).strip().lower().replace(" ", "_")
                canon = {"peanuts": "peanut", "tree_nuts": "tree_nut", "eggs": "egg"}.get(canon, canon)
                ups.append(Update(f, op, canon, "saved" if op == "add" else scope))
            continue
        elif f in ("dislikes",) and op in ("add", "remove"):
            vals = [val] if not isinstance(val, list) else val
            for v in vals:
                ups.append(Update(f, op, str(v).lower().strip(), scope))
            continue
        ups.append(Update(f, op, val, scope))
    rating = d.get("rating")
    rating = max(1, min(5, int(rating))) if isinstance(rating, (int, float)) else None
    # Accept only a typed ID list; never infer meaning with keywords.
    refs = d.get("dish_refs") if intent in ("select_dish", "favorite", "feedback") else []
    if refs is None:
        refs = []
    if not isinstance(refs, list):
        raise ValueError("dish_refs must be a list of dish IDs")
    # Some models emit [null] for no selection. Null entries identify no
    # dish and can be discarded without guessing what the user intended.
    refs = [ref for ref in refs if ref is not None]
    if any(not isinstance(ref, str) or not ref.strip() for ref in refs):
        raise ValueError("dish_refs must contain non-empty dish IDs")
    ref = d.get("dish_ref") if intent in ("select_dish", "favorite", "feedback") else None
    if ref is not None and not isinstance(ref, str):
        raise ValueError("dish_ref must be a dish ID or null")
    return Parsed(intent=intent, updates=ups, dish_ref=ref,
                  dish_refs=list(dict.fromkeys(refs)), rating=rating, source="llm")


def llm_parse(text: str, session: Session, last_shown_names: List[str], llm: LLMClient, catalog: Optional[Dict[str, Dish]] = None) -> Parsed:
    shown = "; ".join(f"{i + 1}. {n}" for i, n in enumerate(last_shown_names)) or "none"
    user = (f"Current context: {session.ctx.summary()}\nPending order items: {session.pending_order}\n"
            f"Catalog: {[(d.id, d.name) for d in (catalog or {}).values()]}\nShown IDs: {session.last_shown}\nOptions last shown: {shown}\nRecent conversation: {session.history[-6:]}\nUser message: {text}")
    for attempt in range(2):
        response = llm.complete_json(_SYSTEM, user, max_tokens=1000, temperature=0.0)
        try:
            return _validate_llm(response)
        except (ValueError, TypeError, KeyError) as exc:
            logger.warning("Dialogue response validation failed: %s; attempt=%s",
                           type(exc).__name__, attempt + 1)
            if attempt:
                raise
            # Ask the model to repair its structure, not reinterpret with rules.
            user += ("\nYour previous response had invalid field types. Return a fresh JSON object. "
                     "Use null for absent dish_ref/rating and [] for absent dish_refs/updates. "
                     "dish_refs must contain only exact catalog ID strings, never objects, numbers, "
                     "or placeholders. Use integer values for budget, spice and rating. "
                     "Do not populate selection fields for recommendation or greeting intents.")



def parse_message(text: str, session: Session, catalog: Dict[str, Dish], llm: Optional[LLMClient]) -> Parsed:
    if llm is None or not llm.enabled:
        return Parsed(intent="llm_error", source="llm_error")
    try:
        names = [catalog[i].name for i in session.last_shown if i in catalog]
        parsed = llm_parse(text, session, names, llm, catalog)
    except (LLMError, ValueError, TypeError, KeyError) as exc:
        logger.warning("Dialogue LLM parsing failed (%s)", type(exc).__name__)
        return Parsed(intent="llm_error", source="llm_error")
    if parsed.intent == "confirm" and (not session.pending_order or parsed.updates):
        parsed.intent = "update_context" if parsed.updates else "other"
    return parsed
