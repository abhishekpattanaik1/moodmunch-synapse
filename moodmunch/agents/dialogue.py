"""Interpret natural-language turns and validate the model’s structured response."""
from __future__ import annotations

import logging
import json
from typing import Dict, List, Optional

from ..llm import LLMClient, LLMError, LLMResponseError
from ..schemas import Dish, Parsed, Session, Update, UserContext, to_jsonable

logger = logging.getLogger(__name__)

# Execution protocol, not words searched for in user messages. The LLM maps
# unrestricted natural language onto actions the graph can actually execute.
SUPPORTED_ACTIONS = {
    "greet", "thanks", "recommend", "more", "update_context", "reset", "select_dish", "confirm",
    "decline", "favorite", "feedback", "show_favorites", "show_history", "weather_query", "clarify",
    "general_question", "other",
}
CONTEXT_FIELDS = set(UserContext.__dataclass_fields__) - {"excluded_ids"}

_SYSTEM = f"""You are Chef Moody, the food recommendation assistant in the MoodMunch app.
In this step, you are the Dialogue agent.
If asked your name or who you are, use general_question and introduce yourself as Chef Moody.
Interpret the latest message in light of the conversation, current preferences, shown dishes,
and pending order. Understand everyday language, short follow-ups, typos, and corrections.
Return one JSON object with these fields:
- intent: one of {sorted(SUPPORTED_ACTIONS)}
- updates: an array of {{"field": string, "op": "set"|"add"|"remove"|"clear", "value": any,
  "scope": "saved"|"session"}}. Allowed fields: {sorted(CONTEXT_FIELDS)}.
- dish_ref: exact dish ID or null. dish_refs: array of exact dish IDs or [].
- rating: integer 1–5 or null. clarification: question or null.
- answer: plain text for general_question, otherwise null.

Use general_question for informational questions, including questions about food.
A question asking what a dish is, how it is made, or what it tastes like asks for an
explanation. Answer it even if the dish is absent from the catalog. Use recommend
when the user asks for suggestions, and select_dish when they ask to choose or order.
Answer informational questions directly in plain text from your knowledge. Use the
conversation to understand follow-ups. State uncertainty when appropriate and do not
claim to have checked live information. Return no preference updates, dish references,
or order actions. Use weather_query for current weather in a location.

Use recommend for requests for food or drinks, more for another round of options, and
update_context for preference changes without a request for options. Include any new
preferences in the same turn, including when the user asks for more. Use clarify when an
essential detail cannot be inferred. Leave unchanged preferences out of updates. Treat
moods, occasions, tastes, and qualities as open-ended needs, and specific cravings as wants.
Express changes in desired flavor or heat as ranking preferences. Use "spicy" for a
preference for heat. Set max_spice only when the user specifies a limit.

Use session scope for the current request, including budget in rupees, max_spice from 0 to 3,
and explicit cuisine restrictions. Save lasting allergy, diet, and dislike preferences.
Use vegan, vegetarian, eggetarian, or non_veg for diet. Vegetarian excludes eggs.
Set requested_diet for an explicit diet choice for the meal, not a general dietary permission.
A request specifically for non-veg food sets diet and requested_diet to non_veg, item_type to
food, and adds non_veg to wants. Clear obsolete dietary requests or cravings when the user
switches categories or relaxes the corresponding restriction.
Use allergy labels peanut, tree_nut, dairy, gluten, soy, egg, shellfish, fish, and sesame.
General nut allergies cover peanut and tree_nut. Seafood allergies cover fish and shellfish.
Preserve other allergies by name and keep existing allergies unless explicitly updated.

Use item_type food, drink, or combo when the request specifies a category. Clear it for mixed
requests. Use serving_temperature hot or cold when it is explicitly required. When shifting
categories, clear obsolete cuisine and serving-temperature restrictions and preserve budget,
diet, and allergies unless the user changes them.

Resolve names, positions and group references against the catalog and shown dishes. For
select_dish, return exactly the intended dish IDs. A revision to a pending order returns the
complete revised selection, keeping items the user has not removed. This starts a new
confirmation. Use confirm only for clear, unconditional approval of an existing pending
order. Use decline for cancellation. Leave dish references empty when they are not needed.
"""


def _validate_llm(d: Dict) -> Parsed:
    intent = d.get("intent")
    if intent not in SUPPORTED_ACTIONS:
        raise ValueError("Return an action supported by the application")
    if intent == "general_question":
        answer = d.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("A general question requires a non-empty answer")
        return Parsed(intent=intent, answer=answer.strip())
    ups: List[Update] = []
    for u in d.get("updates") or []:
        if not isinstance(u, dict) or u.get("field") not in CONTEXT_FIELDS or u.get("op") not in ("set", "add", "remove", "clear"):
            raise ValueError("Use context fields; preserve other preferences in needs or wants")
        f, op, val = u["field"], u["op"], u.get("value")
        scope = u.get("scope") if u.get("scope") in ("saved", "session") else "session"
        # Models may send a list for add/remove; store each item, never a nested list.
        if f in ("wants", "needs", "cuisines") and op in ("add", "remove"):
            vals = val if isinstance(val, list) else [val]
            for v in vals:
                if isinstance(v, str) and v.strip():
                    ups.append(Update(f, op, v.strip(), scope))
            continue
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
        elif f == "item_type" and op == "set":
            if val not in ("food", "drink", "combo"):
                raise ValueError("item_type must be food, drink, or combo")
        elif f == "serving_temperature" and op == "set":
            if val not in ("hot", "cold"):
                raise ValueError("serving_temperature must be hot or cold")
        elif f in ("wants", "needs", "cuisines") and op == "set":
            val = val if isinstance(val, list) else [val]
            if any(not isinstance(v, str) for v in val):
                raise ValueError(f"{f} must contain text values")
        elif f in ("diet", "requested_diet") and op == "set":
            if val not in ("vegan", "vegetarian", "eggetarian", "non_veg"):
                continue
        elif f == "allergies" and op in ("add", "remove"):
            vals = [val] if not isinstance(val, list) else val
            for v in vals:
                canon = str(v).strip().lower().replace(" ", "_")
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
                  dish_refs=list(dict.fromkeys(refs)), rating=rating,
                  clarification=d.get("clarification") if isinstance(d.get("clarification"), str) else None,
                  source="llm")


def llm_parse(text: str, session: Session, last_shown_names: List[str], llm: LLMClient, catalog: Optional[Dict[str, Dish]] = None) -> Parsed:
    history = list(session.history[-8:])
    if history and history[-1].get("role") == "user" and history[-1].get("content") == text:
        history = history[:-1]
    payload = {
        "current_context": session.ctx.to_dict(), "pending_order": session.pending_order,
        "catalog": [{"id": d.id, "name": d.name, "diet": d.diet, "item_type": d.item_type,
                     "tags": d.tags, "price": d.price} for d in (catalog or {}).values()],
        "shown_ids": session.last_shown, "shown_names": last_shown_names,
        "recent_conversation": history, "latest_message": text,
    }
    user = json.dumps(to_jsonable(payload), ensure_ascii=False)
    for attempt in range(2):
        try:
            response = llm.complete_json(_SYSTEM, user, max_tokens=1000, temperature=0.0, required_key="intent")
            # Some models identify matching catalog entries on recommendation
            # turns instead of emitting category updates. Preserve that semantic
            # interpretation using the selected entries' typed catalog metadata.
            if response.get("intent") in ("recommend", "more") and catalog:
                refs = response.get("dish_refs")
                if isinstance(refs, list):
                    ids = [ref.get("id") if isinstance(ref, dict) else ref for ref in refs]
                    selected = [catalog[did] for did in ids if isinstance(did, str) and did in catalog]
                    updates = response.get("updates") or []
                    if selected and isinstance(updates, list):
                        types = {dish.item_type for dish in selected}
                        if len(types) == 1 and not any(isinstance(u, dict) and u.get("field") == "item_type" for u in updates):
                            updates.append({"field": "item_type", "op": "set", "value": types.pop(), "scope": "session"})
                        if (all(dish.item_type == "drink" and "cold_served" in dish.tags for dish in selected)
                                and not any(isinstance(u, dict) and u.get("field") == "serving_temperature" for u in updates)):
                            updates.append({"field": "serving_temperature", "op": "set", "value": "cold", "scope": "session"})
                        response["updates"] = updates
            return _validate_llm(response)
        except (LLMResponseError, ValueError, TypeError, KeyError) as exc:
            logger.warning("Dialogue response validation failed: %s; attempt=%s",
                           type(exc).__name__, attempt + 1)
            if attempt:
                raise
            # Ask the model to repair its structure, not reinterpret with rules.
            user += ("\nYour previous response did not match the execution schema: " + str(exc) + ". Return a fresh JSON object. "
                     "Map the user's meaning to a supported action. Preserve preferences without dedicated fields in free-form needs or wants. "
                     "Use null for absent dish_ref/rating and [] for absent dish_refs/updates. "
                     "dish_refs must contain only exact catalog ID strings, never objects, numbers, "
                     "or placeholders. Use integer values for budget, spice and rating. "
                     "item_type values are exactly food, drink, combo; serving_temperature values are exactly hot or cold. "
                     "Do not populate selection fields for recommendation or greeting intents.")



def parse_message(text: str, session: Session, catalog: Dict[str, Dish], llm: Optional[LLMClient]) -> Parsed:
    if llm is None or not llm.enabled:
        return Parsed(intent="llm_error", source="llm_error")
    try:
        names = [catalog[i].name for i in session.last_shown if i in catalog]
        parsed = llm_parse(text, session, names, llm, catalog)
    except (LLMError, ValueError, TypeError, KeyError) as exc:
        status = getattr(exc.__cause__, "status_code", None)
        logger.warning("Dialogue LLM parsing failed (%s, provider status=%s)", type(exc).__name__, status)
        intent = {402: "llm_billing_error", 429: "llm_rate_limited"}.get(status, "llm_error")
        return Parsed(intent=intent, source="llm_error")
    if parsed.intent == "confirm" and (not session.pending_order or parsed.updates):
        parsed.intent = "update_context" if parsed.updates else "other"
    return parsed
