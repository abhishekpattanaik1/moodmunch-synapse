"""LLM-only Dialogue: understands user prompts and validates structured results.

No regex parser, keyword interpretation, or automatic offline fallback.
"""
from __future__ import annotations

import logging
import json
from typing import Dict, List, Optional

from ..llm import LLMClient, LLMError
from ..schemas import Dish, Parsed, Session, Update, UserContext, to_jsonable

logger = logging.getLogger(__name__)

# Execution protocol, not words searched for in user messages. The LLM maps
# unrestricted natural language onto actions the graph can actually execute.
SUPPORTED_ACTIONS = {
    "greet", "thanks", "recommend", "more", "update_context", "reset", "select_dish", "confirm",
    "decline", "favorite", "feedback", "show_favorites", "show_history", "weather_query", "clarify", "other",
}
CONTEXT_FIELDS = set(UserContext.__dataclass_fields__) - {"excluded_ids"}

_SYSTEM = f"""You are the Dialogue agent of MoodMunch, a food recommendation assistant.
Read the user's latest message and return ONLY a JSON object:
{{"intent": one of {sorted(SUPPORTED_ACTIONS)},
 "updates": [{{"field": one of {sorted(CONTEXT_FIELDS)}, "op": "set"|"add"|"remove"|"clear", "value": ..., "scope": "saved"|"session"}}],
 "dish_ref": exact catalog dish ID or null, // resolve names and ordinals using the catalog and shown order
 "dish_refs": list of exact catalog dish IDs for multi-dish selection (use [] when none; never include null entries),
 "rating": integer 1-5 or null,
 "clarification": specific follow-up question or null}}
Rules:
- The action and field names above are an execution interface, not a vocabulary
  for the user. Understand unrestricted language and map its meaning to this interface.
  Preserve nuances that have no dedicated field as free-form needs or wants rather
  than dropping them or forcing the request into an unrelated category.
- "select_dish": user asks to order or choose a dish (for example "order the second one"). Use exactly select_dish, never order.
- "recommend": user requests something to eat OR drink, including beverages, refreshments, snacks and desserts; requests for drinks are recommendation requests, not just context updates. "update_context": only changes a preference without asking for a selection. "more": wants different options.
- Allergies/diet/dislikes stated as lasting facts -> scope "saved". Words like "today", "for now", "this time" -> "session".
- budget/cuisines/needs/max_spice are session scope. budget is an integer in rupees; max_spice is 0-3.
- diet values: vegan | vegetarian | eggetarian | non_veg. allergies are single words like peanut, dairy, gluten, shellfish.
- requested_diet is the explicit diet choice for the current recommendation, using the same diet values. A non-veg meal request must set requested_diet=non_veg, item_type=food and diet=non_veg. This is a session request, not a lasting identity statement. Merely stating a permanent diet permission does not require a particular dish type.
- Follow-up corrections refer to the latest selection unless stated otherwise. Switching from drinks to lunch replaces item_type and clears obsolete serving temperature. Clear requested_diet when the user explicitly allows any diet or switches categories without requesting a diet.
- wants is an open list of requested foods, ingredients or other food wishes. Preserve the user's meaning even when no exact catalog term exists.
- Use clarify with a concise, context-specific clarification question only when an essential reference or conflicting request cannot be resolved. Do not return other just because the user uses a paraphrase. Do not ask for details already in the supplied context.
- item_type is a hard requested category: food, drink, or combo. Infer it semantically from what the user wants. A beverage request must set item_type to drink; a request for food instead must replace it with food. Mixed food-and-drink requests clear item_type rather than forcing one category.
- serving_temperature is a hard serving requirement: hot or cold. For chilled beverages, set item_type=drink and serving_temperature=cold, not just a soft cooling need. Distinguish serving temperature from outdoor weather. Clear a previous temperature when the new request explicitly permits any temperature or changes to an unrelated category without that requirement.
- When changing item_type, clear stale cuisine restrictions unless the user still asks for that cuisine. Category is not cuisine: Indian lassi is a drink even though its cuisine is Indian. Preserve allergies, diet and budget unless changed explicitly.
- needs is an open list of preferences, moods, occasions or qualities, expressed in your own concise words. Catalog tags may help describe matches but are not an allowed-value list. Preserve unfamiliar concepts and infer their food implications semantically.
- cuisines is an open list of cuisine names, with no fixed vocabulary. Infer names and synonyms yourself. Only set this hard filter for an actual cuisine restriction; preserve broad inspirations or ambiguous regional wishes in needs instead.
- Infer allergy meaning and return canonical labels: peanut, tree_nut, dairy, gluten, soy, egg, shellfish, fish, sesame. Interpret general nut allergies as separate peanut and tree_nut updates, seafood allergies as separate fish and shellfish updates, and ingredient synonyms (including lactose intolerance) semantically. Preserve other ingredient allergies as lowercase names. The application has no alias or regex parser to correct your interpretation.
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
    intent = d.get("intent")
    if intent not in SUPPORTED_ACTIONS:
        raise ValueError("Return an action supported by the application")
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
        response = llm.complete_json(_SYSTEM, user, max_tokens=1000, temperature=0.0)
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
        try:
            return _validate_llm(response)
        except (ValueError, TypeError, KeyError) as exc:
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
        logger.warning("Dialogue LLM parsing failed (%s)", type(exc).__name__)
        return Parsed(intent="llm_error", source="llm_error")
    if parsed.intent == "confirm" and (not session.pending_order or parsed.updates):
        parsed.intent = "update_context" if parsed.updates else "other"
    return parsed
