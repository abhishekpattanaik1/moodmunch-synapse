"""Turns a structured turn outcome into the final reply text and UI cards.

Replies are templated (no LLM call) so they are free, fast, deterministic and
can never contradict the verified data.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .filters import relaxation_hints
from .schemas import DIET_LABEL, Dish, DishCard, Session, Weather

HELP = (
    "Try things like:\n"
    "- *I'm in Delhi, it's raining and I want something hot and healthy under ₹300*\n"
    "- *I'm vegetarian and allergic to peanuts*\n"
    "- *Show me something else* · *Make it Italian* · *Forget the budget*\n"
    "- *Order the second one* → *yes* to confirm"
)


def _spice(n: int) -> str:
    return "🌶️" * n if n else "no spice"


def card(dish: Dish, reason: str = "", favorite: bool = False) -> DishCard:
    return {
        "id": dish.id, "name": dish.name, "price": dish.price, "cuisine": dish.cuisine,
        "diet": DIET_LABEL.get(dish.diet, dish.diet), "spice": dish.spice,
        "calories": dish.calories, "protein": dish.protein, "fat": dish.fat,
        "description": dish.description, "ingredients": dish.ingredients, "reason": reason,
        "favorite": favorite,
    }


def friendly_summary(ctx) -> str:
    parts = []
    if ctx.requested_diet:
        parts.append("requested " + ctx.requested_diet.replace("_", "-"))
    if ctx.item_type:
        parts.append(f"type: {ctx.item_type}")
    if ctx.serving_temperature:
        parts.append(f"served {ctx.serving_temperature}")
    if ctx.diet:
        parts.append(DIET_LABEL.get(ctx.diet, ctx.diet).lower())
    if ctx.allergies:
        parts.append("allergic to " + ", ".join(a.replace("_", " ") for a in ctx.allergies))
    if ctx.dislikes:
        parts.append("avoiding " + ", ".join(ctx.dislikes))
    if ctx.budget:
        parts.append(f"budget ₹{ctx.budget}")
    if ctx.max_spice is not None:
        parts.append({0: "no spice", 1: "mild spice", 2: "medium spice", 3: "hot"}[ctx.max_spice])
    if ctx.cuisines:
        parts.append("cuisine: " + "/".join(ctx.cuisines))
    return ", ".join(parts) or "your filters"


def _weather_line(w: Optional[Weather], city: Optional[str]) -> str:
    if w is not None and w.known:
        where = f" in {w.city}" if w.city else ""
        return f"Right now{where}: {w.summary()}."
    if w is not None and w.error:
        return f"⚠️ I couldn't get live weather ({w.error}), so these picks are weather-neutral."
    if not city:
        return ""
    return ""


def compose(state: Dict[str, Any], session: Session, catalog: Dict[str, Dish], favorites: List[str],
            ratings: Dict[str, int]) -> Tuple[str, List[DishCard], str]:
    intent = state.get("intent", "other")
    outcome = state.get("outcome", "")
    data = state.get("data") or {}
    notes: List[str] = state.get("notes") or []
    weather: Optional[Weather] = state.get("weather")
    cards: List[DishCard] = []
    parts: List[str] = []
    compact_parts: Optional[List[str]] = None
    if notes:
        parts.append("✔️ " + " · ".join(notes))

    if outcome == "critic_unavailable":
        parts.append("I'm having trouble finding a suitable recommendation right now. Please try again in a moment.")
    elif outcome == "recommended":
        cands = state.get("candidates") or []
        for c in cands:
            cards.append(card(catalog[c["id"]], c.get("reason", ""), c["id"] in favorites))
        lead = ("Here are some different options:" if state.get("more")
                else "I've updated your picks:" if state.get("rerecommend") else "Here's what I'd suggest:")
        wl = _weather_line(weather, session.ctx.city)
        parts.append((wl + "\n\n" if wl else "") + lead)
        compact_parts = list(parts)
        lines = []
        for i, c in enumerate(cards, 1):
            lines.append(
                f"**{i}. {c['name']}** — ₹{c['price']} · {c['diet']} · {_spice(c['spice'])} · "
                f"{c['calories']} kcal\n   {c['reason']}")
        parts.append("\n\n".join(lines))
        tail = 'Say **"order the first one"**, **"add it to favorites"** or **"show me something else"**.'
        if not session.ctx.city:
            tip = "💡 Tell me your city (e.g. *I'm in Delhi*) and I'll tailor picks to the weather."
            tail += "\n\n" + tip
            compact_parts.append(tip)
        parts.append(tail)

    elif outcome == "no_results":
        ctx = session.ctx
        msg = f"I couldn't find any dish that satisfies everything ({friendly_summary(ctx)})."
        hints = relaxation_hints(catalog, ctx, weather, ratings)
        if hints:
            msg += " Relaxing " + " or ".join(hints) + " would give you options — just say the word."
        else:
            msg += " Your allergy and diet rules are never relaxed automatically, so you may want to adjust the other filters."
        parts.append(msg)

    elif outcome == "order_pending":
        dishes = [catalog[i] for i in data.get("dish_ids", [data["dish_id"]])]
        ctx = session.ctx
        selection = ", ".join(f"**{d.name}** (₹{d.price})" for d in dishes)
        msg = (f"Ready to order {selection}. Total: **₹{sum(d.price for d in dishes)}**.\n"
               f"Delivery: {ctx.address or 'default address (simulated)'} · Payment: {ctx.payment}\n")
        for w in data.get("warnings") or []:
            msg += f"⚠️ Heads-up: {w}.\n"
        msg += "This is a **simulated** order. Reply **yes** to confirm or **no** to cancel."
        parts.append(msg)
    elif outcome == "order_placed":
        orders = data.get("orders") or [data["order"]]
        parts.append("✅ Order placed (simulated)!\n\n" + "\n\n".join(
            f"**{o['dish_name']}** · ₹{o['price']} · Order ID `{o['order_id']}`" for o in orders)
            + f"\n\nTotal: **₹{sum(o['price'] for o in orders)}**. Estimated delivery: 30 mins.")
    elif outcome == "order_cancelled":
        parts.append(f"Okay, I cancelled the order for {data['dish']}. Nothing was ordered.")
    elif outcome == "order_refused":
        d = catalog[data["dish_id"]]
        parts.append(f"I can't order **{d.name}** for you: it " + "; ".join(data["reasons"]) +
                     ". Want me to suggest safe alternatives?")
    elif outcome == "ambiguous_dish":
        names = ", ".join(catalog[i].name for i in data["ids"])
        parts.append(f"Which one do you mean? {names}")
    elif outcome == "unknown_dish":
        parts.append(data.get("problem") or "Which dish do you mean? You can say the name or *the first one*.")
    elif outcome == "nothing_to_confirm":
        parts.append("There's no pending order to confirm. Tell me what you'd like to order, e.g. *order the first one*.")
    elif outcome == "nothing_to_cancel":
        parts.append("There's no pending order, so nothing to cancel.")
    elif outcome == "favorite_added":
        parts.append(f"❤️ Added **{catalog[data['dish_id']].name}** to your favorites.")
    elif outcome == "feedback_saved":
        d = catalog[data["dish_id"]]
        extra = " I'll avoid it in future picks." if data["rating"] <= 2 else ""
        parts.append(f"Thanks! Saved your {data['rating']}★ rating for **{d.name}**.{extra}")
    elif outcome == "show_favorites":
        if data["ids"]:
            for i in data["ids"]:
                cards.append(card(catalog[i], "", True))
            parts.append("Your favorites:\n" + "\n".join(f"- {catalog[i].name} (₹{catalog[i].price})" for i in data["ids"]))
        else:
            parts.append("You have no favorites yet. After a recommendation say *add the first one to favorites*.")
    elif outcome == "show_history":
        orders = data["orders"]
        parts.append("Your recent orders:\n" + "\n".join(
            f"- {o['date']} · {o['dish_name']} · ₹{o['price']} · {o['status']}" for o in orders[:8])
            if orders else "You haven't placed any orders yet.")
    elif outcome == "weather_report":
        if weather is not None and weather.known:
            parts.append(f"Current weather in **{weather.city}**: {weather.summary()}.")
        else:
            err = weather.error if weather is not None and weather.error else "no city given"
            parts.append(f"I couldn't get the weather ({err}). Tell me your city, e.g. *I'm in Delhi*.")
    elif intent == "llm_rate_limited":
        parts.append("The chat provider has reached its request limit. You can still use the guided picker for meal suggestions.")
    elif intent == "llm_billing_error":
        parts.append("The chat provider needs available credits. You can still use the guided picker for meal suggestions.")
    elif intent == "llm_error":
        parts.append("I couldn't process your message just now. Please try again in a moment. Your preferences are unchanged, and no order was placed.")
    elif intent == "general_question":
        parts.append(state["parsed"].answer)
    elif intent == "clarify":
        question = state["parsed"].clarification
        parts.append(question or "Which part would you like to change: the meal, drink, budget, or selected dishes?")
    elif intent == "greet":
        parts.append("Hi! I'm **Chef Moody** 🍜 — I suggest meals based on the weather, your tastes and your budget.\n\n" + HELP)
    elif intent == "thanks":
        parts.append("You're welcome! Anything else I can help you eat? 😊")
    elif intent == "reset":
        parts.append("Fresh start! I cleared this chat's filters (your saved diet/allergies are kept). What are you in the mood for?")
    elif intent == "update_context":
        if not notes:
            parts.append("Got it.")
        parts.append("What are you in the mood for? (e.g. *something hot and healthy*)")
    else:
        parts.append("I'm not sure what you'd like — I can recommend meals, order them (simulated), and remember favorites.\n\n" + HELP)

    full = "\n\n".join(p for p in parts if p)
    compact = "\n\n".join(p for p in (compact_parts or parts) if p)
    return full, cards, compact
