"""Order agent: a small, strict state machine around simulated orders.

idle --select--> pending --confirm--> placed
                    |--decline--> idle

An order is only ever placed from the `pending` state on an explicit, rule-verified
"yes". Allergy/diet safety is re-checked at both selection and confirmation,
because the user may have changed their constraints in between.
"""
from __future__ import annotations

from typing import Any, Dict, List

from ..db import Database
from ..filters import violations
from ..schemas import Dish, Parsed, Session, UserContext
from .dialogue import resolve_dish_ref, rule_parse

BLOCKING = {"allergen", "diet"}  # these refuse an order outright; others only warn


def blocking_violations(dish: Dish, ctx: UserContext):
    return [v for v in violations(dish, ctx) if v.code in BLOCKING]


def _warnings(dish: Dish, ctx: UserContext) -> List[str]:
    return [f"{dish.name} {v.detail}" for v in violations(dish, ctx)
            if v.code not in BLOCKING and v.code != "rejected"]


def handle(
    parsed: Parsed, message: str, intent: str, session: Session, catalog: Dict[str, Dish], db: Database,
) -> Dict[str, Any]:
    ctx, user = session.ctx, session.user_id

    if intent == "show_favorites":
        return {"outcome": "show_favorites", "data": {"ids": db.list_favorites(user)}}
    if intent == "show_history":
        return {"outcome": "show_history", "data": {"orders": db.list_orders(user)}}

    if intent == "decline":
        if session.pending_order:
            dish = catalog.get(session.pending_order["dish_id"])
            name = dish.name if dish else "the selected dish"
            session.pending_order = None
            return {"outcome": "order_cancelled", "data": {"dish": name}}
        return {"outcome": "nothing_to_cancel", "data": {}}

    if intent == "confirm":
        if rule_parse(message).intent != "confirm":
            return {"outcome": "unknown_dish", "data": {
                "problem": "Reply yes to confirm the pending order or no to cancel."}}
        return _confirm(session, catalog, db)

    ref_text = parsed.dish_ref or message
    dish_id, ambiguous, problem = resolve_dish_ref(ref_text, session.last_shown, catalog)
    if dish_id is None and not ambiguous and not problem and session.last_ordered and intent in ("favorite", "feedback"):
        dish_id = session.last_ordered  # "rate it 4 stars" right after ordering

    if intent == "select_dish":
        if dish_id is None and not ambiguous and not problem and session.pending_order:
            dish_id = session.pending_order["dish_id"]  # repeat the preview; never implicitly confirm
        if ambiguous:
            return {"outcome": "ambiguous_dish", "data": {"ids": ambiguous}}
        if dish_id is None:
            return {"outcome": "unknown_dish", "data": {"problem": problem}}
        dish = catalog.get(dish_id)
        if dish is None:
            session.pending_order = None
            return {"outcome": "unknown_dish", "data": {"problem": "That dish is no longer available."}}
        blocked = blocking_violations(dish, ctx)
        if blocked:
            return {"outcome": "order_refused",
                    "data": {"dish_id": dish_id, "reasons": [v.detail for v in blocked]}}
        session.pending_order = {"dish_id": dish_id}
        return {"outcome": "order_pending",
                "data": {"dish_id": dish_id, "warnings": _warnings(dish, ctx)}}

    if intent == "favorite":
        if dish_id is None:
            return {"outcome": "unknown_dish", "data": {"problem": problem, "ids": ambiguous}}
        db.add_favorite(user, dish_id)
        return {"outcome": "favorite_added", "data": {"dish_id": dish_id}}

    if intent == "feedback":
        if dish_id is None:
            return {"outcome": "unknown_dish", "data": {"problem": problem, "ids": ambiguous}}
        rating = parsed.rating or 3
        db.add_feedback(user, dish_id, rating, parsed.comment)
        return {"outcome": "feedback_saved", "data": {"dish_id": dish_id, "rating": rating}}

    return {"outcome": "noop", "data": {}}


def _confirm(session: Session, catalog: Dict[str, Dish], db: Database) -> Dict[str, Any]:
    pending = session.pending_order
    if not pending:
        return {"outcome": "nothing_to_confirm", "data": {}}
    dish = catalog.get(pending["dish_id"])
    if dish is None:
        session.pending_order = None
        return {"outcome": "unknown_dish", "data": {"problem": "That dish is no longer available."}}
    blocked = blocking_violations(dish, session.ctx)
    if blocked:  # constraints changed since selection
        session.pending_order = None
        return {"outcome": "order_refused",
                "data": {"dish_id": dish.id, "reasons": [v.detail for v in blocked]}}
    order = db.place_order(session.user_id, dish.id, dish.name, dish.price, session.ctx.address,
                           session.ctx.payment)
    session.pending_order = None
    session.last_ordered = dish.id
    return {"outcome": "order_placed", "data": {"order": order}}
