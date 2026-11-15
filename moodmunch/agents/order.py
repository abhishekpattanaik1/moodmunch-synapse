"""Order agent: a small, strict state machine around simulated orders.

idle --select--> pending --confirm--> placed
                    |--decline--> idle

An order is only ever placed from the `pending` state after confirmation
interpreted by the LLM Dialogue agent. Allergy/diet safety is re-checked at both selection and confirmation,
because the user may have changed their constraints in between.
"""
from __future__ import annotations

from typing import Any, Dict, List

from ..db import Database
from ..filters import violations
from ..schemas import Dish, Parsed, Session, UserContext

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
            name = ", ".join(catalog[i].name if i in catalog else "the selected dish"
                             for i in pending_ids(session.pending_order))
            session.pending_order = None
            return {"outcome": "order_cancelled", "data": {"dish": name}}
        return {"outcome": "nothing_to_cancel", "data": {}}

    if intent == "confirm":
        if parsed.source != "llm":
            return {"outcome": "unknown_dish", "data": {"problem": "Please confirm the order through chat."}}
        return _confirm(session, catalog, db)

    dish_id = parsed.dish_ref if parsed.dish_ref in catalog else None
    ambiguous, problem = [], None
    if dish_id is None and not ambiguous and not problem and session.last_ordered and intent in ("favorite", "feedback"):
        dish_id = session.last_ordered  # "rate it 4 stars" right after ordering

    if intent == "select_dish":
        ids = parsed.dish_refs or ([parsed.dish_ref] if parsed.dish_ref else [])
        if not ids and session.pending_order:
            ids = pending_ids(session.pending_order)
        ids = list(dict.fromkeys(ids))
        if not ids:
            return {"outcome": "unknown_dish", "data": {"problem": "Which dishes would you like? Ask for recommendations first, then you can order all of them."}}
        for did in ids:
            if did not in catalog:
                return {"outcome": "unknown_dish", "data": {"problem": "One of those dishes is unavailable. Please choose from the current menu."}}
            blocked = blocking_violations(catalog[did], ctx)
            if blocked:
                session.pending_order = None
                return {"outcome": "order_refused", "data": {"dish_id": did, "reasons": [v.detail for v in blocked]}}
        session.pending_order = {"dish_id": ids[0], "dish_ids": ids}
        return {"outcome": "order_pending", "data": {"dish_id": ids[0], "dish_ids": ids,
                "warnings": [warning for did in ids for warning in _warnings(catalog[did], ctx)]}}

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


def pending_ids(pending: Dict[str, Any]) -> List[str]:
    return pending.get("dish_ids") or [pending["dish_id"]]


def _confirm(session: Session, catalog: Dict[str, Dish], db: Database) -> Dict[str, Any]:
    if not session.pending_order:
        return {"outcome": "nothing_to_confirm", "data": {}}
    ids = pending_ids(session.pending_order)
    for did in ids:
        dish = catalog.get(did)
        if dish is None:
            session.pending_order = None
            return {"outcome": "unknown_dish", "data": {"problem": "A selected dish is no longer available. Nothing was ordered."}}
        blocked = blocking_violations(dish, session.ctx)
        if blocked:
            session.pending_order = None
            return {"outcome": "order_refused", "data": {"dish_id": did, "reasons": [v.detail for v in blocked]}}
    orders = db.place_orders(session.user_id, [catalog[did] for did in ids], session.ctx.address, session.ctx.payment)
    session.pending_order = None
    session.last_ordered = ids[-1]
    return {"outcome": "order_placed", "data": {"order": orders[0], "orders": orders}}
