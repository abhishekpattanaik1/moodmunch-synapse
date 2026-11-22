"""Preference agent: owns the shared `UserContext`.

It applies the updates the Dialogue agent extracted, decides which ones are
lasting (saved to SQLite) versus this-chat-only, and reloads favorites/ratings
used for ranking. Keeping all context mutation in one place is what makes
hand-offs traceable.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Set, Tuple

from ..db import Database
from ..schemas import DIET_LABEL, LIST_FIELDS, SAVED_FIELDS, UserContext, Update

SPICE_LABEL = {0: "no spice", 1: "mild", 2: "medium", 3: "hot"}


def context_from_profile(profile: dict, default_city: Optional[str] = None) -> UserContext:
    ctx = UserContext.from_dict({k: v for k, v in profile.items() if k in SAVED_FIELDS})
    if not ctx.city and default_city:
        ctx.city = default_city
    return ctx


def _norm(field: str, value):
    if field == "dislikes" and isinstance(value, str):
        return value.lower().strip()
    if field == "allergies" and isinstance(value, str):
        return value.strip().lower()
    if field == "city" and isinstance(value, str):
        return value.strip().title()
    return value


def _note(u: Update, new: UserContext, changed: bool) -> Optional[str]:
    if not changed:
        return None
    suffix = " (saved)" if u.scope == "saved" and u.field in SAVED_FIELDS else " (this chat only)"
    f, op, v = u.field, u.op, u.value
    if f == "city":
        return f"Location: {v}"
    if f == "diet":
        return "Diet restriction removed" + suffix if op == "clear" else f"Diet: {DIET_LABEL.get(v, v)}" + suffix
    if f == "allergies":
        if op == "add":
            return f"Allergy noted: {str(v).replace('_', ' ')}" + suffix
        if op == "remove":
            return (f"Removed {str(v).replace('_', ' ')} from allergies" + suffix +
                    " - if this is a medical allergy, please double-check ingredients before eating")
    if f == "dislikes":
        return f"I'll avoid: {v}" + suffix if op == "add" else f"No longer avoiding: {v}" + suffix
    if f == "budget":
        return "Budget limit removed" if op == "clear" else f"Budget: ₹{v}"
    if f == "max_spice":
        return "Spice limit removed" if op == "clear" else f"Spice level: {SPICE_LABEL.get(v, v)}" + suffix
    if f == "cuisines":
        # show the resulting filter: for add/remove `v` is a single string, not the list
        return ("Cuisine filter removed" if op == "clear" or not new.cuisines
                else f"Cuisine: {', '.join(new.cuisines)}")
    if f == "address":
        return f"Delivery address: {v}" + suffix
    if f == "payment":
        return f"Payment: {v}" + suffix
    return None  # 'needs' is the request itself, no acknowledgement needed


def apply_updates(ctx: UserContext, updates: Sequence[Update]) -> Tuple[UserContext, List[str], Set[str]]:
    new = ctx.copy()
    notes: List[str] = []
    saved: Set[str] = set()
    for u in updates:
        f = u.field
        if f not in UserContext.__dataclass_fields__:
            continue
        before = getattr(new, f)
        v = _norm(f, u.value)
        if u.op == "set":
            setattr(new, f, v)
        elif u.op == "clear":
            setattr(new, f, [] if f in LIST_FIELDS else None)
        elif f in LIST_FIELDS:
            cur = list(getattr(new, f))
            if u.op == "add" and v is not None and str(v).lower() not in [str(x).lower() for x in cur]:
                cur.append(v)
            elif u.op == "remove":
                cur = [x for x in cur if str(x).lower() != str(v).lower()]
            setattr(new, f, cur)
        if f == "diet" and not any(update.field == "requested_diet" for update in updates):
            new.requested_diet = None
        if f == "item_type" and getattr(new, f) != before:
            # A new category starts a fresh cuisine/temperature selection unless
            # the model explicitly supplies those constraints in this turn.
            if not any(update.field == "cuisines" for update in updates):
                new.cuisines = []
            if not any(update.field == "serving_temperature" for update in updates):
                new.serving_temperature = None
            if not any(update.field == "requested_diet" for update in updates):
                new.requested_diet = None
        changed = getattr(new, f) != before
        if changed and u.scope == "saved" and f in SAVED_FIELDS:
            saved.add(f)
        note = _note(Update(f, u.op, v, u.scope), new, changed)
        if note:
            notes.append(note)
    return new, notes, saved


def persist_saved(db: Database, user_id: str, ctx: UserContext, fields: Set[str]) -> None:
    for f in fields:
        db.save_pref(user_id, f, getattr(ctx, f))
