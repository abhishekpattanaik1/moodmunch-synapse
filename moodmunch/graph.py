"""LangGraph orchestration of the six MoodMunch agents.

            ┌────────┐   ┌────────────┐
 message →  │Dialogue│ → │ Preference │ ─┬─ recommend ─→ Weather → Recommender ⇄ Critic ─┐
            └────────┘   └────────────┘  ├─ order/fav/feedback/history ─→ Order ─────────┤
                                         └─ everything else ─────────────────────────────┴→ Respond

The Recommender⇄Critic loop is bounded by MAX_REVISIONS; after that the Critic
substitutes a deterministic, verified fallback so a turn always terminates safely.

LangGraph is a required application dependency.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, TypedDict

from .agents import critic as critic_agent
from .agents import order as order_agent
from .agents.dialogue import parse_message
from .agents.preference import apply_updates, context_from_profile, persist_saved
from .agents.recommender import deterministic_candidates, recommend
from .config import Settings
from .db import Database
from .llm import LLMClient
from .filters import eligible_dishes
from .respond import compose
from .schemas import RECOMMENDATION_FIELDS, Dish, Parsed, UserContext, Weather, to_jsonable

ORDER_INTENTS = {"select_dish", "confirm", "decline", "favorite", "feedback", "show_favorites", "show_history"}
END = "__end__"


class GraphState(TypedDict, total=False):
    message: str
    guided_context: UserContext
    session: Any
    parsed: Any
    intent: str
    more: bool
    rerecommend: bool
    favorites: List[str]
    ratings: Dict[str, int]
    weather: Any
    candidates: List[Dict[str, Any]]
    verdict: Any
    revisions: int
    exclude_ids: List[str]
    outcome: str
    data: Dict[str, Any]
    notes: List[str]
    trace: List[Dict[str, Any]]
    reply: str
    reply_compact: str
    cards: List[Dict[str, Any]]


@dataclass
class Deps:
    db: Database
    llm: LLMClient
    catalog: Dict[str, Dish]
    settings: Settings
    weather_provider: Callable[[Optional[str]], Weather]


def _ev(state: GraphState, agent: str, summary: str, **data: Any) -> List[Dict[str, Any]]:
    return list(state.get("trace") or []) + [{"agent": agent, "summary": summary, "data": to_jsonable(data)}]


def build_nodes(deps: Deps) -> Dict[str, Callable[[GraphState], Dict[str, Any]]]:
    cat, db, llm, cfg = deps.catalog, deps.db, deps.llm, deps.settings

    def dialogue(state: GraphState) -> Dict[str, Any]:
        if state.get("guided_context") is not None:
            parsed = Parsed(intent="recommend", source="guided form")
        else:
            parsed = parse_message(state["message"], state["session"], cat, llm)
        return {"parsed": parsed, "intent": parsed.intent,
                "trace": _ev(state, "Dialogue", f"intent={parsed.intent} (via {parsed.source})",
                             updates=parsed.updates, rating=parsed.rating)}

    def preference(state: GraphState) -> Dict[str, Any]:
        session, parsed, intent = state["session"], state["parsed"], state["intent"]
        if intent == "general_question":
            return {"trace": _ev(state, "Preference", "General question left food context untouched")}
        notes: List[str] = []
        more = rerecommend = False
        if intent == "reset":
            fresh = context_from_profile(db.load_profile(session.user_id), None)
            fresh.city = fresh.city or session.ctx.city
            session.ctx, session.last_shown, session.pending_order = fresh, [], None
        else:
            ctx = (state.get("guided_context") or session.ctx).copy()
            if intent == "more":
                ctx.excluded_ids = list(dict.fromkeys(ctx.excluded_ids + session.last_shown))
            new_ctx, notes, saved = apply_updates(ctx, parsed.updates)
            persist_saved(db, session.user_id, new_ctx, saved)
            session.ctx = new_ctx
        favorites, ratings = db.list_favorites(session.user_id), db.latest_ratings(session.user_id)
        if session.pending_order:
            for did in order_agent.pending_ids(session.pending_order):
                dish = cat.get(did)
                blocked = order_agent.blocking_violations(dish, session.ctx) if dish else []
                if dish is None or blocked:
                    session.pending_order = None
                    notes.append("I cancelled the pending order because a selected dish is unavailable or conflicts with your updated allergy or diet.")
                    break
        if intent == "more":
            intent, more = "recommend", True
        elif intent == "update_context" and session.last_shown and any(
                u.field in RECOMMENDATION_FIELDS for u in parsed.updates):
            intent, rerecommend = "recommend", True
        return {"intent": intent, "more": more, "rerecommend": rerecommend, "notes": notes,
                "favorites": favorites, "ratings": ratings, "revisions": 0, "exclude_ids": [],
                "trace": _ev(state, "Preference", f"context -> {session.ctx.summary()}", notes=notes)}

    def weather(state: GraphState) -> Dict[str, Any]:
        session = state["session"]
        w = deps.weather_provider(session.ctx.city) if session.ctx.city else Weather(source="none")
        session.last_weather = w
        return {"weather": w, "trace": _ev(state, "Weather", f"{w.source}: {w.summary()}",
                                           evidence_id=w.evidence_id, error=w.error)}

    def recommender(state: GraphState) -> Dict[str, Any]:
        session = state["session"]
        attempt = state.get("revisions", 0)
        guided = state.get("guided_context") is not None
        res = recommend(cat, session.ctx, state.get("weather"), state.get("favorites", []),
                        state.get("ratings", {}), llm, state.get("exclude_ids", []),
                        use_llm=not guided and attempt < cfg.max_revisions, message=state["message"],
                        history=session.history)
        ids = [c["id"] for c in res["candidates"]]
        return {"candidates": res["candidates"],
                "trace": _ev(state, "Recommender", f"attempt {attempt}: pool={res['pool_size']}, picks={ids}",
                             used_llm=res["used_llm"], llm_error=res["llm_error"])}

    def critic(state: GraphState) -> Dict[str, Any]:
        session = state["session"]
        # Guided picks use catalog-backed reasons and have no model claims to audit.
        semantic = cfg.critic_mode != "structural" and state.get("guided_context") is None
        favorites = state.get("favorites", [])
        ratings = state.get("ratings", {})
        weather = state.get("weather")
        verdict = critic_agent.review(state.get("candidates", []), cat, session.ctx, weather,
                                      ratings, llm=llm, semantic=semantic, favorites=favorites)
        if any(issue["code"] == "critic_error" for issue in verdict.issues):
            verdict.action = "fallback"
            parsed = state.get("parsed")
            if parsed is not None and parsed.intent == "more":
                cands = deterministic_candidates(cat, session.ctx, weather, favorites, ratings)
                cands = [{**c, "reason": "Matches your current food constraints."} for c in cands]
                checked = critic_agent.review(cands, cat, session.ctx, weather, ratings,
                                              semantic=False, favorites=favorites)
                if checked.ok:
                    checked.action = "fallback"
                    return {"verdict": checked, "candidates": cands,
                            "trace": _ev(state, "Critic", "verified catalog fallback", pool=checked.pool_size)}
            return {"verdict": verdict, "candidates": [], "outcome": "critic_unavailable",
                    "trace": _ev(state, "Critic", "LLM review unavailable", issues=verdict.issues)}
        revisions = state.get("revisions", 0)
        if verdict.ok:
            return {"verdict": verdict,
                    "trace": _ev(state, "Critic", "approved", pool=verdict.pool_size)}
        if revisions >= cfg.max_revisions:  # out of retries: safe deterministic fallback
            verdict.action = "fallback"
            cands = deterministic_candidates(cat, session.ctx, weather, favorites, ratings)
            fallback_verdict = critic_agent.review(cands, cat, session.ctx, weather, ratings,
                                                   llm=llm, semantic=semantic, favorites=favorites)
            if not fallback_verdict.ok:
                # Catalog descriptions can contain unsupported claims too. Use a
                # factual explanation, then verify the replacement independently.
                cands = [{**c, "reason": "Matches your current food constraints."} for c in cands]
                fallback_verdict = critic_agent.review(cands, cat, session.ctx, weather, ratings,
                                                       llm=llm, semantic=semantic, favorites=favorites)
                if not fallback_verdict.ok:
                    cands = []
            return {"verdict": verdict, "candidates": cands,
                    "outcome": "critic_unavailable" if any(i["code"] == "critic_error" for i in fallback_verdict.issues) else "",
                    "trace": _ev(state, "Critic", "rejected -> deterministic fallback", issues=verdict.issues,
                                 fallback_issues=fallback_verdict.issues)}
        verdict.action = "revise"
        return {"verdict": verdict, "revisions": revisions + 1,
                "exclude_ids": list(dict.fromkeys(state.get("exclude_ids", []) + verdict.flagged_ids)),
                "trace": _ev(state, "Critic", f"revise ({revisions + 1}/{cfg.max_revisions})",
                             issues=verdict.issues)}

    def order(state: GraphState) -> Dict[str, Any]:
        res = order_agent.handle(state["parsed"], state["message"], state["intent"], state["session"], cat, db)
        return {"outcome": res["outcome"], "data": res["data"],
                "trace": _ev(state, "Order", res["outcome"], data=res["data"])}

    def respond(state: GraphState) -> Dict[str, Any]:
        session, intent = state["session"], state["intent"]
        outcome, data = state.get("outcome", ""), state.get("data") or {}
        if intent == "recommend" and outcome != "critic_unavailable":
            cands = state.get("candidates") or []
            outcome = "recommended" if cands else "no_results"
            if not cands and eligible_dishes(cat, session.ctx, state.get("weather"), state.get("ratings", {})):
                outcome = "critic_unavailable"
            if cands:
                session.last_shown = [c["id"] for c in cands]
        elif intent == "weather_query":
            outcome = "weather_report"
        view = {**state, "outcome": outcome, "data": data}
        reply, cards, compact = compose(view, session, cat, state.get("favorites", []), state.get("ratings", {}))
        return {"outcome": outcome, "reply": reply, "reply_compact": compact, "cards": cards,
                "trace": _ev(state, "Respond", outcome or intent)}

    return {"dialogue": dialogue, "preference": preference, "weather": weather, "recommender": recommender,
            "critic": critic, "order": order, "respond": respond}


# ---- routing -----------------------------------------------------------------------
def route_after_preference(state: GraphState) -> str:
    intent = state["intent"]
    if intent in ("recommend", "weather_query"):
        return "weather"
    if intent in ORDER_INTENTS:
        return "order"
    return "respond"


def route_after_weather(state: GraphState) -> str:
    return "recommender" if state["intent"] == "recommend" else "respond"


def route_after_critic(state: GraphState) -> str:
    return "recommender" if state["verdict"].action == "revise" else "respond"


FIXED_EDGES = {"dialogue": "preference", "recommender": "critic", "order": "respond", "respond": END}
CONDITIONAL_EDGES = {
    "preference": (route_after_preference, ["weather", "order", "respond"]),
    "weather": (route_after_weather, ["recommender", "respond"]),
    "critic": (route_after_critic, ["recommender", "respond"]),
}


class _LangGraph:
    engine = "langgraph"

    def __init__(self, compiled: Any):
        self.compiled = compiled

    def invoke(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return self.compiled.invoke(state)


def build_graph(deps: Deps):
    from langgraph.graph import END as LG_END, START, StateGraph

    nodes = build_nodes(deps)
    g = StateGraph(GraphState)
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.add_edge(START, "dialogue")
    for src, dst in FIXED_EDGES.items():
        g.add_edge(src, LG_END if dst == END else dst)
    for src, (router, targets) in CONDITIONAL_EDGES.items():
        g.add_conditional_edges(src, router, {t: t for t in targets})
    return _LangGraph(g.compile())
