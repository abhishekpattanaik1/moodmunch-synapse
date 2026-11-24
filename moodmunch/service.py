"""Public entry point: create sessions and chat. The UI, tests and evaluation use this."""
from __future__ import annotations

import time
import uuid
from typing import Any, Callable, Dict, Optional

from .agents.preference import context_from_profile
from .catalog import load_catalog
from .config import Settings, get_settings
from .db import Database
from .graph import Deps, build_graph
from .llm import LLMClient, get_llm
from .schemas import Dish, Session, TurnResult, UserContext, Weather
from .weather import default_provider


class MoodMunch:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        db: Optional[Database] = None,
        llm: Optional[LLMClient] = None,
        catalog: Optional[Dict[str, Dish]] = None,
        weather_provider: Optional[Callable[[Optional[str]], Weather]] = None,
    ):
        self.settings = settings or get_settings()
        self.db = db or Database(self.settings.db_path)
        self.llm = llm or get_llm(self.settings)
        self.catalog = catalog or load_catalog()
        self.weather_provider = weather_provider or default_provider(self.settings)
        self.deps = Deps(self.db, self.llm, self.catalog, self.settings, self.weather_provider)
        self.graph = build_graph(self.deps)

    @property
    def engine(self) -> str:
        return self.graph.engine

    def new_session(self, user_id: str = "demo", city: Optional[str] = None) -> Session:
        ctx = context_from_profile(self.db.load_profile(user_id), self.settings.default_city)
        if city:
            ctx.city = city
        return Session(session_id=uuid.uuid4().hex[:8], user_id=user_id, ctx=ctx)

    def chat(self, session: Session, message: str, *, guided_context: Optional[UserContext] = None) -> TurnResult:
        t0 = time.time()
        session.turn += 1
        session.history.append({"role": "user", "content": message})
        state: Dict[str, Any] = {"message": message, "session": session, "trace": []}
        if guided_context is not None:
            state["guided_context"] = guided_context
        out = self.graph.invoke(state)
        reply = out.get("reply", "")
        session.history.append({"role": "assistant", "content": reply})
        trace = out.get("trace", [])
        self.db.add_traces(session.session_id, session.turn, trace)
        order = (out.get("data") or {}).get("order") if out.get("outcome") == "order_placed" else None
        return TurnResult(
            reply=reply, reply_compact=out.get("reply_compact", reply), cards=out.get("cards", []), outcome=out.get("outcome", ""),
            intent=out.get("intent", ""), trace=trace, weather=out.get("weather"), order=order,
            latency_ms=int((time.time() - t0) * 1000),
        )

    # ---- helpers used by the UI --------------------------------------------------------
    def save_profile(self, session: Session, **fields: Any) -> None:
        """Explicit edits from the Preferences page: update the session and persist."""
        for k, v in fields.items():
            if hasattr(session.ctx, k):
                setattr(session.ctx, k, v)
                self.db.save_pref(session.user_id, k, v)
