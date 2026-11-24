"""Send operational turn data to LangSmith when explicitly enabled."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from langsmith import Client

from .config import Settings
from .schemas import TurnResult

logger = logging.getLogger(__name__)


class TurnMonitor:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client: Optional[Client] = None

    def record(self, started_at: datetime, result: Optional[TurnResult]) -> None:
        if not self.settings.langsmith_tracing or not self.settings.langsmith_api_key:
            return
        outputs = {}
        if result is not None:
            outputs = {
                "intent": result.intent,
                "outcome": result.outcome,
                "agents": [event["agent"] for event in result.trace],
                "recommendation_count": len(result.cards),
                "latency_ms": result.latency_ms,
            }
        try:
            if self.client is None:
                self.client = Client(api_key=self.settings.langsmith_api_key)
            self.client.create_run(
                "MoodMunch chat turn",
                inputs={},
                run_type="chain",
                project_name=self.settings.langsmith_project,
                start_time=started_at,
                end_time=datetime.now(timezone.utc),
                outputs=outputs,
                error="Chat turn failed" if result is None else None,
            )
        except Exception as exc:
            logger.warning("LangSmith monitoring failed (%s)", type(exc).__name__)
