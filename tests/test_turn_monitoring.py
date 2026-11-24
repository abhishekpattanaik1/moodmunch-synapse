"""Validate the service response and the payload sent to LangSmith."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock, patch

from pydantic import ValidationError

from moodmunch.config import get_settings
from moodmunch.db import Database
from moodmunch.schemas import TurnResult
from moodmunch.service import MoodMunch


class TestTurnMonitoring(TestCase):
    def test_response_rejects_an_incomplete_card(self):
        with self.assertRaises(ValidationError):
            TurnResult(reply="Try this dish", cards=[{"id": "mango_lassi"}])

    def test_langsmith_receives_only_operational_data(self):
        settings = replace(get_settings(), langsmith_tracing=True,
                           langsmith_api_key="test-key", langsmith_project="Test project")
        llm = Mock(enabled=True)
        llm.complete_json.return_value = {"intent": "greet", "updates": []}
        with patch("moodmunch.monitoring.Client") as client:
            app = MoodMunch(settings=settings, db=Database(":memory:"), llm=llm)
            session = app.new_session("private-account")
            session.ctx.address = "private-address"
            result = app.chat(session, "private-message")

        self.assertIsInstance(result, TurnResult)
        self.assertEqual(result.model_dump(mode="json")["intent"], "greet")
        data = client.return_value.create_run.call_args.kwargs
        self.assertEqual(data["inputs"], {})
        self.assertEqual(data["project_name"], "Test project")
        self.assertEqual(data["outputs"]["agents"], ["Dialogue", "Preference", "Respond"])
        self.assertEqual(set(data["outputs"]),
                         {"intent", "outcome", "agents", "recommendation_count", "latency_ms"})
        self.assertNotIn("private-", str(data))
