"""Chat context reaches ranking and LLM explanations without losing constraints."""
import unittest
from dataclasses import replace

from moodmunch.config import get_settings
from moodmunch.db import Database
from moodmunch.llm import LLMError
from moodmunch.service import MoodMunch
from moodmunch.weather import fixture_weather


class TestRecommenderChat(unittest.TestCase):
    def test_latest_message_and_history_reach_recommender(self):
        class CaptureLLM:
            enabled = True
            prompts = []

            def complete_json(self, system, user, **kwargs):
                if "independent Critic" in system:
                    return {"issues": []}
                if "SHORTLIST:" not in user:
                    return {"intent": "recommend", "updates": [
                        {"field": "diet", "op": "set", "value": "vegetarian"},
                        {"field": "needs", "op": "set", "value": ["light"]},
                        {"field": "budget", "op": "set", "value": 200}]}
                self.prompts.append(user)
                return {"picks": []}  # use the deterministic recommendation

        llm = CaptureLLM()
        app = MoodMunch(settings=replace(get_settings(), llm_provider="openrouter"), db=Database(":memory:"),
                        llm=llm, weather_provider=fixture_weather)
        session = app.new_session("chat-test", "Pune")
        app.chat(session, "Suggest vegetarian comfort food")
        result = app.chat(session, "Something light instead, under 200")
        self.assertTrue(result.cards)
        self.assertIn('"latest_message": "Something light instead, under 200"', llm.prompts[-1])
        self.assertIn("Suggest vegetarian comfort food", llm.prompts[-1])
        self.assertEqual(session.ctx.diet, "vegetarian")
        self.assertEqual(session.ctx.budget, 200)

    def test_more_request_applies_model_constraints(self):
        from unittest.mock import Mock
        llm = Mock(enabled=True)
        llm.complete_json.side_effect = [
            {"intent": "more", "updates": [
                {"field": "diet", "op": "set", "value": "vegetarian"},
                {"field": "budget", "op": "set", "value": 200}]},
            {"picks": []},
            {"issues": []},
        ]
        app = MoodMunch(db=Database(":memory:"), llm=llm, weather_provider=fixture_weather)
        result = app.chat(app.new_session("more-test", "Pune"), "Show more vegetarian food under 200")
        self.assertTrue(result.cards)
        for card in result.cards:
            self.assertIn(app.catalog[card["id"]].diet, ("vegan", "vegetarian"))
            self.assertLessEqual(card["price"], 200)
