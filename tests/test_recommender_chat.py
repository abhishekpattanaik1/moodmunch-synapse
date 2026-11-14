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
                if "SHORTLIST:" not in user:
                    raise LLMError("Use the rule parser")
                self.prompts.append(user)
                return {"picks": []}  # use the deterministic recommendation

        llm = CaptureLLM()
        app = MoodMunch(settings=replace(get_settings(), llm_provider="mock"), db=Database(":memory:"),
                        llm=llm, weather_provider=fixture_weather)
        session = app.new_session("chat-test", "Pune")
        app.chat(session, "Suggest vegetarian comfort food")
        result = app.chat(session, "Something light instead, under 200")
        self.assertTrue(result.cards)
        self.assertIn('"latest_message": "Something light instead, under 200"', llm.prompts[-1])
        self.assertIn("Suggest vegetarian comfort food", llm.prompts[-1])
        self.assertEqual(session.ctx.diet, "vegetarian")
        self.assertEqual(session.ctx.budget, 200)

    def test_more_request_also_applies_chat_constraints(self):
        app = MoodMunch(settings=replace(get_settings(), llm_provider="mock"), db=Database(":memory:"),
                        weather_provider=fixture_weather)
        session = app.new_session("more-test", "Pune")
        app.chat(session, "Suggest food")
        result = app.chat(session, "Show more vegetarian food under 200")
        self.assertEqual(session.ctx.diet, "vegetarian")
        self.assertEqual(session.ctx.budget, 200)
        self.assertTrue(result.cards)
        for card in result.cards:
            self.assertIn(app.catalog[card["id"]].diet, ("vegan", "vegetarian"))
            self.assertLessEqual(card["price"], 200)
