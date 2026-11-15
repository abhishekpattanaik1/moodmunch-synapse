"""Vegetarian constraints must survive typos, egg complaints and LLM handoffs."""
import unittest

from moodmunch.agents.dialogue import parse_message, rule_parse
from moodmunch.catalog import load_catalog
from moodmunch.db import Database
from moodmunch.schemas import Session, UserContext
from moodmunch.service import MoodMunch
from moodmunch.weather import fixture_weather


class TestVegetarianRequests(unittest.TestCase):
    def test_vegetarian_requests_and_egg_complaints(self):
        for text in ("Suggest vegeterian food", "Suggest vegitarian food", "Suggest veg food",
                     "I said vegetarian food, why egg?", "I'm vegetarian, no eggs",
                     "I'm vegetarian and don't eat eggs", "vegetarian food without egg"):
            with self.subTest(text=text):
                diets = [u.value for u in rule_parse(text).updates if u.field == "diet" and u.op == "set"]
                self.assertEqual(diets, ["vegetarian"])

    def test_explicit_egg_permission_still_works(self):
        for text in ("vegetarian with eggs", "vegetarian + eggs", "I'm eggetarian"):
            with self.subTest(text=text):
                self.assertIn("eggetarian", [u.value for u in rule_parse(text).updates if u.field == "diet"])

    def test_llm_cannot_drop_explicit_diet(self):
        class BadParser:
            enabled = True

            def complete_json(self, *args, **kwargs):
                return {"intent": "recommend", "updates": [{"field": "diet", "op": "set", "value": "eggetarian"}]}

        parsed = parse_message("Suggest vegetarian food", Session("s", "u", UserContext()), load_catalog(), BadParser())
        self.assertEqual([u.value for u in parsed.updates if u.field == "diet"], ["vegetarian"])

    def test_multiturn_typo_and_egg_complaint_exclude_egg(self):
        from dataclasses import replace
        from moodmunch.config import get_settings
        app = MoodMunch(settings=replace(get_settings(), llm_provider="mock"),
                        db=Database(":memory:"), weather_provider=fixture_weather)
        session = app.new_session("diet-test", "Pune")
        app.chat(session, "Suggest food")
        for text in ("Suggest vegeterian food", "I said vegetarian food, why egg?", "show more"):
            result = app.chat(session, text)
            self.assertEqual(session.ctx.diet, "vegetarian")
            self.assertTrue(result.cards)
            for card in result.cards:
                dish = app.catalog[card["id"]]
                self.assertIn(dish.diet, ("vegetarian", "vegan"))
                self.assertNotIn("egg", dish.allergens)
