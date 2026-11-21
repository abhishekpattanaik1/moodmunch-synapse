"""Dietary constraints derived from model responses are enforced in code."""
import unittest
from unittest.mock import Mock
from moodmunch.db import Database
from moodmunch.service import MoodMunch
from moodmunch.weather import fixture_weather

class TestModelDietConstraints(unittest.TestCase):
    def test_vegetarian_model_update_excludes_egg(self):
        llm = Mock(enabled=True)
        llm.complete_json.side_effect = [
            {"intent": "recommend", "updates": [{"field": "diet", "op": "set", "value": "vegetarian"}]},
            {"picks": []},
            {"issues": []},
        ]
        app = MoodMunch(db=Database(":memory:"), llm=llm, weather_provider=fixture_weather)
        result = app.chat(app.new_session("diet", "Pune"), "Vegetarian food, no eggs")
        self.assertTrue(result.cards)
        for card in result.cards:
            dish = app.catalog[card["id"]]
            self.assertIn(dish.diet, ("vegetarian", "vegan"))
            self.assertNotIn("egg", dish.allergens)
