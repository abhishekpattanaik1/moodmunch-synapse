"""Chat context reaches ranking and LLM explanations without losing constraints."""
import unittest
from dataclasses import replace

from moodmunch.config import get_settings
from moodmunch.db import Database
from moodmunch.llm import LLMError
from moodmunch.service import MoodMunch
from moodmunch.weather import fixture_weather


class TestRecommenderChat(unittest.TestCase):
    def test_llm_can_consider_matches_outside_tag_ranked_top_six(self):
        from unittest.mock import Mock
        from moodmunch.agents.recommender import recommend
        from moodmunch.catalog import load_catalog
        from moodmunch.schemas import UserContext
        cat=load_catalog()
        llm=Mock(enabled=True)
        llm.complete_json.return_value={'picks':[]}
        recommend(cat,UserContext(needs=['contrasting textures']),None,[],{},llm,
                  message='Something with contrasting textures')
        payload=llm.complete_json.call_args.args[1]
        for dish in cat.values():
            self.assertIn("'id': '"+dish.id+"'",payload)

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

    def test_nonveg_lunch_replaces_previous_cold_drinks_request(self):
        from unittest.mock import Mock
        llm=Mock(enabled=True)
        # This is the actual shape returned by the model for the reported request.
        llm.complete_json.side_effect=[
            {'intent':'recommend','updates':[
                {'field':'item_type','op':'set','value':'food'},
                {'field':'requested_diet','op':'set','value':'non_veg'},
                {'field':'diet','op':'set','value':'non_veg'}]},
            {'picks':[]},{'issues':[]}]
        app=MoodMunch(db=Database(':memory:'),llm=llm,weather_provider=fixture_weather)
        session=app.new_session('lunch','Pune')
        session.ctx.item_type='drink';session.ctx.serving_temperature='cold'
        session.ctx.cuisines=['Italian'];session.ctx.budget=300
        result=app.chat(session,'Suggest some non veg meal for lunch')
        self.assertTrue(result.cards)
        self.assertEqual(session.ctx.item_type,'food')
        self.assertEqual(session.ctx.requested_diet,'non_veg')
        self.assertIsNone(session.ctx.serving_temperature)
        self.assertEqual(session.ctx.budget,300)
        self.assertTrue(all(app.catalog[c['id']].diet=='non_veg' for c in result.cards))

    def test_ambiguous_chat_uses_model_question(self):
        import json
        from unittest.mock import Mock
        llm=Mock(enabled=True)
        llm.complete_json.return_value={'intent':'clarify','updates':[],
            'clarification':'Do you mean the lassi or the coffee?'}
        app=MoodMunch(db=Database(':memory:'),llm=llm,weather_provider=fixture_weather)
        session=app.new_session('question','Pune')
        result=app.chat(session,'Change that one')
        self.assertIn('Do you mean the lassi or the coffee?',result.reply)
        sent=json.loads(llm.complete_json.call_args.args[1])
        self.assertEqual(sent['latest_message'],'Change that one')
        self.assertEqual(sent['recent_conversation'],[])
