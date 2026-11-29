"""Chat context reaches ranking and LLM explanations without losing constraints."""
import json
import unittest
from dataclasses import replace

from moodmunch.config import get_settings
from moodmunch.db import Database
from moodmunch.llm import LLMError
from moodmunch.service import MoodMunch
from moodmunch.weather import fixture_weather


class TestRecommenderChat(unittest.TestCase):
    def test_general_question_answers_without_touching_food_context(self):
        from unittest.mock import Mock

        llm = Mock(enabled=True)
        llm.complete_json.return_value = {
            "intent": "general_question", "answer": "Mars is called the Red Planet.",
            "updates": [{"field": "budget", "op": "clear"}],
        }
        weather = Mock()
        app = MoodMunch(db=Database(":memory:"), llm=llm, weather_provider=weather)
        session = app.new_session("general-knowledge", "Pune")
        session.ctx.budget = 200
        session.last_shown = ["masala_oats"]
        session.pending_order = {"dish_id": "masala_oats"}

        result = app.chat(session, "Which planet is known as the Red Planet?")

        self.assertEqual(result.reply, "Mars is called the Red Planet.")
        self.assertEqual(result.intent, "general_question")
        self.assertFalse(result.cards)
        self.assertIsNone(result.order)
        self.assertEqual(session.ctx.budget, 200)
        self.assertEqual(session.last_shown, ["masala_oats"])
        self.assertEqual(session.pending_order, {"dish_id": "masala_oats"})
        weather.assert_not_called()
        llm.complete_json.assert_called_once()

        llm.complete_json.return_value = {
            "intent": "general_question",
            "answer": "Rasgulla is a soft, spongy sweet made from chhena and cooked in sugar syrup.",
        }
        result = app.chat(session, "Do you know what rasgulla is?")
        self.assertIn("chhena", result.reply)
        self.assertFalse(result.cards)
        self.assertEqual(session.last_shown, ["masala_oats"])
        self.assertEqual(llm.complete_json.call_count, 2)

    def test_critic_gets_saved_favorite_status_from_the_current_user(self):
        from unittest.mock import Mock

        llm = Mock(enabled=True)
        llm.complete_json.side_effect = [
            {"intent": "recommend", "updates": []},
            {"picks": [
                {"id": "mango_lassi", "reason": "One of your saved favorites."},
                {"id": "mint_lime_soda", "reason": "A chilled lime drink."},
            ]},
            {"issues": []},
        ]
        app = MoodMunch(db=Database(":memory:"), llm=llm, weather_provider=fixture_weather)
        app.db.add_favorite("favorite-user", "mango_lassi")
        app.db.add_favorite("other-user", "mint_lime_soda")

        result = app.chat(app.new_session("favorite-user", "Hyderabad"), "Any refreshing suggestions?")

        self.assertEqual(result.outcome, "recommended")
        system, user = llm.complete_json.call_args.args
        self.assertIn("independent Critic", system)
        facts = json.loads(user)["candidates"]
        favorite_statuses = {row["dish"]["id"]: row["is_saved_favorite"] for row in facts}
        self.assertTrue(favorite_statuses["mango_lassi"])
        self.assertFalse(favorite_statuses["mint_lime_soda"])

    def test_one_model_pick_is_completed_with_eligible_dishes(self):
        from unittest.mock import Mock

        llm = Mock(enabled=True)
        llm.complete_json.side_effect = [
            {"intent": "recommend", "updates": [{"field": "item_type", "op": "set", "value": "drink"}]},
            {"picks": [{"id": "mango_lassi", "reason": "A chilled mango drink."}]},
            {"issues": []},
        ]
        app = MoodMunch(db=Database(":memory:"), llm=llm, weather_provider=fixture_weather)
        session = app.new_session("multiple-picks", "Hyderabad")
        session.ctx.budget = 150

        result = app.chat(session, "What can I drink?")

        ids = [card["id"] for card in result.cards]
        self.assertEqual(ids[0], "mango_lassi")
        self.assertEqual(set(ids), {"mango_lassi", "mint_lime_soda", "cold_coffee"})
        self.assertEqual(len(ids), 3)
        self.assertEqual(session.last_shown, ids)
        review = json.loads(llm.complete_json.call_args.args[1])
        self.assertEqual([row["dish"]["id"] for row in review["candidates"]], ids)

    def test_invalid_pick_format_uses_catalog_fallback(self):
        from unittest.mock import Mock
        from moodmunch.agents.recommender import recommend
        from moodmunch.catalog import load_catalog
        from moodmunch.schemas import UserContext

        catalog = load_catalog()
        llm = Mock(enabled=True)
        llm.complete_json.return_value = {"picks": [{"id": 123, "reason": "Try this."}]}
        result = recommend(catalog, UserContext(), None, [], {}, llm)

        self.assertFalse(result["used_llm"])
        self.assertEqual(result["llm_error"], "Recommender returned an invalid response format")
        self.assertEqual(len(result["candidates"]), 3)
        self.assertTrue(all(pick["id"] in catalog for pick in result["candidates"]))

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
        shortlist = payload.split("\nSHORTLIST: ", 1)[1].split("\nCHAT: ", 1)[0]
        facts = {row["id"]: row for row in json.loads(shortlist)}
        self.assertEqual(facts.keys(), cat.keys())
        for dish in cat.values():
            self.assertEqual(facts[dish.id]["ingredients"], dish.ingredients)
            self.assertEqual(facts[dish.id]["description"], dish.description)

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

    def test_show_more_uses_existing_constraints_and_excludes_previous_picks(self):
        from unittest.mock import Mock

        llm = Mock(enabled=True)
        llm.complete_json.side_effect = [
            {"intent": "more", "updates": []},
            LLMError("provider unavailable"),
            {"picks": [{"id": "pani_puri", "reason": "A vegan snack."}]},
        ]
        app = MoodMunch(db=Database(":memory:"), llm=llm, weather_provider=fixture_weather)
        session = app.new_session("show-more-test", "Pune")
        session.ctx.diet = "vegan"
        session.ctx.budget = 200
        session.last_shown = ["masala_oats", "watermelon_salad"]
        previous = set(session.last_shown)

        result = app.chat(session, "Show more!")

        self.assertTrue(result.cards)
        self.assertEqual(result.outcome, "recommended")
        self.assertEqual(session.ctx.diet, "vegan")
        self.assertEqual(session.ctx.budget, 200)
        self.assertTrue(previous.isdisjoint(card["id"] for card in result.cards))
        for card in result.cards:
            self.assertEqual(app.catalog[card["id"]].diet, "vegan")
            self.assertLessEqual(card["price"], 200)
        self.assertIn("Dialogue agent", llm.complete_json.call_args_list[0].args[0])

    def test_spicier_follow_up_uses_dialogue_and_keeps_constraints(self):
        from unittest.mock import Mock

        llm = Mock(enabled=True)
        llm.complete_json.side_effect = [
            {"intent": "more", "updates": [{"field": "needs", "op": "add", "value": "spicy"}]},
            LLMError("unavailable"),
            {"picks": [{"id": "vada_pav", "reason": "A spicier option."}]},
        ]
        app = MoodMunch(db=Database(":memory:"), llm=llm, weather_provider=fixture_weather)
        session = app.new_session("spicy-follow-up", "Pune")
        session.ctx.diet = "vegan"
        session.ctx.budget = 250
        session.ctx.max_spice = 2
        session.last_shown = ["masala_oats", "watermelon_salad"]
        previous = set(session.last_shown)

        result = app.chat(session, "Something with more heat")

        self.assertIn("Dialogue agent", llm.complete_json.call_args_list[0].args[0])
        self.assertEqual(result.outcome, "recommended")
        self.assertIn("spicy", session.ctx.needs)
        self.assertEqual(session.ctx.max_spice, 2)
        self.assertTrue(previous.isdisjoint(card["id"] for card in result.cards))
        for card in result.cards:
            self.assertEqual(app.catalog[card["id"]].diet, "vegan")
            self.assertLessEqual(app.catalog[card["id"]].spice, 2)
            self.assertLessEqual(card["price"], 250)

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
