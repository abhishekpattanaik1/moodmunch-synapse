"""Category and serving-temperature requests constrain every recommendation path."""
import unittest
from unittest.mock import Mock
from moodmunch.agents.dialogue import _validate_llm
from moodmunch.agents.recommender import deterministic_candidates
from moodmunch.agents.critic import review
from moodmunch.catalog import load_catalog
from moodmunch.db import Database
from moodmunch.filters import eligible_dishes
from moodmunch.schemas import UserContext
from moodmunch.service import MoodMunch
from moodmunch.weather import fixture_weather

class TestDrinkRequests(unittest.TestCase):
    def test_cold_drinks_exclude_food_and_hot_drink_combos(self):
        cat=load_catalog();ctx=UserContext(item_type='drink',serving_temperature='cold')
        for city in ('Pune','Shimla','Chennai'):
            pool=eligible_dishes(cat,ctx,fixture_weather(city))
            self.assertEqual({d.id for d in pool},{'mango_lassi','cold_coffee'})
            picks=deterministic_candidates(cat,ctx,fixture_weather(city),[],{})
            self.assertEqual(len(picks),2)  # never pad the list with food
            self.assertTrue(all(cat[c['id']].item_type=='drink' for c in picks))

    def test_no_matching_drink_does_not_return_food(self):
        ctx=UserContext(item_type='drink',serving_temperature='cold',diet='vegan')
        self.assertEqual(eligible_dishes(load_catalog(),ctx),[])

    def test_critic_rejects_food_for_drink_request(self):
        ctx=UserContext(item_type='drink',serving_temperature='cold')
        verdict=review([{'id':'watermelon_salad','reason':'Refreshing.'}],load_catalog(),ctx,None)
        self.assertFalse(verdict.ok)
        self.assertIn('item_type',[i['code'] for i in verdict.issues])

    def test_chat_updates_category_and_temperature_before_ranking(self):
        llm=Mock(enabled=True)
        llm.complete_json.side_effect=[
            {'intent':'recommend','updates':[
                {'field':'item_type','op':'set','value':'drink'},
                {'field':'serving_temperature','op':'set','value':'cold'},
                {'field':'cuisines','op':'clear'}]},
            {'picks':[]},{'issues':[]}]
        app=MoodMunch(db=Database(':memory:'),llm=llm,weather_provider=fixture_weather)
        session=app.new_session('drink-test','Pune');session.ctx.cuisines=['Italian']
        result=app.chat(session,'I would like cool drinks instead')
        self.assertEqual(session.ctx.item_type,'drink')
        self.assertEqual(session.ctx.serving_temperature,'cold')
        self.assertTrue(result.cards)
        self.assertTrue(all(app.catalog[c['id']].item_type=='drink' for c in result.cards))

    def test_invalid_model_category_is_rejected(self):
        for field,value in (("item_type","anything"),("serving_temperature","winter")):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    _validate_llm({'intent':'recommend','updates':[{'field':field,'op':'set','value':value}]})

    def test_category_switch_clears_stale_cuisine_and_temperature(self):
        from moodmunch.agents.preference import apply_updates
        from moodmunch.schemas import Update
        ctx=UserContext(item_type='food',cuisines=['Italian'],serving_temperature='hot')
        new,_,_=apply_updates(ctx,[Update('item_type','set','drink'),Update('serving_temperature','set','cold')])
        self.assertEqual(new.cuisines,[])
        self.assertEqual(new.serving_temperature,'cold')

    def test_model_drink_ids_are_not_discarded_before_ranking(self):
        from moodmunch.agents.dialogue import parse_message
        from moodmunch.schemas import Session
        llm=Mock(enabled=True)
        llm.complete_json.return_value={'intent':'recommend','updates':[],
            'dish_refs':[{'id':'mango_lassi'},{'id':'cold_coffee'}]}
        parsed=parse_message('Suggest cool drinks',Session('s','u',UserContext()),load_catalog(),llm)
        updates={u.field:u.value for u in parsed.updates}
        self.assertEqual(updates['item_type'],'drink')
        self.assertEqual(updates['serving_temperature'],'cold')
