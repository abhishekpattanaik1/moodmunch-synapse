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
    def test_dialogue_preserves_open_ended_preferences_and_cuisines(self):
        parsed=_validate_llm({'intent':'recommend','updates':[
            {'field':'needs','op':'set','value':['nostalgic monsoon evening','easy to eat during a meeting']},
            {'field':'wants','op':'set','value':['a savoury breakfast with contrasting textures']},
            {'field':'cuisines','op':'set','value':['Peruvian Nikkei']}]})
        values={u.field:u.value for u in parsed.updates}
        self.assertEqual(values['needs'],['nostalgic monsoon evening','easy to eat during a meeting'])
        self.assertEqual(values['cuisines'],['Peruvian Nikkei'])

    def test_unknown_model_action_requests_repair_instead_of_disappearing(self):
        with self.assertRaises(ValueError):
            _validate_llm({'intent':'invented_action','updates':[]})

    def test_reported_filters_allow_drinks_without_relaxing_budget(self):
        from moodmunch.filters import relaxation_hints
        ctx=UserContext(item_type='drink',serving_temperature='cold',diet='non_veg',
                        allergies=['egg'],dislikes=['fish','chicken'],budget=300,max_spice=0)
        cat=load_catalog()
        self.assertEqual({d.id for d in eligible_dishes(cat,ctx)}, {'mango_lassi','cold_coffee','mint_lime_soda'})
        self.assertEqual(relaxation_hints(cat,ctx,None), [])

    def test_budget_hint_requires_a_real_budget_conflict(self):
        from moodmunch.filters import relaxation_hints
        ctx=UserContext(item_type='drink',serving_temperature='cold',budget=50,max_spice=0)
        hints=relaxation_hints(load_catalog(),ctx,None)
        self.assertEqual(len(hints),1)
        self.assertIn('₹50 budget',hints[0])

    def test_diet_permission_does_not_invent_explicit_meat_request(self):
        parsed=_validate_llm({'intent':'recommend','updates':[
            {'field':'diet','op':'set','value':'non_veg'},
            {'field':'item_type','op':'set','value':'drink'}]})
        self.assertFalse(any(u.field=='requested_diet' for u in parsed.updates))

    def test_review_failure_does_not_claim_filters_have_no_matches(self):
        from unittest.mock import patch
        from moodmunch.agents.critic import Verdict
        llm=Mock(enabled=True)
        llm.complete_json.side_effect=lambda *a,**k: {'intent':'recommend','updates':[]} if 'Dialogue' in a[0] else {'picks':[]}
        app=MoodMunch(db=Database(':memory:'),llm=llm,weather_provider=fixture_weather)
        session=app.new_session('review-failure','Pune')
        session.ctx.item_type='drink';session.ctx.serving_temperature='cold'
        with patch('moodmunch.graph.critic_agent.review',return_value=Verdict(
                ok=False,issues=[{'code':'unsupported_claim'}],flagged_ids=[])):
            result=app.chat(session,'Suggest cold drinks')
        self.assertIn("trouble finding a suitable recommendation",result.reply)
        self.assertNotIn('Relaxing',result.reply)

    def test_cold_drinks_exclude_food_and_hot_drink_combos(self):
        cat=load_catalog();ctx=UserContext(item_type='drink',serving_temperature='cold')
        for city in ('Pune','Shimla','Chennai'):
            pool=eligible_dishes(cat,ctx,fixture_weather(city))
            self.assertEqual({d.id for d in pool},{'mango_lassi','cold_coffee','mint_lime_soda'})
            picks=deterministic_candidates(cat,ctx,fixture_weather(city),[],{})
            self.assertEqual({c['id'] for c in picks},{d.id for d in pool})
            self.assertTrue(all(cat[c['id']].item_type=='drink' for c in picks))

    def test_no_matching_drink_does_not_return_food(self):
        ctx=UserContext(item_type='drink',serving_temperature='cold',diet='vegan')
        catalog = load_catalog()
        self.assertEqual({d.id for d in eligible_dishes(catalog,ctx)}, {'mint_lime_soda'})
        ctx.budget = 100
        self.assertEqual(eligible_dishes(catalog,ctx),[])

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
