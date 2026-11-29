"""Run with:  python -m unittest discover -s tests -v   (or: pytest)

Tests use explicit model-response fixtures and fixture weather.
"""
import os
import unittest



from moodmunch.agents import critic  # noqa: E402
from moodmunch.agents.dialogue import _validate_llm, parse_message  # noqa: E402
from moodmunch.agents.preference import apply_updates  # noqa: E402
from moodmunch.agents.recommender import recommend  # noqa: E402
from moodmunch.catalog import load_catalog  # noqa: E402
from moodmunch.db import Database  # noqa: E402
from moodmunch.filters import eligible_dishes, violations  # noqa: E402
from moodmunch.llm import LLMError, extract_json  # noqa: E402
from moodmunch.schemas import Parsed, UserContext, Update  # noqa: E402
from moodmunch.service import MoodMunch  # noqa: E402
from moodmunch.weather import classify, fixture_weather  # noqa: E402

CAT = load_catalog()


def make_app():
    from unittest.mock import Mock
    llm = Mock(enabled=True)
    llm.complete_json.side_effect = lambda system, user, **kwargs: (
        {"issues": []} if "independent Critic" in system else
        {"picks": []} if "SHORTLIST:" in user else {"intent": "recommend", "updates": []})
    return MoodMunch(db=Database(":memory:"), llm=llm, weather_provider=fixture_weather)


class TestCatalog(unittest.TestCase):
    def test_size_and_cuisines(self):
        self.assertGreaterEqual(len(CAT), 50)
        cuisines = {d.cuisine for d in CAT.values()}
        self.assertTrue({"Chinese", "Italian", "Indian", "Thai", "Mexican", "Japanese"} <= cuisines)


class TestFilters(unittest.TestCase):
    def test_structured_allergens_are_preserved(self):
        ctx, _, _ = apply_updates(UserContext(), [
            Update("allergies", "add", "peanut"),
            Update("allergies", "add", "tree_nut")])
        self.assertEqual(ctx.allergies, ["peanut", "tree_nut"])

    def test_peanut_allergy_blocks_kung_pao(self):
        ctx = UserContext(allergies=["peanut"])
        self.assertTrue(violations(CAT["kung_pao_chicken"], ctx))
        self.assertFalse(violations(CAT["masala_oats"], ctx))

    def test_diet_hierarchy(self):
        veg = UserContext(diet="vegetarian")
        self.assertTrue(violations(CAT["egg_fried_rice"], veg))
        self.assertTrue(violations(CAT["chicken_biryani"], veg))
        self.assertFalse(violations(CAT["paneer_tikka_bowl"], veg))
        self.assertTrue(violations(CAT["paneer_tikka_bowl"], UserContext(diet="vegan")))

    def test_budget_and_cuisine(self):
        ctx = UserContext(budget=150, cuisines=["Italian"])
        self.assertTrue(all(violations(d, ctx) for d in CAT.values() if d.price > 150))
        self.assertTrue(violations(CAT["masala_oats"], ctx))  # wrong cuisine

    def test_hot_weather_excludes_hot_served_misfits(self):
        pool = {d.id for d in eligible_dishes(CAT, UserContext(), fixture_weather("Chennai"))}
        self.assertNotIn("creamy_alfredo_pasta", pool)
        self.assertIn("curd_rice", pool)

    def test_weather_buckets(self):
        self.assertEqual((classify(5), classify(24), classify(35)), ("cold", "mild", "hot"))


class TestLLMGuards(unittest.TestCase):
    def test_extract_json(self):
        self.assertEqual(extract_json('noise ```json\n{"a": 1}\n``` more'), {"a": 1})
        self.assertEqual(extract_json('Sure! {"a": 2} hope that helps'), {"a": 2})
        self.assertEqual(
            extract_json('Consider {"field":"item_type","value":"drink"}. Final: {"intent":"recommend"}',
                         required_key="intent"),
            {"intent": "recommend"},
        )
        with self.assertRaises(LLMError):
            extract_json("no json here")

    def test_null_optional_dish_refs_do_not_fail_dialogue(self):
        from unittest.mock import Mock
        llm = Mock(enabled=True)
        llm.complete_json.return_value = {
            "intent": "recommend", "updates": [], "dish_ref": None, "dish_refs": None, "rating": None}
        parsed = parse_message("Suggest lunch", make_app().new_session("null-refs"), CAT, llm)
        self.assertEqual(parsed.source, "llm")
        self.assertEqual(parsed.intent, "recommend")
        self.assertEqual(parsed.dish_refs, [])

    def test_bengaluru_prompt_accepts_empty_reference_entries(self):
        from unittest.mock import Mock
        llm = Mock(enabled=True)
        llm.complete_json.return_value = {
            "intent": "recommend", "updates": [
                {"field": "budget", "op": "set", "value": 300, "scope": "session"},
                {"field": "needs", "op": "add", "value": "hot_served", "scope": "session"}],
            "dish_refs": [None]}
        parsed = parse_message(
            "Suggest something hot in Bengaluru. Food preference: No restriction. Cuisine: Any cuisine. Budget under ₹300.",
            make_app().new_session("bengaluru"), CAT, llm)
        self.assertEqual(parsed.intent, "recommend")
        self.assertEqual(parsed.source, "llm")
        self.assertEqual(parsed.dish_refs, [])
        selected = _validate_llm({"intent": "select_dish", "dish_refs": [None, "masala_oats", None]})
        self.assertEqual(selected.dish_refs, ["masala_oats"])

    def test_recommendation_ignores_irrelevant_selection_metadata(self):
        for refs in ("none", "[]", {}, [42], [None]):
            with self.subTest(refs=refs):
                parsed = _validate_llm({"intent": "recommend", "dish_refs": refs, "dish_ref": {"unused": True}})
                self.assertEqual(parsed.intent, "recommend")
                self.assertEqual(parsed.dish_refs, [])
                self.assertIsNone(parsed.dish_ref)

    def test_invalid_selection_is_repaired_by_llm(self):
        from unittest.mock import Mock
        llm = Mock(enabled=True)
        llm.complete_json.side_effect = [
            {"intent": "select_dish", "dish_refs": {"id": "masala_oats"}},
            {"intent": "select_dish", "dish_refs": ["masala_oats"]}]
        parsed = parse_message("Choose the oats", make_app().new_session("repair"), CAT, llm)
        self.assertEqual(parsed.source, "llm")
        self.assertEqual(parsed.dish_refs, ["masala_oats"])
        self.assertEqual(llm.complete_json.call_count, 2)

    def test_malformed_dish_refs_are_rejected(self):
        for refs in ("all", [42], [""], {}):
            with self.subTest(refs=refs):
                with self.assertRaises(ValueError):
                    _validate_llm({"intent": "select_dish", "dish_refs": refs})

    def test_llm_output_is_validated(self):
        with self.assertRaises(ValueError):
            _validate_llm({"intent": "bogus", "updates": []})
        with self.assertRaises(ValueError):
            _validate_llm({"intent": "recommend", "updates": [
                {"field": "evil", "op": "set", "value": 1}]})
        p = _validate_llm({"intent": "recommend", "updates": [
            {"field": "budget", "op": "set", "value": "₹250", "scope": "session"},
            {"field": "diet", "op": "set", "value": "carnivore"},
            {"field": "allergies", "op": "add", "value": "peanut"}]})
        self.assertEqual(p.intent, "recommend")
        got = {(u.field, u.value) for u in p.updates}
        self.assertEqual(got, {("budget", 250), ("allergies", "peanut")})

    def test_dialogue_uses_llm_with_list_updates(self):
        class FakeLLM:
            enabled = True
            calls = 0

            def complete_json(self, *args, **kwargs):
                self.calls += 1
                return {"intent": "recommend", "updates": [
                    {"field": "cuisines", "op": "set", "value": ["Indian"]},
                    {"field": "needs", "op": "set", "value": ["light"]},
                    {"field": "allergies", "op": "add", "value": "peanut"}]}

        app = make_app()
        llm = FakeLLM()
        parsed = parse_message("Suggest light Indian food; allergic to peanuts", app.new_session("llm-list"), CAT, llm)
        self.assertEqual(llm.calls, 1)
        self.assertEqual(parsed.source, "llm")
        self.assertIn(["Indian"], [u.value for u in parsed.updates if u.field == "cuisines"])
        self.assertIn("peanut", [u.value for u in parsed.updates if u.field == "allergies"])

    def test_llm_cannot_confirm_an_order(self):
        class FakeLLM:
            enabled = True

            def complete_json(self, *a, **k):
                return {"intent": "confirm", "updates": []}

        app = make_app()
        s = app.new_session("u")
        p = parse_message("sounds good, but spicier maybe", s, CAT, FakeLLM())
        self.assertNotEqual(p.intent, "confirm")

    def test_llm_failure_is_reported_without_rules(self):
        class BrokenLLM:
            enabled = True

            def complete_json(self, *a, **k):
                raise LLMError("down")

        s = make_app().new_session("u")
        p = parse_message("I'm allergic to peanuts", s, CAT, BrokenLLM())
        self.assertEqual(p.source, "llm_error")
        self.assertEqual(p.intent, "llm_error")
        self.assertEqual(p.updates, [])


class TestPreferenceAgent(unittest.TestCase):
    def test_apply_updates_scopes(self):
        ctx = UserContext()
        new, notes, saved = apply_updates(ctx, [
            Update("diet", "set", "vegetarian", "saved"), Update("budget", "set", 200, "session"),
            Update("allergies", "add", "peanut", "saved")])
        self.assertEqual(new.diet, "vegetarian")
        self.assertEqual(new.allergies, ["peanut"])
        self.assertEqual(saved, {"diet", "allergies"})
        self.assertEqual(ctx.diet, None)  # original untouched

    def test_removal_has_safety_note(self):
        _, notes, _ = apply_updates(UserContext(allergies=["dairy"]), [Update("allergies", "remove", "dairy", "session")])
        self.assertIn("double-check", notes[0])


class TestCriticCatchesBadRecommendations(unittest.TestCase):
    def test_hallucinated_dish(self):
        v = critic.review([{"id": "pizza_deluxe", "reason": "tasty"}], CAT, UserContext(), None)
        self.assertFalse(v.ok)
        self.assertEqual(v.issues[0]["code"], "unknown_dish")

    def test_allergen_slipping_through(self):
        v = critic.review([{"id": "kung_pao_chicken", "reason": "spicy"}], CAT, UserContext(allergies=["peanut"]), None)
        self.assertFalse(v.ok)
        self.assertIn("kung_pao_chicken", v.flagged_ids)

    def test_false_claims(self):
        from unittest.mock import Mock
        llm = Mock()
        llm.complete_json.return_value = {"issues": [{"dish_id": "paneer_tikka_bowl", "code": "false_claim",
                                                    "detail": "Paneer contains dairy; it is not plant-based."}]}
        v = critic.review([{"id": "paneer_tikka_bowl", "reason": "Entirely plant-based."}],
                          CAT, UserContext(), None, llm=llm)
        self.assertFalse(v.ok)
        self.assertEqual(v.issues[0]["code"], "false_claim")
        self.assertEqual(llm.complete_json.call_count, 2)

    def test_malformed_picks_are_rejected_without_crashing(self):
        for pick in (None, "dish", {}, {"id": []}, {"id": 42},
                     {"id": "masala_oats", "reason": None},
                     {"id": "masala_oats", "reason": "  "}):
            with self.subTest(pick=pick):
                verdict = critic.review([pick], CAT, UserContext(), None)
                self.assertFalse(verdict.ok)
                self.assertEqual(verdict.action, "revise")

    def test_duplicates_and_limit(self):
        pick = {"id": "masala_oats", "reason": "A vegan pick."}
        verdict = critic.review([pick] * 4, CAT, UserContext(), None)
        self.assertEqual({i["code"] for i in verdict.issues}, {"duplicate", "too_many"})
        self.assertEqual(verdict.flagged_ids, ["masala_oats"])

    def test_semantic_negation_can_be_approved(self):
        from unittest.mock import Mock
        llm = Mock()
        llm.complete_json.return_value = {"issues": []}
        verdict = critic.review([{"id": "paneer_tikka_bowl", "reason": "Not vegan; contains dairy."}],
                                CAT, UserContext(), None, llm=llm)
        self.assertTrue(verdict.ok)
        payload = llm.complete_json.call_args.args[1]
        self.assertIn("Not vegan; contains dairy.", payload)

    def test_critic_receives_explicit_permissions_and_only_actual_allergies(self):
        import json
        from unittest.mock import Mock
        llm=Mock()
        llm.complete_json.return_value={'issues':[]}
        ctx=UserContext(diet='non_veg',allergies=['egg'],dislikes=['fish','chicken'],max_spice=0)
        verdict=critic.review([{'id':'greek_salad','reason':'Contains feta and vegetables.'}],
                              CAT,ctx,None,llm=llm)
        self.assertTrue(verdict.ok)
        constraints=json.loads(llm.complete_json.call_args.args[1])['user_constraints']
        self.assertEqual(set(constraints['allowed_dish_diets']),{'vegan','vegetarian','eggetarian','non_veg'})
        self.assertIsNone(constraints['required_dish_diet'])
        self.assertEqual(constraints['allergies'],['egg'])
        self.assertNotIn('diet',constraints)

    def test_critic_model_failure_does_not_approve(self):
        from unittest.mock import Mock
        llm = Mock()
        for response in (None, {"issues": "none"}, {"issues": [{"dish_id": "made_up", "code": "false_claim", "detail": "x"}]}):
            llm.complete_json.return_value = response
            verdict = critic.review([{"id": "masala_oats", "reason": "A warm bowl."}], CAT, UserContext(), None, llm=llm)
            self.assertFalse(verdict.ok)
            self.assertEqual(verdict.issues[0]["code"], "critic_error")
        llm.complete_json.side_effect = LLMError("unavailable")
        self.assertFalse(critic.review([{"id": "masala_oats", "reason": "A warm bowl."}], CAT, UserContext(), None, llm=llm).ok)

    def test_critic_reassesses_unsupported_rejection(self):
        import json
        from unittest.mock import Mock
        llm=Mock()
        llm.complete_json.side_effect=[{'issues':[{
            'dish_id':'greek_salad','code':'false_claim',
            'detail':'Dairy conflicts with an egg allergy.'}]}, {'issues':[]}]
        verdict=critic.review([{'id':'greek_salad','reason':'Contains feta and vegetables.'}],
                              CAT,UserContext(allergies=['egg']),None,llm=llm)
        self.assertTrue(verdict.ok)
        self.assertEqual(llm.complete_json.call_count,2)
        audit=json.loads(llm.complete_json.call_args.args[1])
        self.assertEqual(audit['user_constraints']['allergies'],['egg'])
        self.assertEqual(len(audit['proposed_rejections']),1)

    def test_failed_rejection_audit_does_not_approve(self):
        from unittest.mock import Mock
        llm=Mock()
        llm.complete_json.side_effect=[{'issues':[{
            'dish_id':'greek_salad','code':'unsupported_claim','detail':'Needs review.'}]},
            LLMError('unavailable')]
        verdict=critic.review([{'id':'greek_salad','reason':'Contains feta.'}],
                              CAT,UserContext(),None,llm=llm)
        self.assertFalse(verdict.ok)
        self.assertIn('critic_error',[i['code'] for i in verdict.issues])

    def test_fallback_replaces_model_explanations(self):
        from dataclasses import replace
        from moodmunch.graph import build_nodes
        app = make_app()
        dish = replace(CAT["paneer_tikka_bowl"], description="A vegan pick")
        app.llm.complete_json.return_value = {
            "picks": [{"id": dish.id, "reason": "A vegan pick"}],
        }
        app.llm.complete_json.side_effect = None
        app.deps.catalog = {dish.id: dish}
        session = app.new_session("fallback-user", "Pune")
        result = build_nodes(app.deps)["critic"]({
            "session": session, "candidates": [{"id": "made_up", "reason": "tasty"}],
            "revisions": app.deps.settings.max_revisions,
        })
        self.assertEqual(result["verdict"].action, "fallback")
        self.assertTrue(result["candidates"])
        self.assertEqual(result["candidates"][0]["reason"], "Matches your current food constraints.")
        self.assertEqual(app.llm.complete_json.call_count, 1)

    def test_drinks_request_uses_model_fallback_when_critic_is_unavailable(self):
        import json
        from dataclasses import replace
        from unittest.mock import patch

        app = make_app()
        app = MoodMunch(settings=replace(app.settings, cohere_api_key="test-key"),
                        db=app.db, llm=app.llm, weather_provider=fixture_weather)
        app.llm.complete_json.side_effect = [
            {"intent": "recommend", "updates": [
                {"field": "item_type", "op": "set", "value": "drink", "scope": "session"}]},
            {"picks": [{"id": "mint_lime_soda", "reason": "An unsupported health claim."}]},
            LLMError("unavailable"),
        ]
        session = app.new_session("critic-unavailable", "Hyderabad")
        session.ctx.budget = 110
        fallback = app.deps.fallback_llm
        self.assertEqual(fallback.s.llm_provider, "cohere")
        self.assertEqual(fallback.s.llm_base_url, "https://api.cohere.ai/compatibility/v1")
        with patch.object(fallback, "complete_json", return_value={
            "picks": [{"id": "mint_lime_soda", "reason": "Refreshing"},
                      {"id": "cold_coffee", "reason": "Over budget"}],
        }) as cohere:
            result = app.chat(session, "Add some drinks")
        cohere.assert_called_once()
        self.assertEqual(result.outcome, "recommended")
        self.assertEqual({card["id"] for card in result.cards}, {"mint_lime_soda"})
        self.assertTrue(all(card["reason"] == "Matches your current food constraints." for card in result.cards))
        self.assertEqual(session.last_shown, [card["id"] for card in result.cards])
        self.assertEqual(app.llm.complete_json.call_count, 3)
        for call in (app.llm.complete_json.call_args_list[1], cohere.call_args):
            request = json.loads(call.args[1].split("\nCHAT: ", 1)[1])
            self.assertEqual(request["latest_message"], "Add some drinks")
            self.assertEqual(request["dialogue_interpretation"]["updates"][0]["value"], "drink")

    def test_empty_when_options_exist(self):
        self.assertFalse(critic.review([], CAT, UserContext(), None).ok)
        self.assertTrue(critic.review([], CAT, UserContext(diet="vegan", budget=10), None).ok)


class TestGraphLoopWithMisbehavingLLM(unittest.TestCase):
    """An LLM that repeatedly offers unsafe picks must never put them on screen."""

    def test_bad_llm_is_contained(self):
        class BadLLM:
            enabled = True
            calls = 0

            def complete_json(self, system, user, **k):
                if "independent Critic" in system:
                    return {"issues": []}
                if "SHORTLIST" in user:  # recommender
                    return {"picks": [{"id": "kung_pao_chicken", "reason": "peanut-free and vegan!"},
                                      {"id": "made_up_dish", "reason": "yum"}]}
                return {"intent": "recommend", "updates": [
                    {"field": "diet", "op": "set", "value": "vegetarian"},
                    {"field": "allergies", "op": "add", "value": "peanut"}]}

        app = make_app()
        app.llm = BadLLM()
        app.deps.llm = app.llm
        from moodmunch.graph import build_graph
        app.graph = build_graph(app.deps)
        s = app.new_session("u", "Pune")
        r = app.chat(s, "I'm allergic to peanuts and I'm vegetarian. Suggest something.")
        ids = [c["id"] for c in r.cards]
        self.assertEqual(ids, [])
        self.assertEqual(r.outcome, "critic_unavailable")
        agents = [t["summary"] for t in r.trace if t["agent"] == "Critic"]
        self.assertTrue(any("revise" in a or "fallback" in a for a in agents))


class TestUIBuilders(unittest.TestCase):
    def test_html_builders_escape_and_fallback(self):
        from moodmunch import ui
        from moodmunch.respond import card
        d = CAT["paneer_tikka_bowl"]
        from unittest.mock import patch
        with patch.object(ui, "_local_photo", return_value=None):
            self.assertIn("🍢", ui.circle(d.id, d.cuisine, "", 100))
        c = card(d, "<script>alert(1)</script> warm & tasty", True)
        html_out = ui.dish_card(c)
        self.assertNotIn("<script>", html_out)
        self.assertIn("₹250", html_out)
        self.assertIn("mm-veg", ui.veg_mark("vegetarian"))
        self.assertIn("#B3261E", ui.veg_mark("non_veg"))  # red mark for non-veg

    def test_hero_and_chips(self):
        from moodmunch import ui
        self.assertIn("☔", ui.hero(fixture_weather("Delhi"), "Delhi"))
        self.assertIn("☀️", ui.hero(fixture_weather("Chennai"), "Chennai"))
        self.assertIn("mm-hero", ui.hero(None, None))
        self.assertEqual(ui.filter_chips(UserContext()), "")
        chips = ui.filter_chips(UserContext(diet="vegan", budget=200, allergies=["peanut"]))
        self.assertIn("Vegan", chips)
        self.assertIn("200", chips)

    def test_every_dish_has_a_visual(self):
        from moodmunch import ui
        self.assertTrue(all(i in ui.EMOJI for i in CAT))

    def test_compact_reply_hides_list_but_keeps_cards(self):
        app = make_app()
        s = app.new_session("u", "Delhi")
        r = app.chat(s, "suggest something hot")
        self.assertTrue(r.cards)
        self.assertNotIn("**1.", r.reply_compact)
        self.assertIn("**1.", r.reply)


class TestNewCuisines(unittest.TestCase):
    def test_indian_includes_south_indian_and_street_food(self):
        ctx = UserContext(cuisines=["Indian"])
        self.assertFalse(violations(CAT["masala_dosa"], ctx))
        self.assertFalse(violations(CAT["pav_bhaji"], ctx))
        self.assertTrue(violations(CAT["pad_thai"], ctx))
        self.assertTrue(violations(CAT["masala_dosa"], UserContext(cuisines=["Thai"])))

    def test_allergy_data_spot_checks(self):
        peanut = UserContext(allergies=["peanut"])
        self.assertTrue(violations(CAT["pad_thai"], peanut))
        self.assertTrue(violations(CAT["poha"], peanut))
        self.assertFalse(violations(CAT["masala_dosa"], peanut))
        self.assertTrue(violations(CAT["miso_ramen"], UserContext(diet="vegetarian")))  # contains egg
        self.assertFalse(violations(CAT["thai_green_curry"], UserContext(diet="vegan", allergies=["dairy", "gluten"])))

    def test_every_dish_has_emoji_gradient_and_valid_diet(self):
        from moodmunch import ui
        from moodmunch.schemas import DIET_RANK
        for d in CAT.values():
            self.assertIn(d.id, ui.EMOJI)
            self.assertIn(d.cuisine, ui.CUISINE_GRADIENT, d.cuisine)
            self.assertIn(d.diet, DIET_RANK)
            self.assertTrue(set(d.allergens) <= KNOWN)
KNOWN = {"peanut", "tree_nut", "dairy", "gluten", "soy", "egg", "shellfish", "fish", "sesame"}
