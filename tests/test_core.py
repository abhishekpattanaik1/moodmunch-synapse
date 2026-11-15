"""Run with:  python -m unittest discover -s tests -v   (or: pytest)

All tests run offline: rules-only mode (no LLM) and fixture weather.
"""
import os
import unittest

os.environ.setdefault("LLM_PROVIDER", "mock")

from eval.run_eval import SCENARIOS, run_multi  # noqa: E402
from moodmunch.agents import critic  # noqa: E402
from moodmunch.agents.dialogue import _validate_llm, parse_message, resolve_dish_ref, rule_parse  # noqa: E402
from moodmunch.agents.preference import apply_updates  # noqa: E402
from moodmunch.agents.recommender import recommend  # noqa: E402
from moodmunch.catalog import load_catalog  # noqa: E402
from moodmunch.db import Database  # noqa: E402
from moodmunch.filters import canonicalize_allergens, eligible_dishes, violations  # noqa: E402
from moodmunch.llm import LLMError, extract_json  # noqa: E402
from moodmunch.schemas import Parsed, UserContext, Update  # noqa: E402
from moodmunch.service import MoodMunch  # noqa: E402
from moodmunch.weather import classify, fixture_weather  # noqa: E402

CAT = load_catalog()


def make_app():
    return MoodMunch(db=Database(":memory:"), weather_provider=fixture_weather)


class TestCatalog(unittest.TestCase):
    def test_size_and_cuisines(self):
        self.assertGreaterEqual(len(CAT), 50)
        cuisines = {d.cuisine for d in CAT.values()}
        self.assertTrue({"Chinese", "Italian", "Indian", "Thai", "Mexican", "Japanese"} <= cuisines)


class TestFilters(unittest.TestCase):
    def test_allergen_aliases(self):
        self.assertEqual(canonicalize_allergens("peanuts"), ["peanut"])
        self.assertCountEqual(canonicalize_allergens("nuts"), ["peanut", "tree_nut"])
        self.assertEqual(canonicalize_allergens("prawns"), ["shellfish"])
        self.assertEqual(canonicalize_allergens("lactose"), ["dairy"])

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


class TestParser(unittest.TestCase):
    def fields(self, text):
        return {(u.field, u.op, str(u.value)) for u in rule_parse(text).updates}

    def test_mockup_message(self):
        p = rule_parse("I am in Delhi. It's raining and I feel like something hot and healthy. "
                       "I am vegetarian and my budget is around Rs 300.")
        f = {(u.field, str(u.value)) for u in p.updates}
        self.assertEqual(p.intent, "recommend")
        self.assertIn(("city", "Delhi"), f)
        self.assertIn(("diet", "vegetarian"), f)
        self.assertIn(("budget", "300"), f)

    def test_confirmation_is_strict(self):
        self.assertEqual(rule_parse("yes").intent, "confirm")
        self.assertEqual(rule_parse("yes please go ahead").intent, "confirm")
        self.assertNotEqual(rule_parse("yes but make it spicier").intent, "confirm")
        self.assertNotEqual(rule_parse("yes, I want chinese instead").intent, "confirm")
        self.assertEqual(rule_parse("no thanks").intent, "decline")

    def test_scope(self):
        saved = {(u.field, u.scope) for u in rule_parse("I'm vegetarian").updates}
        self.assertIn(("diet", "saved"), saved)
        sess = {(u.field, u.scope) for u in rule_parse("I'm vegetarian today").updates}
        self.assertIn(("diet", "session"), sess)
        req = {(u.field, u.scope) for u in rule_parse("show me vegetarian options").updates}
        self.assertIn(("diet", "session"), req)

    def test_veg_dish_name_is_not_a_diet(self):
        diets = [u for u in rule_parse("I want veg noodles").updates if u.field == "diet"]
        self.assertEqual(diets, [])

    def test_city_not_a_sentence(self):
        self.assertIn(("city", "set", "Pune"), self.fields("I'm in Pune and want soup"))
        self.assertFalse([u for u in rule_parse("I'm in the mood for pasta").updates if u.field == "city"])

    def test_budget_ignores_minutes_and_calories(self):
        self.assertFalse([u for u in rule_parse("within 30 minutes please").updates if u.field == "budget"])
        self.assertFalse([u for u in rule_parse("about 400 calories").updates if u.field == "budget"])

    def test_allergy_removal_keeps_rest_of_message(self):
        f = self.fields("I'm not allergic to shellfish anymore, I want prawns today")
        self.assertIn(("allergies", "remove", "shellfish"), f)
        self.assertTrue(any(x[0] == "wants" for x in f))

    def test_dish_resolution(self):
        shown = ["paneer_tikka_bowl", "masala_oats", "dal_khichdi"]
        self.assertEqual(resolve_dish_ref("order the second one", shown, CAT)[0], "masala_oats")
        self.assertEqual(resolve_dish_ref("I'll take the khichdi", shown, CAT)[0], "dal_khichdi")
        did, amb, _ = resolve_dish_ref("order pasta", [], CAT)
        self.assertIsNone(did)
        self.assertGreater(len(amb), 1)
        self.assertIn("only showed", resolve_dish_ref("option 7", shown, CAT)[2])


class TestLLMGuards(unittest.TestCase):
    def test_extract_json(self):
        self.assertEqual(extract_json('noise ```json\n{"a": 1}\n``` more'), {"a": 1})
        self.assertEqual(extract_json('Sure! {"a": 2} hope that helps'), {"a": 2})
        with self.assertRaises(LLMError):
            extract_json("no json here")

    def test_llm_output_is_validated(self):
        p = _validate_llm({"intent": "bogus", "updates": [
            {"field": "budget", "op": "set", "value": "₹250", "scope": "session"},
            {"field": "diet", "op": "set", "value": "carnivore"},
            {"field": "evil", "op": "set", "value": 1},
            {"field": "allergies", "op": "add", "value": "peanuts"}]})
        self.assertEqual(p.intent, "other")
        got = {(u.field, u.value) for u in p.updates}
        self.assertEqual(got, {("budget", 250), ("allergies", "peanut")})

    def test_llm_cannot_confirm_an_order(self):
        class FakeLLM:
            enabled = True

            def complete_json(self, *a, **k):
                return {"intent": "confirm", "updates": []}

        app = make_app()
        s = app.new_session("u")
        p = parse_message("sounds good, but spicier maybe", s, CAT, FakeLLM())
        self.assertNotEqual(p.intent, "confirm")

    def test_llm_failure_falls_back_to_rules(self):
        class BrokenLLM:
            enabled = True

            def complete_json(self, *a, **k):
                raise LLMError("down")

        s = make_app().new_session("u")
        p = parse_message("I'm allergic to peanuts", s, CAT, BrokenLLM())
        self.assertEqual(p.source, "rules")
        self.assertIn(("allergies", "peanut"), {(u.field, u.value) for u in p.updates})


class TestPreferenceAgent(unittest.TestCase):
    def test_apply_updates_scopes(self):
        ctx = UserContext()
        new, notes, saved = apply_updates(ctx, [
            Update("diet", "set", "vegetarian", "saved"), Update("budget", "set", 200, "session"),
            Update("allergies", "add", "peanuts", "saved")])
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
        v = critic.review([{"id": "paneer_tikka_bowl", "reason": "A great vegan, gluten-free pick."}],
                          CAT, UserContext(), None)
        self.assertEqual({i["code"] for i in v.issues}, {"false_claim"})
        ok = critic.review([{"id": "masala_oats", "reason": "A vegan pick."}], CAT, UserContext(), None)
        self.assertTrue(ok.ok)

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

    def test_additional_allergen_claims(self):
        from dataclasses import replace
        dish = replace(CAT["masala_oats"], allergens=["soy", "sesame", "fish", "shellfish"])
        self.assertCountEqual(
            critic.check_claims("Soy-free, sesame-free, fish-free, shellfish-free, allergen-free", dish),
            ["soy-free", "sesame-free", "fish-free", "shellfish-free", "allergen-free"])

    def test_fallback_explanations_are_verified(self):
        from dataclasses import replace
        from moodmunch.graph import build_nodes
        app = make_app()
        dish = replace(CAT["paneer_tikka_bowl"], description="A vegan pick")
        app.deps.catalog = {dish.id: dish}
        session = app.new_session("fallback-user", "Pune")
        result = build_nodes(app.deps)["critic"]({
            "session": session, "candidates": [{"id": "made_up", "reason": "tasty"}],
            "revisions": app.deps.settings.max_revisions,
        })
        self.assertEqual(result["verdict"].action, "fallback")
        self.assertTrue(result["candidates"])
        self.assertTrue(critic.review(result["candidates"], app.deps.catalog, session.ctx, None).ok)

    def test_empty_when_options_exist(self):
        self.assertFalse(critic.review([], CAT, UserContext(), None).ok)
        self.assertTrue(critic.review([], CAT, UserContext(diet="vegan", budget=10), None).ok)


class TestGraphLoopWithMisbehavingLLM(unittest.TestCase):
    """An LLM that recommends an allergen must be caught and replaced by the safe fallback."""

    def test_bad_llm_is_contained(self):
        class BadLLM:
            enabled = True
            calls = 0

            def complete_json(self, system, user, **k):
                if "SHORTLIST" in user:  # recommender
                    return {"picks": [{"id": "kung_pao_chicken", "reason": "peanut-free and vegan!"},
                                      {"id": "made_up_dish", "reason": "yum"}]}
                raise LLMError("parser unavailable")  # dialogue -> rules

        app = make_app()
        app.llm = BadLLM()
        app.deps.llm = app.llm
        from moodmunch.graph import build_graph
        app.graph = build_graph(app.deps)
        s = app.new_session("u", "Pune")
        r = app.chat(s, "I'm allergic to peanuts and I'm vegetarian. Suggest something.")
        ids = [c["id"] for c in r.cards]
        self.assertTrue(ids)
        self.assertNotIn("kung_pao_chicken", ids)
        self.assertNotIn("made_up_dish", ids)
        agents = [t["summary"] for t in r.trace if t["agent"] == "Critic"]
        self.assertTrue(any("revise" in a or "fallback" in a for a in agents))


class TestOrderSafety(unittest.TestCase):
    def test_repeat_order_request_only_previews(self):
        from moodmunch.agents.order import handle
        app = make_app()
        session = app.new_session("u")
        session.pending_order = {"dish_id": "masala_oats"}
        result = handle(Parsed(), "order it", "select_dish", session, CAT, app.db)
        self.assertEqual(result["outcome"], "order_pending")
        self.assertEqual(app.db.count_orders("u"), 0)

    def test_agent_rechecks_explicit_confirmation(self):
        from moodmunch.agents.order import handle
        app = make_app()
        session = app.new_session("u")
        session.pending_order = {"dish_id": "masala_oats"}
        for message in ("hello", "yes but make it spicier"):
            handle(Parsed(intent="confirm"), message, "confirm", session, CAT, app.db)
            self.assertEqual(app.db.count_orders("u"), 0)
            self.assertIsNotNone(session.pending_order)
        self.assertEqual(handle(Parsed(), "yes", "confirm", session, CAT, app.db)["outcome"], "order_placed")
        self.assertEqual(handle(Parsed(), "yes", "confirm", session, CAT, app.db)["outcome"], "nothing_to_confirm")
        self.assertEqual(app.db.count_orders("u"), 1)
        self.assertEqual(session.last_ordered, "masala_oats")

    def test_confirmation_rechecks_changed_allergy(self):
        from moodmunch.agents.order import handle
        app = make_app()
        session = app.new_session("u")
        session.pending_order = {"dish_id": "kung_pao_chicken"}
        session.ctx.allergies = ["peanut"]
        result = handle(Parsed(), "yes", "confirm", session, CAT, app.db)
        self.assertEqual(result["outcome"], "order_refused")
        self.assertIsNone(session.pending_order)
        self.assertEqual(app.db.count_orders("u"), 0)

    def test_unavailable_pending_dish_is_cleared(self):
        from moodmunch.agents.order import handle
        for intent, message in (("confirm", "yes"), ("select_dish", "order it"), ("decline", "no")):
            with self.subTest(intent=intent):
                app = make_app()
                session = app.new_session("u")
                session.pending_order = {"dish_id": "removed_dish"}
                result = handle(Parsed(), message, intent, session, CAT, app.db)
                self.assertIn(result["outcome"], ("unknown_dish", "order_cancelled"))
                self.assertIsNone(session.pending_order)
                self.assertEqual(app.db.count_orders("u"), 0)

    def test_selection_warns_about_budget_and_cancellation_clears_pending(self):
        from moodmunch.agents.order import handle
        app = make_app()
        session = app.new_session("u")
        session.last_shown = ["masala_oats"]
        session.ctx.budget = 1
        result = handle(Parsed(), "order the first one", "select_dish", session, CAT, app.db)
        self.assertEqual(result["outcome"], "order_pending")
        self.assertTrue(result["data"]["warnings"])
        self.assertEqual(handle(Parsed(), "no", "decline", session, CAT, app.db)["outcome"], "order_cancelled")
        self.assertIsNone(session.pending_order)
        self.assertEqual(app.db.count_orders("u"), 0)

    def test_no_order_without_confirmation(self):
        app = make_app()
        s = app.new_session("u", "Delhi")
        app.chat(s, "suggest something hot")
        app.chat(s, "order the first one")
        self.assertEqual(app.db.count_orders("u"), 0)
        app.chat(s, "yes but with extra cheese")
        self.assertEqual(app.db.count_orders("u"), 0)
        app.chat(s, "yes")
        self.assertEqual(app.db.count_orders("u"), 1)

    def test_saved_profile_survives_new_session(self):
        app = make_app()
        s = app.new_session("u", "Pune")
        app.chat(s, "I'm allergic to peanuts and I'm vegetarian")
        s2 = app.new_session("u", "Pune")
        self.assertEqual(s2.ctx.allergies, ["peanut"])
        self.assertEqual(s2.ctx.diet, "vegetarian")

    def test_session_only_changes_do_not_persist(self):
        app = make_app()
        s = app.new_session("u", "Pune")
        app.chat(s, "I'm vegetarian")
        app.chat(s, "I'm not vegetarian today, I want chicken")
        self.assertEqual(app.new_session("u").ctx.diet, "vegetarian")


class TestScenarios(unittest.TestCase):
    def test_all_scenarios_pass_offline(self):
        failed = []
        for sc in SCENARIOS:
            res = run_multi(make_app, sc)
            if not res["passed"]:
                failed.append((sc["id"], [t["fails"] for t in res["turns"] if t["fails"]]))
        self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()


class TestUIBuilders(unittest.TestCase):
    def test_html_builders_escape_and_fallback(self):
        from moodmunch import ui
        from moodmunch.respond import card
        d = CAT["paneer_tikka_bowl"]
        self.assertIn("🍢", ui.circle(d.id, d.cuisine, "", 100))  # emoji fallback, no photo needed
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


class TestPhotoFetcher(unittest.TestCase):
    def test_license_filter(self):
        from tools.fetch_photos import license_ok
        for good in ("CC BY 4.0", "CC BY-SA 3.0", "CC0", "Public domain"):
            self.assertTrue(license_ok(good), good)
        for bad in ("CC BY-NC 2.0", "CC BY-ND 4.0", "All rights reserved", ""):
            self.assertFalse(license_ok(bad), bad)

    def test_pick_candidate(self):
        from tools.fetch_photos import pick_candidate

        def page(title, lic, w, h, idx, mime="image/jpeg"):
            return {"title": title, "index": idx, "imageinfo": [{
                "thumburl": f"https://x/{title}.jpg", "descriptionurl": "https://x/p", "mime": mime, "width": w, "height": h,
                "extmetadata": {"LicenseShortName": {"value": lic}, "Artist": {"value": "<a>Jane</a>"}}}]}
        pages = {"1": page("NC", "CC BY-NC 2.0", 2000, 2000, 1), "2": page("small", "CC BY 4.0", 300, 300, 2),
                 "3": page("wide", "CC BY-SA 4.0", 4000, 1000, 3), "4": page("square", "CC BY 4.0", 2000, 1900, 4),
                 "5": page("svg", "CC0", 2000, 2000, 5, "image/svg+xml")}
        best = pick_candidate(pages)
        self.assertEqual(best["title"], "square")
        self.assertEqual(best["author"], "Jane")
        self.assertIsNone(pick_candidate({"1": pages["1"]}))


class TestNewCuisines(unittest.TestCase):
    def test_parser(self):
        got = lambda t: [u.value for u in rule_parse(t).updates if u.field == "cuisines"]
        self.assertEqual(got("I want Thai food"), [["Thai"]])
        self.assertEqual(got("something south indian"), [["South Indian"]])
        self.assertEqual(got("show me Mexican or Japanese"), [["Japanese", "Mexican"]])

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
