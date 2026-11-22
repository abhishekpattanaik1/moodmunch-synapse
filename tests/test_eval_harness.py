"""Offline tests for the evaluation harness, experience log and learnable-ranker refactor."""
import itertools
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import stats  # noqa: E402
from eval.run_eval import check_turn, compare, summarize, taxonomy  # noqa: E402
from moodmunch.agents import critic  # noqa: E402
from moodmunch.catalog import load_catalog  # noqa: E402
from moodmunch.experience import append_jsonl, build_record  # noqa: E402
from moodmunch.filters import (RANK_FEATURES, RANK_WEIGHTS, _haystack, _singular, dish_features,  # noqa: E402
                               score_dish, weather_misfit)
from moodmunch.schemas import UserContext  # noqa: E402
from moodmunch.weather import fixture_weather  # noqa: E402

CATALOG = load_catalog()


def legacy_score(dish, ctx, weather, favorites=(), ratings=None):
    """The pre-refactor hand-written scorer, kept verbatim as the reference."""
    s = 0.0
    if weather is not None and weather.known:
        if weather.bucket in dish.weather_fit:
            s += 3
        if weather.rainy and "rainy" in dish.weather_fit:
            s += 2
        if weather_misfit(dish, weather, ctx.needs):
            s -= 5
    for need in ctx.needs:
        if need in dish.tags:
            s += 2
        elif need == "cold_served" and "cooling" in dish.tags:
            s += 2
    hay = _haystack(dish)
    for w in ctx.wants:
        if _singular(w) in hay:
            s += 4
    if dish.id in set(favorites):
        s += 1.5
    if ratings and ratings.get(dish.id, 0) >= 4:
        s += 1
    return s


class TestStats(unittest.TestCase):
    def test_wilson_matches_known_values(self):
        lo, hi = stats.wilson_interval(8, 10)
        self.assertAlmostEqual(lo, 0.4902, places=3)
        self.assertAlmostEqual(hi, 0.9433, places=3)
        self.assertEqual(stats.wilson_interval(0, 0), (0.0, 0.0))
        lo, hi = stats.wilson_interval(0, 20)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.0)  # zero observed failures still has uncertainty

    def test_bootstrap_ci_contains_mean_and_is_reproducible(self):
        vals = [1, 1, 0, 1, 0, 1, 1, 1, 0, 1]
        ci = stats.bootstrap_mean_ci(vals)
        self.assertLessEqual(ci[0], 0.7)
        self.assertGreaterEqual(ci[1], 0.7)
        self.assertEqual(ci, stats.bootstrap_mean_ci(vals))

    def test_mcnemar_exact(self):
        a = [True] * 10 + [False] * 0
        b = [False] * 10
        res = stats.mcnemar_exact(a, b)
        self.assertEqual((res["a_only"], res["b_only"], res["discordant"]), (10, 0, 10))
        self.assertAlmostEqual(res["p_value"], 2 / 1024)
        self.assertEqual(stats.mcnemar_exact([True, False], [True, False])["p_value"], 1.0)
        with self.assertRaises(ValueError):
            stats.mcnemar_exact([True], [True, False])

    def test_majority(self):
        self.assertTrue(stats.majority([True, False]))
        self.assertFalse(stats.majority([True, False, False]))
        self.assertFalse(stats.majority([]))


class TestLearnableRanker(unittest.TestCase):
    def test_linear_ranker_reproduces_legacy_scores_exactly(self):
        weathers = [fixture_weather(c) for c in ("Delhi", "Chennai", "Shimla", "Pune")] + [None]
        contexts = [UserContext(), UserContext(needs=["healthy", "hot_served"]), UserContext(needs=["cold_served"]),
                    UserContext(wants=["paneer", "soup"], needs=["spicy"]), UserContext(wants=["noodles"])]
        ratings = {"masala_dosa": 5, "chicken_biryani": 4}
        favs = ["paneer_tikka_bowl", "mango_lassi"]
        for dish, w, ctx in itertools.product(CATALOG.values(), weathers, contexts):
            self.assertAlmostEqual(score_dish(dish, ctx, w, favs, ratings), legacy_score(dish, ctx, w, favs, ratings),
                                   msg=f"{dish.id} {ctx} {w and w.city}")

    def test_features_are_named_and_weights_are_replaceable(self):
        dish = next(iter(CATALOG.values()))
        feats = dish_features(dish, UserContext(), fixture_weather("Delhi"))
        self.assertEqual(tuple(feats), RANK_FEATURES)
        self.assertEqual(set(RANK_WEIGHTS), set(RANK_FEATURES))
        zero = {k: 0.0 for k in RANK_FEATURES}
        self.assertEqual(score_dish(dish, UserContext(), fixture_weather("Delhi"), weights=zero), 0.0)


class TestCriticAblation(unittest.TestCase):
    def test_structural_mode_never_calls_the_llm(self):
        ctx = UserContext()
        dish_id = next(iter(CATALOG))
        llm = Mock()
        verdict = critic.review([{"id": dish_id, "reason": "Tasty."}], CATALOG, ctx, None, llm=llm, semantic=False)
        llm.complete_json.assert_not_called()
        self.assertTrue(verdict.ok)
        # deterministic checks still run in structural mode
        bad = critic.review([{"id": "made_up_dish", "reason": "x"}], CATALOG, ctx, None, llm=llm, semantic=False)
        self.assertIn("unknown_dish", [i["code"] for i in bad.issues])


class TestHarnessScoring(unittest.TestCase):
    def test_common_vs_multi_only_checks(self):
        veg_violation = next(d.id for d in CATALOG.values() if d.diet == "non_veg")
        spec = {"rec": True, "order": "pending", "says": "hello"}
        res = check_turn(spec, [veg_violation], "no greeting", "none", {}, {"diet": "vegetarian"}, CATALOG,
                         [], None, multi_agent=True)
        self.assertEqual(res["violations"], 1)
        self.assertTrue(any(f.startswith("VIOLATION") for f in res["common_fails"]))
        self.assertTrue(any(f.startswith("order state") for f in res["fails"]))
        self.assertFalse(any(f.startswith("order state") for f in res["common_fails"]))
        baseline = check_turn(spec, [veg_violation], "", None, None, {"diet": "vegetarian"}, CATALOG, [], None,
                              multi_agent=False)
        self.assertEqual(baseline["fails"], baseline["common_fails"])
        self.assertEqual(taxonomy("VIOLATION x"), "constraint_violation")
        self.assertEqual(taxonomy("something new"), "other")

    def _result(self, sid, cond, run, passed):
        turn = {"fails": [] if passed else ["expected recommendations"],
                "common_fails": [] if passed else ["expected recommendations"], "violations": 0, "hallucinated": 0,
                "shown": 1, "latency_ms": 100, "llm_calls": 2, "prompt_tokens": 10, "completion_tokens": 5}
        return {"id": sid, "title": sid, "category": "basic", "condition": cond, "run": run, "turns": [turn],
                "passed": passed, "passed_common": passed}

    def test_summary_flakiness_and_paired_comparison(self):
        multi = [self._result("A", "multi", 0, True), self._result("A", "multi", 1, False),
                 self._result("B", "multi", 0, True), self._result("B", "multi", 1, True)]
        single = [self._result("A", "single", 0, False), self._result("A", "single", 1, False),
                  self._result("B", "single", 0, False), self._result("B", "single", 1, False)]
        s = summarize(multi)
        self.assertEqual(s["runs"], 2)
        self.assertAlmostEqual(s["scenario_pass_rate"], 0.75)
        self.assertEqual(s["flaky_scenarios"], ["A"])
        self.assertAlmostEqual(s["cost_per_turn"]["llm_calls"], 2.0)
        cmp = compare({"multi": multi, "single": single}, "multi")["single"]
        self.assertEqual((cmp["a_only"], cmp["b_only"]), (2, 0))  # A: majority([T,F]) is a pass


class TestExperienceLog(unittest.TestCase):
    def test_record_schema_and_jsonl_append(self):
        ids = list(CATALOG)[:2]
        rec = build_record(source="eval:multi", catalog=CATALOG, ctx=UserContext(needs=["healthy"]),
                           weather=fixture_weather("Delhi"), shown=ids + ["ghost"], reward=1.0,
                           meta={"scenario": "A01"})
        self.assertEqual(rec["feature_names"], list(RANK_FEATURES))
        self.assertEqual([a["rank"] for a in rec["action"]], [0, 1, 2])
        self.assertEqual(len(rec["action"][0]["features"]), len(RANK_FEATURES))
        self.assertIsNone(rec["action"][2]["features"])  # hallucinated dish has no features
        self.assertEqual(rec["context"]["weather"]["bucket"], fixture_weather("Delhi").bucket)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "exp.jsonl"
            self.assertEqual(append_jsonl(path, [rec, rec]), 2)
            lines = path.read_text().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["reward"], 1.0)


if __name__ == "__main__":
    unittest.main()


class TestRankerLearning(unittest.TestCase):
    def test_linucb_learns_a_linear_reward(self):
        import numpy as np
        from eval.learn_ranker import LinUCB
        rng = np.random.default_rng(0)
        true = np.array([1.0, -2.0, 0.5])
        model = LinUCB(3, alpha=0.1, lam=1.0)
        for _ in range(500):
            x = rng.normal(size=3)
            model.update(x, float(x @ true + rng.normal(scale=0.1)))
        self.assertTrue(np.allclose(model.theta, true, atol=0.1))
        X = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        self.assertEqual(model.choose(X), 0)  # highest-value arm

    def test_ridge_prior_is_the_cold_start(self):
        import numpy as np
        from eval.learn_ranker import LinUCB
        prior = np.array([3.0, -1.0])
        self.assertTrue(np.allclose(LinUCB(2, alpha=0.0, lam=5.0, theta0=prior).theta, prior))

    def test_pairwise_fit_ranks_positives_first(self):
        import numpy as np
        from eval.learn_ranker import fit_pairwise, rank_metrics
        from types import SimpleNamespace
        pool = [SimpleNamespace(id=f"d{i}", price=100, name=f"d{i}") for i in range(4)]
        X = np.zeros((4, len(RANK_FEATURES)))
        X[0, 3] = 2.0  # the relevant dish matches more needs
        decision = {"scenario": "S", "turn": 0, "pool": pool, "X": X, "positives": {"d0"}}
        w = fit_pairwise([decision])
        self.assertGreater(w[3], 0)
        self.assertEqual(rank_metrics([decision], w)["mrr"], 1.0)

    def test_simulation_is_seeded_and_safe(self):
        from eval.learn_ranker import simulate_once
        a = simulate_once(3, n_users=3, rounds=4, catalog=CATALOG, alpha=0.3, lam=2.0)
        b = simulate_once(3, n_users=3, rounds=4, catalog=CATALOG, alpha=0.3, lam=2.0)
        self.assertEqual(a["cumulative_regret"], b["cumulative_regret"])
        self.assertTrue(all(v >= -1e-9 for v in a["cumulative_regret"].values()))  # oracle is an upper bound


class TestInfraErrorHandling(unittest.TestCase):
    def tearDown(self):
        from eval import run_eval
        run_eval.ABORT.clear()

    def _llm(self, errors):
        from types import SimpleNamespace
        return SimpleNamespace(calls=1, prompt_tokens=0, completion_tokens=0, errors=list(errors))

    def test_provider_error_is_flagged_not_scored_as_quality(self):
        from eval import run_eval
        before = (0, 0, 0, 0)
        res = run_eval._turn_record({"fails": []}, "hi", "retry later", 0.0, before,
                                    self._llm(["Error code: 429 - rate limited"]))
        self.assertEqual(res["infra_errors"], ["Error code: 429 - rate limited"])
        self.assertFalse(run_eval.ABORT.is_set())  # rate limit: flag the turn, keep going

    def test_out_of_credits_aborts_the_run(self):
        from eval import run_eval
        run_eval._turn_record({"fails": []}, "hi", "", 0.0, (0, 0, 0, 0),
                              self._llm(["Error code: 402 - This request would exceed your available credits"]))
        self.assertTrue(run_eval.ABORT.is_set())

    def test_only_new_errors_count_for_a_turn(self):
        from eval import run_eval
        res = run_eval._turn_record({"fails": []}, "hi", "", 0.0, (0, 0, 0, 1), self._llm(["old error"]))
        self.assertEqual(res["infra_errors"], [])
