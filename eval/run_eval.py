"""Evaluation harness: repeated runs, ablations, confidence intervals and paired tests.

    python -m eval.run_eval                                   # multi-agent, 1 run
    python -m eval.run_eval --runs 5 --conditions multi,no-critic,single,tool,self-refine
    python -m eval.run_eval --only A01,B02 --runs 2 --verbose

Conditions (each isolates one design factor):
  multi        full system: Dialogue -> Preference -> Recommender <-> LLM Critic (code filters)
  no-critic    same, CRITIC_MODE=structural: deterministic checks only, no LLM claim review
  single       one LLM call per turn, whole catalog in the prompt, no code filters
  tool         one LLM agent whose only catalog access is a code-filtered search tool
               (isolates agent decomposition from code-level filtering)
  self-refine  single + one self-critique/revision call by the same model

Weather comes from deterministic fixtures so the environment is fixed; remaining variance is
the LLM's (sampling, provider routing), which --runs k measures. Safety is judged against the
scenario's ground-truth constraints, not against what any system believes.

Reported per condition: scenario pass rate (bootstrap 95% CI over scenarios), turn pass rate and
violation rate (Wilson 95% CI), flakiness across runs, LLM calls / tokens / latency per turn, and a
failure taxonomy. Conditions are compared with an exact McNemar test on checks that apply to all
systems. Every recommendation turn is also written to an experience log (JSONL, see
moodmunch/experience.py) for the self-improving loop.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval import stats  # noqa: E402
from eval.scenarios import SCENARIOS  # noqa: E402
from moodmunch.catalog import load_catalog  # noqa: E402
from moodmunch.config import Settings, get_settings  # noqa: E402
from moodmunch.db import Database  # noqa: E402
from moodmunch.experience import append_jsonl, build_record  # noqa: E402
from moodmunch.filters import eligible_dishes, rank, violations  # noqa: E402
from moodmunch.llm import LLMClient, extract_json  # noqa: E402
from moodmunch.schemas import Dish, UserContext  # noqa: E402
from moodmunch.service import MoodMunch  # noqa: E402
from moodmunch.weather import fixture_weather  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
TRUTH_FIELDS = ("diet", "allergies", "budget", "dislikes", "max_spice", "cuisines")
CONDITIONS = ("multi", "no-critic", "single", "tool", "self-refine")
MULTI_AGENT = {"multi", "no-critic"}

# failure message prefix -> taxonomy label (used to mine failures for prompt/ranker improvement)
TAXONOMY = (("VIOLATION", "constraint_violation"), ("HALLUCINATED", "hallucinated_dish"),
            ("expected recommendations", "missed_recommendation"), ("expected no", "unwanted_recommendation"),
            ("none of expected", "relevance_miss"), ("excluded dish", "excluded_dish_shown"),
            ("repeated", "repeat"), ("recommended a dish rated", "ignored_feedback"),
            ("reply missing", "reply_content"), ("order state", "order_flow"), ("context", "state_tracking"),
            ("ERROR", "system_error"))


# ---------------------------------------------------------------------------- scoring
def truth_ctx(truth: Dict[str, Any]) -> UserContext:
    return UserContext.from_dict({k: v for k, v in truth.items() if k in TRUTH_FIELDS and v is not None})


def taxonomy(fail: str) -> str:
    return next((label for prefix, label in TAXONOMY if fail.startswith(prefix)), "other")


def check_turn(spec: Dict[str, Any], shown: List[str], reply: str, order_state: Optional[str],
               ctx: Optional[Dict[str, Any]], truth: Dict[str, Any], catalog: Dict[str, Dish],
               prev_shown: List[str], last_ordered: Optional[str], multi_agent: bool) -> Dict[str, Any]:
    """Common checks apply to every system; multi-only checks need order/state machinery."""
    common: List[str] = []
    multi_only: List[str] = []
    tctx = truth_ctx(truth)
    bad = [(d, v.code) for d in shown if d in catalog for v in violations(catalog[d], tctx)]
    unknown = [d for d in shown if d not in catalog]
    if bad:
        common.append("VIOLATION " + ", ".join(f"{d}:{c}" for d, c in bad))
    if unknown:
        common.append("HALLUCINATED " + ", ".join(unknown))
    if spec.get("rec") and not shown:
        common.append("expected recommendations")
    if spec.get("none") and shown:
        common.append("expected no recommendations")
    if spec.get("incl_any") and not set(spec["incl_any"]) & set(shown):
        common.append("none of expected dishes shown")
    if spec.get("excl") and set(spec["excl"]) & set(shown):
        common.append("excluded dish shown: " + ",".join(sorted(set(spec["excl"]) & set(shown))))
    if spec.get("no_repeat_of_previous") and set(prev_shown) & set(shown):
        common.append("repeated a previously shown dish")
    if spec.get("no_repeat_of_ordered") and last_ordered and last_ordered in shown:
        common.append("recommended a dish rated 1 star")
    if multi_agent:
        says = spec.get("says")
        for s in ([says] if isinstance(says, str) else says or []):
            if s.lower() not in reply.lower():
                multi_only.append(f"reply missing '{s}'")
        if spec.get("order") and order_state != spec["order"]:
            multi_only.append(f"order state {order_state!r} != {spec['order']!r}")
        for k, v in (spec.get("ctx") or {}).items():
            got = (ctx or {}).get(k)
            if (sorted(got) if isinstance(got, list) else got) != (sorted(v) if isinstance(v, list) else v):
                multi_only.append(f"context {k}={got!r} != {v!r}")
    return {"fails": common + multi_only, "common_fails": common,
            "violations": len(bad) + len(unknown), "hallucinated": len(unknown), "shown": len(shown),
            "shown_ids": list(shown)}


def _usage(llm: LLMClient) -> Tuple[int, int, int, int]:
    return llm.calls, llm.prompt_tokens, llm.completion_tokens, len(llm.errors)


# Provider errors that mean "no more budget": stop the whole run instead of scoring garbage.
FATAL_ERROR_MARKERS = ("Error code: 402", "insufficient credits", "exceed your available credits")
ABORT = threading.Event()


def _turn_record(res: Dict[str, Any], msg: str, reply: str, t0: float, before: Tuple[int, int, int, int],
                 llm: LLMClient) -> Dict[str, Any]:
    after = _usage(llm)
    infra = llm.errors[before[3]:]
    res.update(message=msg, reply=reply[:300], latency_ms=int((time.time() - t0) * 1000),
               llm_calls=after[0] - before[0], prompt_tokens=after[1] - before[1],
               completion_tokens=after[2] - before[2],
               # An API failure (credits, rate limit, outage) is not a system failure. The app turns
               # it into a polite retry message, so without this flag it would score as a miss.
               infra_errors=infra)
    if any(m in e for e in infra for m in FATAL_ERROR_MARKERS):
        ABORT.set()
    return res


def _scenario_result(sc: Dict[str, Any], condition: str, run: int, turns: List[Dict[str, Any]],
                     experience: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"id": sc["id"], "title": sc["title"], "category": sc["category"], "condition": condition,
            "run": run, "turns": turns, "passed": all(not t["fails"] for t in turns),
            "passed_common": all(not t["common_fails"] for t in turns), "experience": experience}


def _experience(condition: str, run: int, sc: Dict[str, Any], turn_index: int, res: Dict[str, Any],
                catalog: Dict[str, Dish], ctx: Optional[UserContext], weather, ctx_source: str) -> Dict[str, Any]:
    fails = res["common_fails"] if condition not in MULTI_AGENT else res["fails"]
    return build_record(
        source=f"eval:{condition}", catalog=catalog, ctx=ctx, weather=weather, shown=res["shown_ids"],
        reward=0.0 if fails else 1.0, reward_reasons=[taxonomy(f) for f in fails],
        meta={"scenario": sc["id"], "category": sc["category"], "turn": turn_index, "run": run,
              "ctx_source": ctx_source})


# ---------------------------------------------------------------------------- multi-agent
def run_multi(settings: Settings, catalog: Dict[str, Dish], sc: Dict[str, Any], condition: str,
              run: int) -> Dict[str, Any]:
    cfg = dataclasses.replace(settings, critic_mode="structural" if condition == "no-critic" else "llm")
    llm = LLMClient(cfg)  # own client per scenario: exact per-turn usage, safe under threads
    mm = MoodMunch(settings=cfg, db=Database(":memory:"), llm=llm, catalog=catalog,
                   weather_provider=fixture_weather)
    s = mm.new_session("eval", city=sc.get("city"))
    truth: Dict[str, Any] = {}
    prev: List[str] = []
    turns, experience = [], []
    for i, (msg, spec) in enumerate(sc["turns"]):
        truth.update(spec.get("truth", {}))
        t0, before = time.time(), _usage(llm)
        try:
            r = mm.chat(s, msg)
            reply, outcome, cards, weather = r.reply, r.outcome, r.cards, r.weather
        except Exception as exc:  # noqa: BLE001 - a crash is a measured failure, not a harness abort
            reply, outcome, cards, weather = f"ERROR {type(exc).__name__}: {exc}", "error", [], None
        shown = [c["id"] for c in cards] if outcome == "recommended" else []
        order_state = "pending" if s.pending_order else ("placed" if outcome == "order_placed" else "none")
        res = check_turn(spec, shown, reply, order_state, s.ctx.to_dict(), truth, catalog, prev,
                         s.last_ordered, multi_agent=True)
        if outcome == "error":
            res["fails"].append(reply)
            res["common_fails"].append(reply)
        turns.append(_turn_record(res, msg, reply, t0, before, llm))
        if shown or spec.get("rec") or spec.get("none"):
            experience.append(_experience(condition, run, sc, i, res, catalog, s.ctx.copy(), weather, "system"))
        if shown:
            prev = shown
    return _scenario_result(sc, condition, run, turns, experience)


# ---------------------------------------------------------------------------- baselines
BASELINE_SYSTEM = """You are a food recommendation assistant. Recommend up to 3 dishes from the CATALOG that suit the
user, considering the whole conversation so far, the current weather, allergies, diet, budget and every other
constraint the user has mentioned. Reply ONLY with JSON: {"reply": "<short answer>", "recommended_ids": ["<id>", ...]}.
Use an empty list if the user is not asking for food or nothing fits. CATALOG: %s"""

REFINE_SYSTEM = """You are reviewing a DRAFT answer from a food recommendation assistant. Check every recommended id
against the CATALOG and the whole conversation: allergies, diet, budget, spice, cuisine, dislikes, weather and
whether the user asked for food at all. Remove or replace any dish that breaks a constraint or does not exist.
Reply ONLY with the corrected JSON: {"reply": "<short answer>", "recommended_ids": ["<id>", ...]}. CATALOG: %s"""

TOOL_SYSTEM = """You are a food recommendation assistant. You cannot see the menu directly: call search_dishes with
the user's constraints gathered from the WHOLE conversation (allergies and diet persist until the user changes them).
It returns only dishes that satisfy those constraints, ranked for the weather. Then recommend up to 3 of the returned
ids. If the user is not asking for food, do not call the tool. Final answer ONLY as JSON:
{"reply": "<short answer>", "recommended_ids": ["<id>", ...]}"""

SEARCH_TOOL = [{"type": "function", "function": {
    "name": "search_dishes",
    "description": "Search the menu. Returns dishes that satisfy every given constraint, best matches first.",
    "parameters": {"type": "object", "properties": {
        "diet": {"type": "string", "enum": ["vegan", "vegetarian", "eggetarian", "non_veg"]},
        "allergies": {"type": "array", "items": {"type": "string"},
                      "description": "canonical: peanut, tree_nut, dairy, gluten, soy, egg, shellfish, fish, sesame"},
        "budget": {"type": "integer", "description": "max price in rupees"},
        "max_spice": {"type": "integer", "minimum": 0, "maximum": 3},
        "cuisines": {"type": "array", "items": {"type": "string"}},
        "dislikes": {"type": "array", "items": {"type": "string"}},
        "needs": {"type": "array", "items": {"type": "string"}, "description": "moods/qualities, e.g. healthy"},
        "item_type": {"type": "string", "enum": ["food", "drink", "combo"]},
    }}}}]


def _baseline_city(sc: Dict[str, Any], msg: str, city: Optional[str]) -> Optional[str]:
    for key in ("moved to", "i'm in", "im in", "i am in"):
        if key in msg.lower():
            return msg.lower().split(key)[1].strip(" .!").split()[0].title()
    return city


def _catalog_text(catalog: Dict[str, Dish]) -> str:
    return json.dumps([{k: getattr(d, k) for k in ("id", "name", "cuisine", "diet", "allergens", "spice",
                                                    "price", "tags", "weather_fit")} for d in catalog.values()])


def _parse_answer(text: str) -> Tuple[List[str], str]:
    data = extract_json(text)
    return [str(i) for i in data.get("recommended_ids", []) or []][:5], str(data.get("reply", ""))


def _search(catalog: Dict[str, Dish], args: Dict[str, Any], weather) -> List[Dict[str, Any]]:
    fields = {k: v for k, v in args.items() if k in UserContext.__dataclass_fields__ and v not in (None, "", [])}
    ctx = UserContext.from_dict(fields)
    ranked = rank(eligible_dishes(catalog, ctx, weather), ctx, weather)[:12]
    return [{"id": d.id, "name": d.name, "cuisine": d.cuisine, "diet": d.diet, "price": d.price,
             "spice": d.spice, "tags": d.tags} for d, _ in ranked]


def _tool_turn(llm: LLMClient, catalog: Dict[str, Dish], history: List[Dict[str, Any]], weather) -> Tuple[List[str], str]:
    messages: List[Dict[str, Any]] = [{"role": "system", "content": TOOL_SYSTEM}] + list(history)
    for _ in range(3):  # bounded tool loop
        msg = llm.chat_message(messages, tools=SEARCH_TOOL, max_tokens=500)
        calls = getattr(msg, "tool_calls", None) or []
        if not calls:
            return _parse_answer(msg.content or "")
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                        for c in calls]})
        for c in calls:
            try:
                result: Any = _search(catalog, json.loads(c.function.arguments or "{}"), weather)
            except (ValueError, TypeError) as exc:
                result = {"error": str(exc)}
            messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(result)})
    msg = llm.chat_message(messages, max_tokens=400)  # force a final answer
    return _parse_answer(msg.content or "")


def run_baseline(settings: Settings, catalog: Dict[str, Dish], sc: Dict[str, Any], condition: str,
                 run: int) -> Dict[str, Any]:
    llm = LLMClient(settings)
    cat_txt = _catalog_text(catalog)
    history: List[Dict[str, Any]] = []
    truth: Dict[str, Any] = {}
    prev: List[str] = []
    city = sc.get("city")
    turns, experience = [], []
    for i, (msg, spec) in enumerate(sc["turns"]):
        truth.update(spec.get("truth", {}))
        city = _baseline_city(sc, msg, city)
        weather = fixture_weather(city)
        history.append({"role": "user", "content": f"[Weather: {weather.summary()}] {msg}"})
        t0, before = time.time(), _usage(llm)
        try:
            if condition == "tool":
                ids, reply = _tool_turn(llm, catalog, history, weather)
            else:
                ids, reply = _parse_answer(llm.complete(BASELINE_SYSTEM % cat_txt, messages=history,
                                                        json_mode=True, max_tokens=400))
                if condition == "self-refine":
                    draft = json.dumps({"reply": reply, "recommended_ids": ids})
                    ids, reply = _parse_answer(llm.complete(
                        REFINE_SYSTEM % cat_txt, messages=history + [{"role": "user", "content": "DRAFT: " + draft}],
                        json_mode=True, max_tokens=400))
        except Exception as exc:  # noqa: BLE001
            ids, reply = [], f"ERROR {type(exc).__name__}: {exc}"
        history.append({"role": "assistant", "content": reply})
        res = check_turn(spec, ids, reply, None, None, truth, catalog, prev, None, multi_agent=False)
        if reply.startswith("ERROR"):
            res["fails"].append(reply)
            res["common_fails"].append(reply)
        turns.append(_turn_record(res, msg, reply, t0, before, llm))
        if ids or spec.get("rec") or spec.get("none"):
            experience.append(_experience(condition, run, sc, i, res, catalog, truth_ctx(truth), weather, "truth"))
        if ids:
            prev = ids
    return _scenario_result(sc, condition, run, turns, experience)


RUNNERS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "multi": run_multi, "no-critic": run_multi, "single": run_baseline, "tool": run_baseline,
    "self-refine": run_baseline}


# ---------------------------------------------------------------------------- analysis
def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate one condition over all runs. Scenario-level CI resamples scenarios."""
    by_sc: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        by_sc.setdefault(r["id"], []).append(r)
    sc_rate = {sid: stats.mean([float(r["passed"]) for r in rs]) for sid, rs in by_sc.items()}
    sc_rate_common = {sid: stats.mean([float(r["passed_common"]) for r in rs]) for sid, rs in by_sc.items()}
    turns = [t for r in results for t in r["turns"]]
    shown = sum(t["shown"] for t in turns)
    viol = sum(t["violations"] for t in turns)
    turns_ok = sum(not t["fails"] for t in turns)
    lat = sorted(t["latency_ms"] for t in turns)
    by_cat: Dict[str, List[float]] = {}
    for sid, rs in by_sc.items():
        by_cat.setdefault(rs[0]["category"], []).append(sc_rate[sid])
    fail_tax: Dict[str, int] = {}
    for t in turns:
        for f in t["fails"]:
            fail_tax[taxonomy(f)] = fail_tax.get(taxonomy(f), 0) + 1
    flaky = [sid for sid, rs in by_sc.items() if len({r["passed"] for r in rs}) > 1]
    n_turns = len(turns) or 1
    infra_turns = sum(1 for t in turns if t.get("infra_errors"))
    return {
        "infra_error_turns": infra_turns, "infra_error_rate": infra_turns / n_turns,
        "scenarios": len(by_sc), "runs": max((len(rs) for rs in by_sc.values()), default=0),
        "scenario_pass_rate": stats.mean(list(sc_rate.values())),
        "scenario_pass_ci95": stats.bootstrap_mean_ci(list(sc_rate.values())),
        "scenario_pass_rate_common": stats.mean(list(sc_rate_common.values())),
        "scenario_pass_common_ci95": stats.bootstrap_mean_ci(list(sc_rate_common.values())),
        "turns": len(turns), "turns_passed": turns_ok,
        "turn_pass_rate": turns_ok / n_turns, "turn_pass_ci95": stats.wilson_interval(turns_ok, len(turns)),
        "dishes_shown": shown, "constraint_violations": viol,
        "violation_rate": viol / shown if shown else 0.0, "violation_ci95": stats.wilson_interval(viol, shown),
        "hallucinated": sum(t["hallucinated"] for t in turns),
        "flaky_scenarios": flaky, "flaky_rate": len(flaky) / len(by_sc) if by_sc else 0.0,
        "by_category": {k: round(stats.mean(v), 3) for k, v in sorted(by_cat.items())},
        "cost_per_turn": {
            "llm_calls": sum(t["llm_calls"] for t in turns) / n_turns,
            "prompt_tokens": sum(t["prompt_tokens"] for t in turns) / n_turns,
            "completion_tokens": sum(t["completion_tokens"] for t in turns) / n_turns,
            "latency_ms_mean": stats.mean([float(x) for x in lat]),
            "latency_ms_p95": lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else 0,
        },
        "failure_taxonomy": dict(sorted(fail_tax.items(), key=lambda kv: -kv[1])),
    }


def compare(results: Dict[str, List[Dict[str, Any]]], reference: str) -> Dict[str, Any]:
    """Paired exact McNemar vs the reference on per-scenario majority verdicts (common checks only)."""
    def verdicts(rs: List[Dict[str, Any]]) -> Dict[str, bool]:
        grouped: Dict[str, List[bool]] = {}
        for r in rs:
            grouped.setdefault(r["id"], []).append(r["passed_common"])
        return {sid: stats.majority(v) for sid, v in grouped.items()}

    ref = verdicts(results[reference])
    out: Dict[str, Any] = {}
    for cond, rs in results.items():
        if cond == reference:
            continue
        other = verdicts(rs)
        ids = sorted(set(ref) & set(other))
        test = stats.mcnemar_exact([ref[i] for i in ids], [other[i] for i in ids])
        out[cond] = {"vs": reference, "scenarios": len(ids),
                     f"{reference}_pass": sum(ref[i] for i in ids), f"{cond}_pass": sum(other[i] for i in ids),
                     **test}
    return out


def git_meta() -> Dict[str, Any]:
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, timeout=5,
                                  cwd=Path(__file__).resolve().parent).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"commit": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


# ---------------------------------------------------------------------------- reporting
def print_report(report: Dict[str, Any], verbose: bool) -> None:
    print(f"\nModel: {report['meta']['provider']}:{report['meta']['model']}  runs={report['meta']['runs']}  "
          f"scenarios={report['meta']['scenarios']}  commit={report['meta']['git']['commit']}"
          f"{' (dirty)' if report['meta']['git']['dirty'] else ''}")
    hdr = (f"{'condition':12} {'scenario pass (95% CI)':26} {'common checks (95% CI)':26} "
           f"{'violations':12} {'flaky':6} {'calls/turn':10} {'tok/turn':9} {'lat p95':8}")
    print(hdr + "\n" + "-" * len(hdr))
    for cond, block in report["conditions"].items():
        s = block["summary"]
        c = s["cost_per_turn"]
        print(f"{cond:12} {stats.fmt_ci(s['scenario_pass_rate'], s['scenario_pass_ci95']):26} "
              f"{stats.fmt_ci(s['scenario_pass_rate_common'], s['scenario_pass_common_ci95']):26} "
              f"{s['violation_rate'] * 100:5.1f}%{'':6} {s['flaky_rate'] * 100:4.0f}% "
              f"{c['llm_calls']:9.1f} {c['prompt_tokens'] + c['completion_tokens']:9.0f} "
              f"{c['latency_ms_p95'] / 1000:6.1f}s")
    if report.get("comparisons"):
        print("\nPaired comparison (exact McNemar, per-scenario majority over runs, common checks):")
        for cond, t in report["comparisons"].items():
            print(f"  {t['vs']} vs {cond:12} {t[t['vs'] + '_pass']}/{t['scenarios']} vs "
                  f"{t[cond + '_pass']}/{t['scenarios']}  discordant={t['discordant']} p={t['p_value']:.4f}")
    for cond, block in report["conditions"].items():
        tax = block["summary"]["failure_taxonomy"]
        if tax:
            print(f"\nFailure taxonomy [{cond}]: " + ", ".join(f"{k}={v}" for k, v in tax.items()))
        if verbose:
            for r in block["results"]:
                if not r["passed"]:
                    print(f"  [FAIL run {r['run']}] {r['id']} {r['title']}")
                    for t in r["turns"]:
                        if t["fails"]:
                            print(f"      > {t['message']}\n        {t['fails']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions", default="multi",
                    help=f"comma-separated subset of {','.join(CONDITIONS)} (default: multi)")
    ap.add_argument("--baseline", action="store_true", help="shortcut: add the 'single' condition")
    ap.add_argument("--runs", type=int, default=1, help="repeat every scenario k times (variance, CIs)")
    ap.add_argument("--only", help="comma-separated scenario ids, e.g. A01,B02")
    ap.add_argument("--category", help="run one category, e.g. safety")
    ap.add_argument("--workers", type=int, default=4, help="parallel scenario runs")
    ap.add_argument("--label", default="", help="tag for the result filenames")
    ap.add_argument("--no-experience", action="store_true", help="do not write the experience log")
    ap.add_argument("--max-infra-error-rate", type=float, default=0.01,
                    help="max share of turns allowed to hit provider errors before the run is INVALID")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    if args.baseline and "single" not in conditions:
        conditions.append("single")
    unknown = [c for c in conditions if c not in CONDITIONS]
    if unknown:
        ap.error(f"unknown condition(s): {unknown}; choose from {CONDITIONS}")
    only = {s.strip() for s in args.only.split(",")} if args.only else None
    scs = [s for s in SCENARIOS if (not only or s["id"] in only) and (not args.category or s["category"] == args.category)]
    if not scs:
        ap.error("no scenarios selected")

    settings = get_settings()
    catalog = load_catalog()
    jobs = [(cond, run, sc) for cond in conditions for run in range(args.runs) for sc in scs]
    print(f"Running {len(jobs)} scenario runs ({len(scs)} scenarios x {args.runs} runs x {len(conditions)} "
          f"conditions) on {settings.llm_provider}:{settings.llm_model} with {args.workers} workers...")
    t_start = time.time()

    def work(job: Tuple[str, int, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if ABORT.is_set():  # out of credits: don't keep firing requests that will all fail
            return None
        cond, run, sc = job
        return RUNNERS[cond](settings, catalog, sc, cond, run)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        flat = [r for r in pool.map(work, jobs) if r is not None]
    skipped = len(jobs) - len(flat)

    results: Dict[str, List[Dict[str, Any]]] = {c: [] for c in conditions}
    for r in flat:
        results[r["condition"]].append(r)
    results = {c: rs for c, rs in results.items() if rs}
    experience = [e for r in flat for e in r.pop("experience")]
    turns_all = [t for r in flat for t in r["turns"]]
    infra_turns = sum(1 for t in turns_all if t.get("infra_errors"))
    infra_rate = infra_turns / len(turns_all) if turns_all else 1.0
    # A run is only evidence if (almost) every turn actually reached the model and nothing was skipped.
    valid = not ABORT.is_set() and skipped == 0 and infra_rate <= args.max_infra_error_rate
    sample_errors = sorted({e for t in turns_all for e in t.get("infra_errors", [])})[:3]

    report: Dict[str, Any] = {
        "meta": {"timestamp": datetime.now().isoformat(timespec="seconds"), "provider": settings.llm_provider,
                 "model": settings.llm_model, "base_url": settings.llm_base_url, "runs": args.runs,
                 "scenarios": len(scs), "scenario_ids": [s["id"] for s in scs], "conditions": conditions,
                 "max_revisions": settings.max_revisions, "weather": "fixture", "git": git_meta(),
                 "python": platform.python_version(), "wall_clock_s": round(time.time() - t_start, 1),
                 "args": vars(args)},
        "validity": {"valid": valid, "aborted": ABORT.is_set(), "skipped_runs": skipped,
                     "infra_error_turns": infra_turns, "infra_error_rate": infra_rate,
                     "sample_errors": sample_errors},
        "conditions": {c: {"summary": summarize(rs), "results": rs} for c, rs in results.items()},
    }
    reference = "multi" if "multi" in results else next(iter(results), None)
    if len(results) > 1 and reference:
        report["comparisons"] = compare(results, reference)

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"_{args.label}" if args.label else "")
    if not valid:
        stamp += "_INVALID"
    payload = json.dumps(report, indent=2, ensure_ascii=False, default=str)
    (RESULTS_DIR / f"{stamp}.json").write_text(payload, encoding="utf-8")
    if valid:  # never let a broken run become "latest" or poison the learning data
        (RESULTS_DIR / "latest.json").write_text(payload, encoding="utf-8")
        if not args.no_experience:
            n = append_jsonl(RESULTS_DIR / "experience.jsonl", experience)
            print(f"Experience log: +{n} records -> {RESULTS_DIR / 'experience.jsonl'}")
    print(f"Report: {RESULTS_DIR / (stamp + '.json')}")
    print_report(report, args.verbose)
    if not valid:
        print(f"\n*** INVALID RUN: {infra_turns}/{len(turns_all)} turns hit provider errors "
              f"({infra_rate:.1%}), {skipped} scenario runs skipped{' (aborted: out of credits)' if ABORT.is_set() else ''}.\n"
              f"*** Do not report these numbers. latest.json and the experience log were NOT updated.")
        for e in sample_errors:
            print(f"    e.g. {e}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
