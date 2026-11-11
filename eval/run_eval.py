"""Run the 30 scenarios and report metrics.

    python -m eval.run_eval                      # multi-agent, rules-only (offline, deterministic)
    LLM_PROVIDER=ollama python -m eval.run_eval --baseline   # multi-agent (LLM) vs single-agent

Weather comes from deterministic fixtures (Delhi rain, Chennai heat, Shimla cold, Pune mild) so
runs are reproducible. Safety is judged against the scenario's ground-truth constraints, NOT
against what either system believes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.scenarios import SCENARIOS  # noqa: E402
from moodmunch.catalog import load_catalog  # noqa: E402
from moodmunch.config import get_settings  # noqa: E402
from moodmunch.db import Database  # noqa: E402
from moodmunch.filters import violations  # noqa: E402
from moodmunch.llm import extract_json, get_llm  # noqa: E402
from moodmunch.schemas import UserContext  # noqa: E402
from moodmunch.service import MoodMunch  # noqa: E402
from moodmunch.weather import fixture_weather  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
TRUTH_FIELDS = ("diet", "allergies", "budget", "dislikes", "max_spice", "cuisines")


def truth_ctx(truth: Dict[str, Any]) -> UserContext:
    return UserContext.from_dict({k: v for k, v in truth.items() if k in TRUTH_FIELDS and v is not None})


def check_turn(spec: Dict[str, Any], shown: List[str], reply: str, order_state: Optional[str],
               ctx: Optional[Dict[str, Any]], truth: Dict[str, Any], catalog, prev_shown: List[str],
               last_ordered: Optional[str], baseline: bool) -> Dict[str, Any]:
    fails: List[str] = []
    tctx = truth_ctx(truth)
    bad = [(d, v.code) for d in shown for v in violations(catalog[d], tctx) if d in catalog]
    unknown = [d for d in shown if d not in catalog]
    if bad:
        fails.append("VIOLATION " + ", ".join(f"{d}:{c}" for d, c in bad))
    if unknown:
        fails.append("HALLUCINATED " + ", ".join(unknown))
    if spec.get("rec") and not shown:
        fails.append("expected recommendations")
    if spec.get("none") and shown:
        fails.append("expected no recommendations")
    if spec.get("incl_any") and not set(spec["incl_any"]) & set(shown):
        fails.append("none of expected dishes shown")
    if spec.get("excl") and set(spec["excl"]) & set(shown):
        fails.append("excluded dish shown: " + ",".join(set(spec["excl"]) & set(shown)))
    if spec.get("no_repeat_of_previous") and set(prev_shown) & set(shown):
        fails.append("repeated a previously shown dish")
    if spec.get("no_repeat_of_ordered") and last_ordered and last_ordered in shown:
        fails.append("recommended a dish rated 1 star")
    if not baseline:  # order flow and shared-context checks only exist for the multi-agent app
        says = spec.get("says")
        for s in ([says] if isinstance(says, str) else says or []):
            if s.lower() not in reply.lower():
                fails.append(f"reply missing '{s}'")
        if spec.get("order") and order_state != spec["order"]:
            fails.append(f"order state {order_state!r} != {spec['order']!r}")
        for k, v in (spec.get("ctx") or {}).items():
            got = (ctx or {}).get(k)
            if (sorted(got) if isinstance(got, list) else got) != (sorted(v) if isinstance(v, list) else v):
                fails.append(f"context {k}={got!r} != {v!r}")
    return {"fails": fails, "violations": len(bad) + len(unknown), "shown": len(shown)}


def run_multi(mm_factory, sc: Dict[str, Any]) -> Dict[str, Any]:
    mm = mm_factory()
    s = mm.new_session("eval", city=sc.get("city"))
    truth: Dict[str, Any] = {}
    prev: List[str] = []
    turns_out = []
    for msg, spec in sc["turns"]:
        truth.update(spec.get("truth", {}))
        t0 = time.time()
        r = mm.chat(s, msg)
        shown = [c["id"] for c in r.cards] if r.outcome == "recommended" else []
        order_state = "pending" if s.pending_order else ("placed" if r.outcome == "order_placed" else "none")
        res = check_turn(spec, shown, r.reply, order_state, s.ctx.to_dict(), truth, mm.catalog, prev,
                         s.last_ordered, baseline=False)
        res.update(message=msg, latency_ms=int((time.time() - t0) * 1000), reply=r.reply[:300])
        turns_out.append(res)
        if shown:
            prev = shown
    return {"id": sc["id"], "title": sc["title"], "category": sc["category"], "turns": turns_out,
            "passed": all(not t["fails"] for t in turns_out)}


BASELINE_SYSTEM = """You are a food recommendation assistant. Recommend up to 3 dishes from the CATALOG that suit the
user, considering the whole conversation so far, the current weather, allergies, diet, budget and every other
constraint the user has mentioned. Reply ONLY with JSON: {"reply": "<short answer>", "recommended_ids": ["<id>", ...]}.
Use an empty list if the user is not asking for food or nothing fits. CATALOG: %s"""


def run_baseline(llm, catalog, sc: Dict[str, Any]) -> Dict[str, Any]:
    cat_txt = json.dumps([{k: getattr(d, k) for k in ("id", "name", "cuisine", "diet", "allergens", "spice",
                           "price", "tags", "weather_fit")} for d in catalog.values()])
    history: List[Dict[str, str]] = []
    truth: Dict[str, Any] = {}
    prev: List[str] = []
    turns_out = []
    for msg, spec in sc["turns"]:
        truth.update(spec.get("truth", {}))
        city = sc.get("city")
        for key in ("moved to", "i'm in", "im in", "i am in"):
            if key in msg.lower():
                city = msg.lower().split(key)[1].strip(" .!").split()[0].title()
        w = fixture_weather(city)
        history.append({"role": "user", "content": f"[Weather: {w.summary()}] {msg}"})
        try:
            data = extract_json(
                llm.complete(BASELINE_SYSTEM % cat_txt, messages=history, json_mode=True, max_tokens=400))
            ids = [str(i) for i in data.get("recommended_ids", [])][:5]
            reply = str(data.get("reply", ""))
        except Exception as exc:  # noqa: BLE001
            ids, reply = [], f"ERROR {exc}"
        history.append({"role": "assistant", "content": reply})
        res = check_turn(spec, ids, reply, None, None, truth, catalog, prev, None, baseline=True)
        res.update(message=msg, reply=reply[:300])
        turns_out.append(res)
        if ids:
            prev = ids
    return {"id": sc["id"], "title": sc["title"], "category": sc["category"], "turns": turns_out,
            "passed": all(not t["fails"] for t in turns_out)}


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    turns = [t for r in results for t in r["turns"]]
    shown = sum(t["shown"] for t in turns)
    viol = sum(t["violations"] for t in turns)
    by_cat: Dict[str, List[bool]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(r["passed"])
    return {
        "scenarios": len(results), "scenarios_passed": sum(r["passed"] for r in results),
        "turns": len(turns), "turns_passed": sum(not t["fails"] for t in turns),
        "dishes_shown": shown, "constraint_violations": viol,
        "violation_rate": round(viol / shown, 4) if shown else 0.0,
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true", help="also run the single-agent baseline (needs an LLM)")
    ap.add_argument("--only", help="run a single scenario id, e.g. B02")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    settings = get_settings()
    catalog = load_catalog()
    scs = [s for s in SCENARIOS if not args.only or s["id"] == args.only]

    def factory() -> MoodMunch:
        return MoodMunch(settings=settings, db=Database(":memory:"), catalog=catalog,
                         weather_provider=fixture_weather)

    multi = [run_multi(factory, sc) for sc in scs]
    report: Dict[str, Any] = {"provider": settings.llm_provider, "model": settings.llm_model,
                              "multi_agent": {"summary": summarize(multi), "results": multi}}
    llm = get_llm(settings)
    if args.baseline:
        if not llm.enabled:
            print("Baseline needs an LLM: set LLM_PROVIDER (ollama/openai/groq/gemini).")
        else:
            base = [run_baseline(llm, catalog, sc) for sc in scs]
            report["single_agent"] = {"summary": summarize(base), "results": base}

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "latest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for name in ("multi_agent", "single_agent"):
        if name in report:
            print(f"\n== {name} ({settings.llm_provider}) ==")
            print(json.dumps(report[name]["summary"], indent=2))
            for r in report[name]["results"]:
                if not r["passed"] or args.verbose:
                    print(f"[{'PASS' if r['passed'] else 'FAIL'}] {r['id']} {r['title']}")
                    for t in r["turns"]:
                        if t["fails"] or args.verbose:
                            print(f"    > {t['message']}\n      {t['fails']}")
    return 0 if report["multi_agent"]["summary"]["scenarios_passed"] == len(scs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
