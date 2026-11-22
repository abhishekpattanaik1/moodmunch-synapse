"""Learning the ranker: offline fitting from the experience log, and online adaptation in simulation.

The production ranker is linear, score = w · dish_features(...) (moodmunch/filters.py), and
safety filtering happens *before* ranking. So learning can only reorder dishes that are already
safe: the self-improving loop never touches allergy, diet or budget enforcement.

    python -m eval.learn_ranker offline                 # fit w from eval/results/experience.jsonl
    python -m eval.learn_ranker simulate --users 50     # LinUCB vs hand-set weights, simulated users

offline   Pairwise logistic regression (RankNet-style) on (relevant, non-relevant) dish pairs.
          Contexts come from the experience log (what the agents believed); relevance labels come
          from the scenarios' `incl_any` sets. Leave-one-scenario-out CV, Hit@3 / MRR vs hand weights.
          Reports how many labelled decisions exist, because that bounds what can be concluded.

simulate  Each simulated user has hidden preference weights over the same features (hand weights
          perturbed per user, so some users ignore weather, some chase cravings, ...). Each round
          samples a context (weather, needs, a craving), applies the real safety filters to the real
          catalog, and the policy shows its top dish. The user accepts with probability
          sigmoid(utility - mean pool utility). Policies:
            random        uniform over the safe pool
            hand          fixed RANK_WEIGHTS (today's system)
            global-ucb    one LinUCB model shared by all users (learns the population)
            user-ucb      per-user LinUCB with a ridge prior centred on RANK_WEIGHTS
                          (cold start = today's behaviour, then personalises)
          Metric: cumulative expected regret vs the oracle, late-round acceptance rate, and how well
          user-ucb recovers each user's hidden weights (cosine similarity). Repeated over seeds.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval import stats  # noqa: E402
from eval.scenarios import SCENARIOS  # noqa: E402
from moodmunch.catalog import load_catalog  # noqa: E402
from moodmunch.filters import RANK_FEATURES, RANK_WEIGHTS, dish_features, eligible_dishes  # noqa: E402
from moodmunch.schemas import Dish, UserContext, Weather  # noqa: E402
from moodmunch.weather import fixture_weather  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
HAND = np.array([RANK_WEIGHTS[f] for f in RANK_FEATURES], dtype=float)


def feature_matrix(pool: Sequence[Dish], ctx: UserContext, weather: Optional[Weather],
                   favorites: Sequence[str] = (), ratings: Optional[Dict[str, int]] = None) -> np.ndarray:
    return np.array([[dish_features(d, ctx, weather, favorites, ratings)[f] for f in RANK_FEATURES]
                     for d in pool], dtype=float).reshape(len(pool), len(RANK_FEATURES))


def ranked_ids(pool: Sequence[Dish], X: np.ndarray, w: np.ndarray) -> List[str]:
    scores = X @ w
    order = sorted(range(len(pool)), key=lambda i: (-scores[i], pool[i].price, pool[i].name))  # app tie-break
    return [pool[i].id for i in order]


# ============================================================================ offline
def _weather_from_log(w: Optional[Dict[str, Any]]) -> Optional[Weather]:
    if not w:
        return None
    return Weather(bucket=w.get("bucket"), rainy=bool(w.get("rainy")), temp_c=w.get("temp_c"), source="log")


def load_labelled(path: Path, catalog: Dict[str, Dish]) -> List[Dict[str, Any]]:
    """Unique (scenario, turn, context) decisions that have positive relevance labels."""
    specs = {(s["id"], i): spec for s in SCENARIOS for i, (_, spec) in enumerate(s["turns"])}
    seen, out = set(), []
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        meta = rec.get("meta", {})
        spec = specs.get((meta.get("scenario"), meta.get("turn")))
        constraints = (rec.get("context") or {}).get("constraints")
        if not spec or not spec.get("incl_any") or not constraints:
            continue
        key = (meta["scenario"], meta["turn"], json.dumps(constraints, sort_keys=True),
               json.dumps(rec["context"].get("weather"), sort_keys=True))
        if key in seen:  # repeated runs with identical state add no information
            continue
        seen.add(key)
        ctx = UserContext.from_dict({k: v for k, v in constraints.items() if k != "excluded_ids"})
        weather = _weather_from_log(rec["context"].get("weather"))
        pool = eligible_dishes(catalog, ctx, weather)
        positives = set(spec["incl_any"]) & {d.id for d in pool}
        if not pool or not positives or len(positives) == len(pool):
            continue
        out.append({"scenario": meta["scenario"], "turn": meta["turn"], "pool": pool,
                    "X": feature_matrix(pool, ctx, weather), "positives": positives})
    return out


def fit_pairwise(decisions: List[Dict[str, Any]], l2: float = 0.1, lr: float = 0.5, epochs: int = 400) -> np.ndarray:
    """RankNet-style logistic loss on feature differences of (positive, negative) pairs."""
    diffs = []
    for d in decisions:
        ids = [x.id for x in d["pool"]]
        pos = [i for i, k in enumerate(ids) if k in d["positives"]]
        neg = [i for i, k in enumerate(ids) if k not in d["positives"]]
        diffs += [d["X"][p] - d["X"][n] for p in pos for n in neg]
    w = np.zeros(len(RANK_FEATURES))
    if not diffs:
        return w
    D = np.array(diffs)
    for _ in range(epochs):
        margin = D @ w
        grad = -(D * (1 / (1 + np.exp(margin)))[:, None]).mean(axis=0) + l2 * w
        w -= lr * grad
    return w


def rank_metrics(decisions: List[Dict[str, Any]], w: np.ndarray) -> Dict[str, float]:
    hits, rr = [], []
    for d in decisions:
        order = ranked_ids(d["pool"], d["X"], w)
        first = next((i for i, k in enumerate(order) if k in d["positives"]), None)
        hits.append(float(first is not None and first < 3))
        rr.append(1.0 / (first + 1) if first is not None else 0.0)
    return {"hit_at_3": stats.mean(hits), "mrr": stats.mean(rr), "n": len(decisions)}


def run_offline(args: argparse.Namespace) -> Dict[str, Any]:
    catalog = load_catalog()
    path = Path(args.log)
    if not path.exists():
        raise SystemExit(f"No experience log at {path}. Run `python -m eval.run_eval` first.")
    decisions = load_labelled(path, catalog)
    scenarios = sorted({d["scenario"] for d in decisions})
    folds = []
    for held in scenarios:  # leave-one-scenario-out: never evaluate on a scenario used for fitting
        train = [d for d in decisions if d["scenario"] != held]
        test = [d for d in decisions if d["scenario"] == held]
        w = fit_pairwise(train, l2=args.l2)
        folds.append({"held_out": held, "hand": rank_metrics(test, HAND), "learned": rank_metrics(test, w)})
    w_all = fit_pairwise(decisions, l2=args.l2)

    def pooled(key: str, metric: str) -> float:
        return stats.mean([f[key][metric] for f in folds for _ in range(f[key]["n"])])

    report = {
        "mode": "offline", "log": str(path), "labelled_decisions": len(decisions),
        "labelled_scenarios": scenarios,
        "cv": {"hand": {"hit_at_3": pooled("hand", "hit_at_3"), "mrr": pooled("hand", "mrr")},
               "learned": {"hit_at_3": pooled("learned", "hit_at_3"), "mrr": pooled("learned", "mrr")}},
        "folds": folds,
        "weights": {"features": list(RANK_FEATURES), "hand": HAND.tolist(), "learned_all_data": w_all.tolist()},
        "sufficient_data": len(scenarios) >= 10 and len(decisions) >= 30,
    }
    print(f"Labelled decisions: {len(decisions)} from {len(scenarios)} scenarios {scenarios}")
    if not report["sufficient_data"]:
        print("WARNING: too few labelled decisions for a reliable estimate (need >=10 scenarios, >=30 decisions).\n"
              "         Treat the comparison as a pipeline check, not a result. More labels or live rewards needed.")
    for k in ("hand", "learned"):
        print(f"  {k:8} Hit@3={report['cv'][k]['hit_at_3']:.3f}  MRR={report['cv'][k]['mrr']:.3f}  (LOSO CV)")
    print("  weights  " + ", ".join(f"{f}={h:+.2f}->{l:+.2f}" for f, h, l in zip(RANK_FEATURES, HAND, w_all)))
    return report


# ============================================================================ simulate
NEEDS = ["hot_served", "cold_served", "healthy", "comfort", "spicy", "light", "filling", "protein", "sweet",
         "quick", "snack", "soup"]
CITIES = ["Delhi", "Chennai", "Shimla", "Pune", None]
DIETS = [None, None, "vegetarian", "vegan", "eggetarian"]


def sample_user(rng: random.Random, catalog: Dict[str, Dish]) -> Dict[str, Any]:
    """Hidden preferences = hand weights rescaled per feature (log-normal), sometimes ignored."""
    theta = np.array([h * math.exp(rng.gauss(0, 0.8)) * (0.0 if rng.random() < 0.2 else 1.0) for h in HAND])
    ids = list(catalog)
    return {"theta": theta, "diet": rng.choice(DIETS), "favorites": rng.sample(ids, 3),
            "ratings": {i: 5 for i in rng.sample(ids, 3)}}


def sample_context(rng: random.Random, user: Dict[str, Any], catalog: Dict[str, Dish]) -> Tuple[UserContext, Optional[Weather]]:
    craving = rng.choice(list(catalog.values())).name.split()[-1].lower() if rng.random() < 0.4 else None
    ctx = UserContext(diet=user["diet"], needs=rng.sample(NEEDS, rng.choice([1, 1, 2])),
                      wants=[craving] if craving else [])
    city = rng.choice(CITIES)
    return ctx, (fixture_weather(city) if city else None)


class LinUCB:
    """Ridge-regression LinUCB; prior mean theta0 (ridge pulls towards it, not towards zero)."""

    def __init__(self, dim: int, alpha: float, lam: float, theta0: Optional[np.ndarray] = None):
        self.A = lam * np.eye(dim)
        self.b = lam * (theta0 if theta0 is not None else np.zeros(dim))
        self.alpha = alpha

    @property
    def theta(self) -> np.ndarray:
        return np.linalg.solve(self.A, self.b)

    def choose(self, X: np.ndarray) -> int:
        A_inv = np.linalg.inv(self.A)
        ucb = X @ self.theta + self.alpha * np.sqrt(np.einsum("ij,jk,ik->i", X, A_inv, X))
        return int(np.argmax(ucb))

    def update(self, x: np.ndarray, reward: float) -> None:
        self.A += np.outer(x, x)
        self.b += reward * x


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def simulate_once(seed: int, n_users: int, rounds: int, catalog: Dict[str, Dish], alpha: float,
                  lam: float) -> Dict[str, Any]:
    rng = random.Random(seed)
    users = [sample_user(rng, catalog) for _ in range(n_users)]
    dim = len(RANK_FEATURES)
    global_ucb = LinUCB(dim, alpha, lam, HAND / 5)  # rewards are in [0,1]; scale the prior accordingly
    user_ucb = [LinUCB(dim, alpha, lam, HAND / 5) for _ in users]
    policies = ("random", "hand", "global-ucb", "user-ucb")
    regret = {p: np.zeros(rounds) for p in policies}
    accept = {p: np.zeros(rounds) for p in policies}
    for t in range(rounds):
        for u_idx, user in enumerate(users):
            ctx, weather = sample_context(rng, user, catalog)
            pool = eligible_dishes(catalog, ctx, weather, user["ratings"])
            if len(pool) < 2:
                continue
            X = feature_matrix(pool, ctx, weather, user["favorites"], user["ratings"])
            util = X @ user["theta"]
            p_accept = _sigmoid(util - util.mean())
            best = float(p_accept.max())
            top_hand = ranked_ids(pool, X, HAND)[0]  # exactly what the app shows first
            picks = {"random": rng.randrange(len(pool)),
                     "hand": next(i for i, d in enumerate(pool) if d.id == top_hand),
                     "global-ucb": global_ucb.choose(X), "user-ucb": user_ucb[u_idx].choose(X)}
            for p, i in picks.items():
                r = 1.0 if rng.random() < p_accept[i] else 0.0
                regret[p][t] += best - float(p_accept[i])
                accept[p][t] += float(p_accept[i])
                if p == "global-ucb":
                    global_ucb.update(X[i], r)
                elif p == "user-ucb":
                    user_ucb[u_idx].update(X[i], r)
    cos = []
    for user, model in zip(users, user_ucb):
        a, b = model.theta, user["theta"]
        if np.linalg.norm(a) > 0 and np.linalg.norm(b) > 0:
            cos.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
    hand_cos = [float(HAND @ u["theta"] / (np.linalg.norm(HAND) * np.linalg.norm(u["theta"])))
                for u in users if np.linalg.norm(u["theta"]) > 0]
    late = slice(int(rounds * 0.75), rounds)
    return {"seed": seed,
            "cumulative_regret": {p: float(regret[p].sum() / n_users) for p in policies},
            "late_accept_rate": {p: float(accept[p][late].sum() / (n_users * (late.stop - late.start))) for p in policies},
            "regret_curve": {p: (np.cumsum(regret[p]) / n_users).round(3).tolist() for p in policies},
            "weight_recovery_cosine": {"user-ucb": stats.mean(cos), "hand": stats.mean(hand_cos)}}


def run_simulate(args: argparse.Namespace) -> Dict[str, Any]:
    catalog = load_catalog()
    runs = [simulate_once(args.seed + s, args.users, args.rounds, catalog, args.alpha, args.lam)
            for s in range(args.seeds)]
    policies = list(runs[0]["cumulative_regret"])

    def agg(key: str, p: str) -> Dict[str, Any]:
        vals = [r[key][p] for r in runs]
        return {"mean": stats.mean(vals), "ci95": stats.bootstrap_mean_ci(vals)}

    report = {"mode": "simulate", "users": args.users, "rounds": args.rounds, "seeds": args.seeds,
              "alpha": args.alpha, "lambda": args.lam,
              "cumulative_regret": {p: agg("cumulative_regret", p) for p in policies},
              "late_accept_rate": {p: agg("late_accept_rate", p) for p in policies},
              "weight_recovery_cosine": {k: stats.mean([r["weight_recovery_cosine"][k] for r in runs])
                                         for k in ("user-ucb", "hand")},
              "runs": runs}
    print(f"Simulated {args.users} users x {args.rounds} rounds x {args.seeds} seeds "
          f"(real catalog + real safety filters; hidden per-user preferences)")
    print(f"{'policy':11} {'cum. regret / user (95% CI)':30} {'accept rate, last 25% of rounds':30}")
    for p in policies:
        cr, ar = report["cumulative_regret"][p], report["late_accept_rate"][p]
        print(f"{p:11} {stats.fmt_ci(cr['mean'], cr['ci95'], pct=False):30} {stats.fmt_ci(ar['mean'], ar['ci95']):30}")
    wr = report["weight_recovery_cosine"]
    print(f"Hidden-preference recovery (cosine to true weights): user-ucb={wr['user-ucb']:.3f}  hand={wr['hand']:.3f}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    off = sub.add_parser("offline", help="fit weights from the experience log")
    off.add_argument("--log", default=str(RESULTS_DIR / "experience.jsonl"))
    off.add_argument("--l2", type=float, default=0.1)
    sim = sub.add_parser("simulate", help="online learning with simulated users")
    sim.add_argument("--users", type=int, default=50)
    sim.add_argument("--rounds", type=int, default=40)
    sim.add_argument("--seeds", type=int, default=5)
    sim.add_argument("--seed", type=int, default=17)
    sim.add_argument("--alpha", type=float, default=0.3, help="LinUCB exploration strength")
    sim.add_argument("--lam", type=float, default=2.0, help="ridge strength (pull towards hand prior)")
    args = ap.parse_args()
    report = run_offline(args) if args.mode == "offline" else run_simulate(args)
    report["timestamp"] = datetime.now().isoformat(timespec="seconds")
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"learn_{args.mode}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"Report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
