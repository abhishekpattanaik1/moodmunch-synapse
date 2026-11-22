"""Experience log: (context, action, reward) records for the self-improving loop.

Every record describes one recommendation decision:
  context  - the shared state the agents acted on (constraints, weather, turn depth)
  action   - the dishes shown, each with the ranker's feature vector
  reward   - a scalar outcome plus the reasons behind it

The evaluation harness writes these with an *offline* reward (did the turn pass its
ground-truth checks?). The same schema is meant for *online* rewards from real users
(order placed, star rating, "show me something else"), so a learned ranker or a
contextual bandit can train on both sources without a format change. Records are
JSON Lines: append-only, one decision per line.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .filters import RANK_FEATURES, dish_features
from .schemas import Dish, UserContext, Weather

SCHEMA_VERSION = 1
_write_lock = threading.Lock()


def build_record(
    *,
    source: str,
    catalog: Dict[str, Dish],
    ctx: Optional[UserContext],
    weather: Optional[Weather],
    shown: Sequence[str],
    reward: float,
    reward_reasons: Iterable[str] = (),
    favorites: Iterable[str] = (),
    ratings: Optional[Dict[str, int]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """One decision. `source` is e.g. "eval:multi" or "live:order"."""
    favs = list(favorites)
    action: List[Dict[str, Any]] = []
    for rank, dish_id in enumerate(shown):
        dish = catalog.get(dish_id)
        feats = dish_features(dish, ctx, weather, favs, ratings) if dish is not None and ctx is not None else {}
        action.append({"dish_id": dish_id, "rank": rank, "known": dish is not None,
                       "features": [feats.get(name, 0.0) for name in RANK_FEATURES] if feats else None})
    return {
        "schema": SCHEMA_VERSION,
        "source": source,
        "feature_names": list(RANK_FEATURES),
        "context": {
            "constraints": ctx.to_dict() if ctx is not None else None,
            "weather": ({"bucket": weather.bucket, "rainy": weather.rainy, "temp_c": weather.temp_c}
                        if weather is not None else None),
        },
        "action": action,
        "reward": float(reward),
        "reward_reasons": list(reward_reasons),
        "meta": meta or {},
    }


def append_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> int:
    """Append records to a JSON Lines file (thread-safe within one process)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with _write_lock, path.open("a", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            count += 1
    return count
