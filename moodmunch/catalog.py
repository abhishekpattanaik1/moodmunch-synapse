"""Dish catalog loader."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from .config import ROOT
from .schemas import Dish


def load_catalog(path: Optional[str] = None) -> Dict[str, Dish]:
    p = Path(path) if path else ROOT / "data" / "dishes.json"
    with open(p, encoding="utf-8") as fh:
        rows = json.load(fh)
    return {r["id"]: Dish.from_dict(r) for r in rows}
