"""Typed shared context passed between agents.

Everything the agents need to agree on lives in these small dataclasses:
`UserContext` (constraints), `Weather` (timestamped evidence), `Parsed`
(what the Dialogue agent understood) and `Session` (per-conversation state).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import TypedDict

# Least -> most permissive. A dish is allowed when its rank <= the user's rank.
DIET_RANK = {"vegan": 0, "vegetarian": 1, "eggetarian": 2, "non_veg": 3}
DIET_LABEL = {
    "vegan": "Vegan",
    "vegetarian": "Vegetarian",
    "eggetarian": "Contains egg",
    "non_veg": "Non-veg",
}

# Fields that persist across sessions (stored in SQLite) when stated as lasting.
SAVED_FIELDS = ("diet", "allergies", "dislikes", "city", "address", "payment", "max_spice")
# Fields that change what we should recommend.
RECOMMENDATION_FIELDS = (
    "diet", "allergies", "dislikes", "city", "budget", "max_spice", "cuisines", "needs", "wants",
    "item_type", "serving_temperature", "requested_diet",
)
LIST_FIELDS = ("allergies", "dislikes", "cuisines", "needs", "wants", "excluded_ids")


@dataclass
class Dish:
    id: str
    name: str
    cuisine: str
    diet: str
    allergens: List[str]
    spice: int
    price: int
    tags: List[str]
    weather_fit: List[str]
    calories: int
    protein: int
    fat: int
    ingredients: List[str]
    description: str = ""
    item_type: str = "food"  # food | drink | combo
    image: str = ""  # optional photo URL; local photos go in assets/dishes/<id>.jpg

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Dish":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class UserContext:
    """Structured constraints shared by every agent (the 'context' that must not be lost)."""

    city: Optional[str] = None
    requested_diet: Optional[str] = None  # explicit choice for this recommendation
    item_type: Optional[str] = None  # requested food | drink | combo
    serving_temperature: Optional[str] = None  # requested hot | cold
    diet: Optional[str] = None  # most permissive diet allowed; None = no restriction
    allergies: List[str] = field(default_factory=list)
    dislikes: List[str] = field(default_factory=list)
    budget: Optional[int] = None
    max_spice: Optional[int] = None  # 0 none .. 3 hot; None = no limit
    cuisines: List[str] = field(default_factory=list)  # requested cuisines (hard filter)
    needs: List[str] = field(default_factory=list)  # tags the user wants (soft ranking)
    wants: List[str] = field(default_factory=list)  # specific foods asked for ("pasta", "chicken")
    excluded_ids: List[str] = field(default_factory=list)  # rejected during this session
    address: Optional[str] = None
    payment: str = "UPI (Simulated)"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "UserContext":
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in known})

    def copy(self) -> "UserContext":
        return UserContext.from_dict(asdict(self))

    def summary(self) -> str:
        parts = []
        if self.city:
            parts.append(f"city={self.city}")
        if self.requested_diet:
            parts.append(f"requested_diet={self.requested_diet}")
        if self.item_type:
            parts.append(f"item_type={self.item_type}")
        if self.serving_temperature:
            parts.append(f"serving_temperature={self.serving_temperature}")
        if self.diet:
            parts.append(f"diet={self.diet}")
        if self.allergies:
            parts.append("allergies=" + ",".join(self.allergies))
        if self.dislikes:
            parts.append("dislikes=" + ",".join(self.dislikes))
        if self.budget:
            parts.append(f"budget<=Rs{self.budget}")
        if self.max_spice is not None:
            parts.append(f"max_spice={self.max_spice}")
        if self.cuisines:
            parts.append("cuisines=" + ",".join(self.cuisines))
        if self.needs:
            parts.append("mood=" + ",".join(self.needs))
        if self.wants:
            parts.append("craving=" + ",".join(self.wants))
        return "; ".join(parts) or "no constraints"


@dataclass
class Weather:
    city: Optional[str] = None
    temp_c: Optional[float] = None
    feels_like_c: Optional[float] = None
    humidity: Optional[int] = None
    wind_kmh: Optional[float] = None
    description: str = ""
    main: str = ""
    bucket: Optional[str] = None  # "cold" | "mild" | "hot" | None (unknown)
    rainy: bool = False
    source: str = "none"  # openweather | cache | fixture | fallback | none
    fetched_at: float = field(default_factory=time.time)
    evidence_id: str = ""
    error: Optional[str] = None

    @property
    def known(self) -> bool:
        return self.bucket is not None

    def summary(self) -> str:
        if not self.known:
            return "weather unavailable"
        out = f"{self.temp_c:.0f}°C"
        if self.feels_like_c is not None:
            out += f" (feels like {self.feels_like_c:.0f}°C)"
        if self.description:
            out += f", {self.description}"
        if self.humidity is not None:
            out += f", humidity {self.humidity}%"
        return out


@dataclass
class Update:
    """One change to the user context extracted from a message."""

    field: str
    op: str  # set | add | remove | clear
    value: Any = None
    scope: str = "session"  # saved | session


@dataclass
class Parsed:
    intent: str = "other"
    updates: List[Update] = field(default_factory=list)
    dish_ref: Optional[str] = None
    dish_refs: List[str] = field(default_factory=list)
    rating: Optional[int] = None
    comment: Optional[str] = None
    clarification: Optional[str] = None
    source: str = "llm"
    answer: Optional[str] = None


@dataclass
class Session:
    session_id: str
    user_id: str
    ctx: UserContext
    last_shown: List[str] = field(default_factory=list)
    pending_order: Optional[Dict[str, Any]] = None
    last_ordered: Optional[str] = None
    last_weather: Optional[Weather] = None
    history: List[Dict[str, str]] = field(default_factory=list)
    turn: int = 0


class DishCard(TypedDict):
    id: str
    name: str
    price: int
    cuisine: str
    diet: str
    spice: int
    calories: int
    protein: int
    fat: int
    description: str
    ingredients: List[str]
    reason: str
    favorite: bool


class TraceEvent(TypedDict):
    agent: str
    summary: str
    data: Dict[str, Any]


class OrderReceipt(TypedDict):
    order_id: str
    dish_id: str
    dish_name: str
    price: int
    address: Optional[str]
    payment: str
    status: str


class TurnResult(BaseModel):
    model_config = ConfigDict(strict=True)

    reply: str
    reply_compact: str = ""  # reply without the dish list (the UI shows cards instead)
    cards: List[DishCard] = Field(default_factory=list)
    outcome: str = ""
    intent: str = ""
    trace: List[TraceEvent] = Field(default_factory=list)
    weather: Optional[Weather] = None
    order: Optional[OrderReceipt] = None
    latency_ms: int = Field(default=0, ge=0)


def to_jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses (and containers of them) to plain JSON types."""
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: to_jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    return obj
