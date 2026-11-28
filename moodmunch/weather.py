"""Weather evidence: OpenWeather client with caching, graceful fallback and test fixtures."""
from __future__ import annotations

import time
from urllib.parse import quote
from typing import Callable, Dict, Optional, Tuple

import requests

from .config import Settings, get_settings
from .schemas import Weather

COLD_BELOW = 16.0  # °C
HOT_FROM = 30.0  # °C
CACHE_TTL = 600  # seconds
RAIN_MAIN = {"rain", "drizzle", "thunderstorm"}

_cache: Dict[str, Tuple[float, Weather]] = {}


def classify(temp_c: float) -> str:
    if temp_c < COLD_BELOW:
        return "cold"
    if temp_c >= HOT_FROM:
        return "hot"
    return "mild"


def _slug(city: str) -> str:
    return quote("-".join(city.lower().split()), safe="-")


def fetch_openweather(city: str, api_key: str, timeout: float = 6.0) -> Weather:
    resp = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={"q": city, "appid": api_key, "units": "metric"},
        timeout=timeout,
    )
    if resp.status_code == 404:
        return Weather(city=city, source="fallback", error=f"City '{city}' not found")
    resp.raise_for_status()
    d = resp.json()
    main = (d.get("weather") or [{}])[0]
    temp = float(d["main"]["temp"])
    now = time.time()
    return Weather(
        city=d.get("name") or city,
        temp_c=temp,
        feels_like_c=float(d["main"].get("feels_like", temp)),
        humidity=int(d["main"].get("humidity", 0)),
        wind_kmh=round(float(d.get("wind", {}).get("speed", 0.0)) * 3.6, 1),
        description=main.get("description", ""),
        main=main.get("main", ""),
        bucket=classify(temp),
        rainy=main.get("main", "").lower() in RAIN_MAIN,
        source="openweather",
        fetched_at=now,
        evidence_id=f"wx-{_slug(city)}-{int(now)}",
    )


def get_weather(city: Optional[str], settings: Optional[Settings] = None) -> Weather:
    """Never raises: failures come back as a Weather with source='fallback' and an error."""
    settings = settings or get_settings()
    if not city:
        return Weather(source="none")
    if settings.weather_mode == "fixture":
        return fixture_weather(city)
    key = city.lower()
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < CACHE_TTL:
        w = hit[1]
        return Weather(**{**w.__dict__, "source": "cache"})
    if not settings.openweather_api_key:
        return Weather(city=city, source="fallback", error="OPENWEATHER_API_KEY is not set")
    try:
        w = fetch_openweather(city, settings.openweather_api_key)
    except Exception as exc:  # network, timeout, bad key, JSON...
        return Weather(city=city, source="fallback", error=f"Weather lookup failed: {exc}")
    if w.known:
        _cache[key] = (time.time(), w)
    return w


# ---- deterministic fixtures (tests, evaluation, offline demo) ------------------------
_FIXTURES = {
    "delhi": dict(temp_c=24, feels_like_c=26, humidity=82, wind_kmh=12, description="light rain",
                  main="Rain", rainy=True),
    "chennai": dict(temp_c=35, feels_like_c=40, humidity=70, wind_kmh=15, description="clear sky",
                    main="Clear", rainy=False),
    "shimla": dict(temp_c=6, feels_like_c=3, humidity=60, wind_kmh=10, description="overcast clouds",
                   main="Clouds", rainy=False),
    "pune": dict(temp_c=26, feels_like_c=27, humidity=55, wind_kmh=9, description="scattered clouds",
                 main="Clouds", rainy=False),
    "bengaluru": dict(temp_c=22, feels_like_c=22, humidity=65, wind_kmh=14, description="scattered clouds",
                      main="Clouds", rainy=False),
    "bhubaneswar": dict(temp_c=29, feels_like_c=32, humidity=75, wind_kmh=8, description="broken clouds",
                        main="Clouds", rainy=False),
    "hyderabad": dict(temp_c=19, feels_like_c=19, humidity=59, wind_kmh=11, description="haze",
                      main="Haze", rainy=False),
    "jaipur": dict(temp_c=31, feels_like_c=30, humidity=40, wind_kmh=12, description="clear sky",
                   main="Clear", rainy=False),
    "kolkata": dict(temp_c=28, feels_like_c=31, humidity=80, wind_kmh=10, description="haze",
                    main="Haze", rainy=False),
    "lucknow": dict(temp_c=25, feels_like_c=25, humidity=60, wind_kmh=7, description="clear sky",
                    main="Clear", rainy=False),
    "mumbai": dict(temp_c=30, feels_like_c=34, humidity=70, wind_kmh=16, description="few clouds",
                   main="Clouds", rainy=False),
}
FIXTURE_CITIES = tuple(_FIXTURES)


def fixture_weather(city: Optional[str]) -> Weather:
    if not city:
        return Weather(source="none")
    f = _FIXTURES.get(city.strip().lower())
    if f is None:
        return Weather(city=city, source="fallback", error=f"City '{city}' not found (fixture)")
    now = time.time()
    return Weather(city=city.strip().title(), bucket=classify(f["temp_c"]), source="fixture",
                   fetched_at=now, evidence_id=f"wx-{_slug(city)}-fixture", **f)


def default_provider(settings: Optional[Settings] = None) -> Callable[[Optional[str]], Weather]:
    settings = settings or get_settings()
    return lambda city: get_weather(city, settings)
