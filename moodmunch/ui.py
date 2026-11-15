"""Visual layer: CSS theme and HTML builders. No Streamlit import, so it is unit-testable.

Dish visuals: drop real photos into  assets/dishes/<dish_id>.jpg|png|webp  (or set `image`
to a URL in data/dishes.json). Without a photo, each dish gets a coloured gradient disc with
a large emoji, so the UI always looks finished.
"""
from __future__ import annotations

import base64
import html
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional

from .config import ROOT
from .schemas import DIET_LABEL, Dish, UserContext, Weather

ASSET_DIR = ROOT / "assets" / "dishes"
BRAND_A, BRAND_B = "#FF5A5F", "#FF8A3D"

EMOJI = {
    "dal_khichdi": "🍲", "paneer_tikka_bowl": "🍢", "hot_sour_soup_veg": "🍜", "masala_oats": "🥣",
    "chicken_biryani": "🍛", "chole_bhature": "🫓", "curd_rice": "🍚", "watermelon_salad": "🍉",
    "veg_hakka_noodles": "🍜", "chicken_manchow_soup": "🥘", "kung_pao_chicken": "🍗",
    "veg_spring_rolls": "🌯", "egg_fried_rice": "🍳", "garlic_prawn_noodles": "🍤",
    "margherita_pizza": "🍕", "pasta_arrabbiata": "🍝", "creamy_alfredo_pasta": "🍝",
    "minestrone_soup": "🥣", "pesto_pasta_salad": "🥗", "mango_lassi": "🥭",
    "masala_dosa": "🥞", "idli_sambar": "🍚", "medu_vada": "🍩", "hyderabadi_veg_biryani": "🍛",
    "butter_chicken": "🍗", "dal_makhani": "🍲", "palak_paneer": "🥬", "rajma_chawal": "🍛",
    "poha": "🍚", "pav_bhaji": "🍞", "vada_pav": "🍔", "pani_puri": "🥟", "samosa_chaat": "🥟",
    "chicken_tikka": "🍢", "tandoori_veg_platter": "🍢", "fish_curry_rice": "🐟", "veg_momos": "🥟",
    "chicken_momos": "🥟", "schezwan_fried_rice": "🍚", "sweet_corn_soup": "🌽", "thai_green_curry": "🍛",
    "pad_thai": "🍜", "tom_yum_soup": "🍲", "veg_sushi_roll": "🍣", "miso_ramen": "🍜",
    "falafel_wrap": "🌯", "greek_salad": "🥗", "veg_burrito_bowl": "🌮", "chicken_tacos": "🌮",
    "classic_burger": "🍔", "grilled_chicken_sandwich": "🥪", "fruit_bowl": "🍓", "tiramisu": "🍰",
    "gulab_jamun": "🍮", "kulfi": "🍨", "filter_coffee_combo": "☕", "cold_coffee": "🧋",
    "masala_chai_pakora": "🫖",
}
CUISINE_GRADIENT = {
    "Indian": ("#FFC371", "#FF5F6D"), "Chinese": ("#FF7E7E", "#C62E3E"),
    "Italian": ("#A8E063", "#E8503A"), "Continental": ("#5EE7DF", "#2BA89B"),
    "South Indian": ("#F9D423", "#E8870E"), "Street Food": ("#FF9966", "#FF3E5E"),
    "Thai": ("#56CCF2", "#2F80ED"), "Japanese": ("#F8B4C4", "#D6336C"),
    "Mediterranean": ("#84FAB0", "#2E9E8F"), "Mexican": ("#FFD200", "#E5383B"),
    "Dessert": ("#FBC2EB", "#A18CD1"), "Beverage": ("#C79081", "#6F4E37"),
}
WEATHER_THEME = {  # (gradient a, gradient b, emoji, tagline)
    "rainy": ("#2C3E73", "#7B5EA7", "☔", "Rainy-day cravings, sorted"),
    "hot": ("#F7971E", "#FF5E62", "☀️", "Beat the heat with something cool"),
    "cold": ("#2193B0", "#6DD5ED", "❄️", "Warm up with something cosy"),
    "mild": ("#43A047", "#9CCC65", "🌤️", "Lovely weather for a great meal"),
}
QUICK_MOODS = [
    ("🔥 Hot & healthy", "I want something hot and healthy"),
    ("🧊 Cool me down", "I'm sweating, I want something refreshing"),
    ("🍝 Comfort food", "I want comfort food"),
    ("🌶️ Spicy kick", "I want something spicy"),
    ("🥦 Pure veg today", "I'm vegetarian today"),
    ("💸 Under ₹150", "My budget is 150"),
]


def e(x: Any) -> str:
    return html.escape(str(x), quote=True)


# ------------------------------------------------------------------ dish visuals
@lru_cache(maxsize=64)
def _local_photo(dish_id: str) -> Optional[str]:
    for ext, mime in (("jpg", "jpeg"), ("jpeg", "jpeg"), ("png", "png"), ("webp", "webp")):
        p = ASSET_DIR / f"{dish_id}.{ext}"
        if p.exists():
            return f"data:image/{mime};base64," + base64.b64encode(p.read_bytes()).decode()
    return None


def photo_uri(dish_id: str, image: str = "") -> Optional[str]:
    if image.startswith(("http://", "https://")):
        return image
    return _local_photo(dish_id)


def circle(dish_id: str, cuisine: str, image: str = "", size: int = 120) -> str:
    uri = photo_uri(dish_id, image)
    if uri:
        return (f'<div class="mm-circle" style="width:{size}px;height:{size}px;'
                f'background-image:url(\'{e(uri)}\')"></div>')
    a, b = CUISINE_GRADIENT.get(cuisine, (BRAND_A, BRAND_B))
    return (f'<div class="mm-circle" style="width:{size}px;height:{size}px;'
            f'background:linear-gradient(135deg,{a},{b})">'
            f'<span style="font-size:{int(size * 0.5)}px">{EMOJI.get(dish_id, "🍽️")}</span></div>')


def veg_mark(diet: str) -> str:
    color = {"vegan": "#0F8A41", "vegetarian": "#0F8A41", "eggetarian": "#E0A100"}.get(diet, "#B3261E")
    return f'<span class="mm-veg" style="border-color:{color}"><i style="background:{color}"></i></span>'


def _diet_key(label: str) -> str:
    for k, v in DIET_LABEL.items():
        if v == label:
            return k
    return "non_veg"


def inspiration_item(d: Dish) -> str:
    return (f'<div class="mm-insp">{circle(d.id, d.cuisine, d.image, 118)}'
            f'<div class="mm-insp-name">{veg_mark(d.diet)} {e(d.name)}</div>'
            f'<div class="mm-insp-sub">{e(d.cuisine)} · ₹{d.price}</div></div>')


def dish_card(c: Dict[str, Any], catalog_image: str = "") -> str:
    """HTML for one recommendation card (c is a card dict from respond.card)."""
    spice = ("🌶️" * c["spice"]) if c["spice"] else "No spice"
    fav = " ❤️" if c.get("favorite") else ""
    uri = photo_uri(c["id"], catalog_image)
    if uri:
        hero = f'<div class="mm-card-hero" style="background-image:url(\'{e(uri)}\')"></div>'
    else:
        a, b = CUISINE_GRADIENT.get(c["cuisine"], (BRAND_A, BRAND_B))
        hero = (f'<div class="mm-card-hero" style="background:linear-gradient(135deg,{a},{b})">'
                f'<span>{EMOJI.get(c["id"], "🍽️")}</span></div>')
    return (
        f'<div class="mm-card">{hero}'
        f'<div class="mm-price">₹{c["price"]}</div>'
        f'<div class="mm-card-body"><div class="mm-card-title">{veg_mark(_diet_key(c["diet"]))} '
        f'{e(c["name"])}{fav}</div>'
        f'<div class="mm-pills"><span>{e(c["cuisine"])}</span><span>{spice}</span>'
        f'<span>{c["calories"]} kcal</span><span>{c["protein"]} g protein</span></div>'
        f'<div class="mm-reason">{e(c.get("reason", ""))}</div></div></div>'
    )


def filter_chips(ctx: UserContext) -> str:
    chips: List[str] = []
    if ctx.diet:
        chips.append(f"🥗 {DIET_LABEL.get(ctx.diet, ctx.diet)}")
    chips += [f"⚠️ No {a.replace('_', ' ')}" for a in ctx.allergies]
    chips += [f"🚫 {d}" for d in ctx.dislikes]
    if ctx.budget:
        chips.append(f"💸 ≤ ₹{ctx.budget}")
    if ctx.max_spice is not None:
        chips.append("🌶️ " + {0: "No spice", 1: "Mild", 2: "Medium", 3: "Hot"}[ctx.max_spice])
    chips += [f"🍴 {c}" for c in ctx.cuisines]
    if not chips:
        return ""
    body = "".join(f'<span class="mm-chip">{e(c)}</span>' for c in chips)
    return f'<div class="mm-chips"><span class="mm-chips-label">Active filters</span>{body}</div>'


def weather_theme(w: Optional[Weather]):
    if w is None or not w.known:
        return (BRAND_A, BRAND_B, "🍜", "Tell me your mood, I'll find the meal")
    return WEATHER_THEME["rainy" if w.rainy else w.bucket]


def weather_chip(w: Optional[Weather]) -> str:
    if w is None or not w.known:
        return '<div class="mm-wchip mm-wchip-off">🌍 Set your city for weather-aware picks</div>'
    emoji = weather_theme(w)[2]
    return f'<div class="mm-wchip">{emoji} {w.temp_c:.0f}°C · {e(w.description.title() or w.main)}</div>'


def hero(w: Optional[Weather], city: Optional[str]) -> str:
    a, b, emoji, tagline = weather_theme(w)
    if w is not None and w.known:
        sub = f"{w.temp_c:.0f}°C (feels {w.feels_like_c:.0f}°C) · {e(w.description)} · humidity {w.humidity}% in {e(w.city or city)}"
    else:
        sub = "Say where you are and what you feel like — I'll handle the weather, your diet and your budget."
    return (f'<div class="mm-hero" style="background:linear-gradient(120deg,{a},{b})">'
            f'<div><div class="mm-hero-kicker">{e(tagline)}</div>'
            f'<h1>What\'s your mood today?</h1><div class="mm-hero-sub">{sub}</div></div>'
            f'<div class="mm-hero-emoji">{emoji}</div></div>')


def order_summary(d: Dish, address: Optional[str], payment: str) -> str:
    return (f'<div class="mm-order">{circle(d.id, d.cuisine, d.image, 84)}'
            f'<div><div class="mm-order-kicker">Ready to order · simulated</div>'
            f'<div class="mm-order-title">{veg_mark(d.diet)} {e(d.name)} — ₹{d.price}</div>'
            f'<div class="mm-order-sub">📍 {e(address or "Default address (simulated)")} · 💳 {e(payment)} · ⏱️ ~30 min</div>'
            f'</div></div>')


def order_row(o: Dict[str, Any]) -> str:
    return (f'<div class="mm-row"><div><b>{e(o["dish_name"])}</b>'
            f'<div class="mm-muted">{e(o["date"])} · {e(o["order_id"])}</div></div>'
            f'<div class="mm-row-right">₹{e(o["price"])}<span class="mm-status">{e(o["status"])}</span></div></div>')


def section(title: str, sub: str = "") -> str:
    s = f'<div class="mm-muted">{e(sub)}</div>' if sub else ""
    return f'<div class="mm-section"><h2>{e(title)}</h2>{s}</div>'


def logo() -> str:
    return '<div class="mm-logo">mood<span>munch</span> 🍜</div>'


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Poppins', 'Segoe UI', system-ui, sans-serif; }}
.stApp {{ background: #FFFFFF; color: #1C1C1C; }}
header[data-testid="stHeader"], footer, #MainMenu, [data-testid="stSidebar"], [data-testid="collapsedControl"] {{ display: none !important; }}
.block-container {{ max-width: 1180px; padding: 1.1rem 1.5rem 6rem; }}

/* ---- top bar ---- */
.mm-logo {{ font-size: 1.9rem; font-weight: 800; letter-spacing: -1px; color: #1C1C1C; line-height: 1.1; padding-top: 4px; }}
.mm-logo span {{ background: linear-gradient(90deg,{BRAND_A},{BRAND_B}); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
.mm-wchip {{ background: #FFF4EC; border: 1px solid #FFD9BF; color: #B54708; border-radius: 999px; padding: 9px 16px; font-weight: 600; font-size: .86rem; text-align: center; white-space: nowrap; }}
.mm-wchip-off {{ background: #F4F4F5; border-color: #E4E4E7; color: #71717A; font-weight: 500; }}
div[data-testid="stTextInput"] input {{ border-radius: 999px !important; border: 1.5px solid #E4E4E7 !important; padding: 9px 16px !important; box-shadow: 0 2px 8px rgba(0,0,0,.04); }}
div[data-testid="stTextInput"] input:focus {{ border-color: {BRAND_A} !important; box-shadow: 0 0 0 3px rgba(255,90,95,.15) !important; }}

/* nav radio -> pill tabs */
div[data-testid="stRadio"] > label {{ display: none; }}
div[data-testid="stRadio"] div[role="radiogroup"] {{ gap: 6px; flex-wrap: wrap; border-bottom: 1px solid #EFEFEF; padding-bottom: 8px; }}
div[data-testid="stRadio"] div[role="radiogroup"] > label {{ background: #F6F6F7; border-radius: 999px; padding: 8px 18px; margin: 0; cursor: pointer; transition: all .15s; border: 1.5px solid transparent; }}
div[data-testid="stRadio"] div[role="radiogroup"] > label:hover {{ background: #FFECEC; }}
div[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {{ display: none; }}
div[data-testid="stRadio"] div[role="radiogroup"] > label p {{ font-weight: 600; font-size: .92rem; color: #52525B; }}
div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {{ background: linear-gradient(90deg,{BRAND_A},{BRAND_B}); box-shadow: 0 4px 14px rgba(255,90,95,.35); }}
div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {{ color: #fff; }}

/* ---- hero ---- */
.mm-hero {{ border-radius: 24px; padding: 28px 34px; color: #fff; display: flex; justify-content: space-between; align-items: center; margin: 14px 0 10px; box-shadow: 0 14px 34px rgba(0,0,0,.16); overflow: hidden; }}
.mm-hero h1 {{ font-size: 2.1rem; font-weight: 800; margin: 2px 0 6px; color: #fff; padding: 0; letter-spacing: -.5px; }}
.mm-hero-kicker {{ text-transform: uppercase; letter-spacing: 1.6px; font-size: .74rem; font-weight: 600; opacity: .9; }}
.mm-hero-sub {{ font-size: .98rem; opacity: .95; max-width: 640px; }}
.mm-hero-emoji {{ font-size: 5.6rem; filter: drop-shadow(0 8px 14px rgba(0,0,0,.25)); line-height: 1; }}
@media (max-width: 700px) {{ .mm-hero {{ padding: 20px; }} .mm-hero h1 {{ font-size: 1.5rem; }} .mm-hero-emoji {{ font-size: 3.4rem; }} }}

/* ---- sections ---- */
.mm-section {{ margin: 26px 0 10px; }}
.mm-section h2 {{ font-size: 1.55rem; font-weight: 700; margin: 0; padding: 0; letter-spacing: -.4px; }}
.mm-muted {{ color: #71717A; font-size: .85rem; }}

/* ---- inspiration circles ---- */
.mm-insp {{ text-align: center; padding-top: 6px; }}
.mm-circle {{ border-radius: 50%; display: flex; align-items: center; justify-content: center; margin: 0 auto; background-size: cover; background-position: center; box-shadow: 0 10px 24px rgba(0,0,0,.18); border: 4px solid #fff; transition: transform .2s; }}
.mm-insp:hover .mm-circle {{ transform: scale(1.06) rotate(-2deg); }}
.mm-circle span {{ filter: drop-shadow(0 4px 6px rgba(0,0,0,.25)); }}
.mm-insp-name {{ font-weight: 600; font-size: .95rem; margin-top: 10px; line-height: 1.25; }}
.mm-insp-sub {{ color: #71717A; font-size: .8rem; margin-bottom: 4px; }}

/* ---- veg mark ---- */
.mm-veg {{ display: inline-flex; width: 15px; height: 15px; border: 2px solid; border-radius: 3px; align-items: center; justify-content: center; vertical-align: -2px; margin-right: 3px; }}
.mm-veg i {{ width: 7px; height: 7px; border-radius: 50%; display: block; }}

/* ---- cards ---- */
.mm-card {{ position: relative; border-radius: 20px; overflow: hidden; background: #fff; }}
.mm-card-hero {{ height: 150px; display: flex; align-items: center; justify-content: center; background-size: cover; background-position: center; border-radius: 18px; }}
.mm-card-hero span {{ font-size: 4.6rem; filter: drop-shadow(0 6px 10px rgba(0,0,0,.3)); }}
.mm-price {{ position: absolute; top: 12px; right: 12px; background: rgba(255,255,255,.95); color: #1C1C1C; font-weight: 700; border-radius: 999px; padding: 4px 12px; font-size: .9rem; box-shadow: 0 4px 10px rgba(0,0,0,.15); }}
.mm-card-body {{ padding: 12px 4px 2px; }}
.mm-card-title {{ font-weight: 700; font-size: 1.05rem; line-height: 1.3; }}
.mm-pills {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0; }}
.mm-pills span {{ background: #F4F4F5; color: #52525B; border-radius: 999px; padding: 3px 10px; font-size: .74rem; font-weight: 500; }}
.mm-reason {{ color: #52525B; font-size: .86rem; line-height: 1.45; min-height: 38px; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 22px !important; border-color: #F0F0F0 !important; box-shadow: 0 8px 26px rgba(0,0,0,.07); transition: box-shadow .2s, transform .2s; background: #fff; }}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {{ box-shadow: 0 14px 34px rgba(0,0,0,.12); }}

/* ---- chips ---- */
.mm-chips {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 6px 0 4px; }}
.mm-chips-label {{ font-size: .78rem; color: #71717A; font-weight: 600; text-transform: uppercase; letter-spacing: .8px; margin-right: 2px; }}
.mm-chip {{ background: #FFF1F1; border: 1px solid #FFD0D2; color: #C0262D; border-radius: 999px; padding: 4px 12px; font-size: .8rem; font-weight: 600; }}

/* ---- buttons ---- */
.stButton > button {{ border-radius: 999px; border: 1.5px solid #E4E4E7; background: #fff; color: #27272A; font-weight: 600; padding: .35rem 1rem; transition: all .15s; }}
.stButton > button:hover {{ border-color: {BRAND_A}; color: {BRAND_A}; background: #FFF6F6; transform: translateY(-1px); }}
.stButton > button[kind="primary"] {{ background: linear-gradient(90deg,{BRAND_A},{BRAND_B}); color: #fff; border: none; box-shadow: 0 6px 16px rgba(255,90,95,.35); }}
.stButton > button[kind="primary"]:hover {{ color: #fff; filter: brightness(1.05); }}

/* ---- order ---- */
.mm-order {{ display: flex; gap: 18px; align-items: center; background: linear-gradient(120deg,#FFF7F0,#FFEFEF); border: 1px solid #FFD9BF; border-radius: 20px; padding: 16px 20px; margin: 8px 0; }}
.mm-order-kicker {{ font-size: .74rem; text-transform: uppercase; letter-spacing: 1.2px; color: #B54708; font-weight: 700; }}
.mm-order-title {{ font-size: 1.25rem; font-weight: 700; margin: 2px 0; }}
.mm-order-sub {{ color: #52525B; font-size: .88rem; }}
.mm-row {{ display: flex; justify-content: space-between; align-items: center; padding: 14px 18px; border: 1px solid #F0F0F0; border-radius: 16px; margin-bottom: 10px; box-shadow: 0 4px 14px rgba(0,0,0,.04); }}
.mm-row-right {{ font-weight: 700; text-align: right; }}
.mm-status {{ display: block; background: #E8F7EE; color: #0F8A41; border-radius: 999px; padding: 2px 10px; font-size: .72rem; font-weight: 600; margin-top: 4px; }}

/* ---- chat ---- */
div[data-testid="stChatMessage"] {{ border-radius: 20px; padding: 14px 18px; margin-bottom: 10px; background: #FAFAFA; border: 1px solid #F1F1F1; }}
div[data-testid="stChatInput"] {{ border-radius: 999px; }}
div[data-testid="stChatInput"] textarea {{ font-family: 'Poppins', sans-serif; }}
div[data-testid="stExpander"] {{ border-radius: 14px; border-color: #EEE; }}
</style>
"""
