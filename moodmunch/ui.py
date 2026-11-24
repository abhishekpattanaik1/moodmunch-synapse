"""Visual layer: CSS theme and HTML builders. No Streamlit import, so it is unit-testable.

Dish visuals: drop real photos into  assets/dishes/<dish_id>.jpg|png|webp  (or set `image`
to a URL in data/dishes.json). Without a photo, each dish gets a coloured gradient disc with
a large emoji, so the UI always looks finished.
"""
from __future__ import annotations

import base64
import html
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import ROOT
from .schemas import DIET_LABEL, Dish, UserContext, Weather

ASSET_DIR = ROOT / "assets" / "dishes"
BRAND_A, BRAND_B = "#D95D39", "#EA8754"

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
    "dal_tadka": "🍲", "baingan_bharta": "🍆", "appam_veg_stew": "🥘", "goan_prawn_curry": "🍤",
    "chicken_teriyaki_bowl": "🍚", "tofu_pho": "🍜", "chicken_shawarma_wrap": "🌯",
    "vegetable_bibimbap": "🍳", "shakshuka": "🍳", "mushroom_risotto": "🍄",
    "dark_chocolate_mousse": "🍫", "mint_lime_soda": "🍹",
}
CUISINE_GRADIENT = {
    "Indian": ("#FFE0A3", "#F6B279"), "Chinese": ("#FFD3D9", "#F19AA5"),
    "Italian": ("#E0EAA4", "#AFD48B"), "Continental": ("#CBECE7", "#82CFC7"),
    "South Indian": ("#F9D423", "#E8870E"), "Street Food": ("#FF9966", "#FF3E5E"),
    "Thai": ("#56CCF2", "#2F80ED"), "Japanese": ("#F8B4C4", "#D6336C"),
    "Mediterranean": ("#84FAB0", "#2E9E8F"), "Mexican": ("#FFD200", "#E5383B"),
    "Dessert": ("#FBC2EB", "#A18CD1"), "Beverage": ("#C79081", "#6F4E37"),
    "Vietnamese": ("#CBE6A5", "#7CAF68"), "Korean": ("#FFCAA9", "#EF8674"),
    "Middle Eastern": ("#F7DEAB", "#CA9B67"),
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
def _photo_data(path: str, modified_ns: int, size: int, mime: str) -> str:
    """Cache image bytes by file version so newly installed photos appear."""
    return f"data:image/{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def _local_photo(dish_id: str) -> Optional[str]:
    for ext, mime in (("jpg", "jpeg"), ("jpeg", "jpeg"), ("png", "png"), ("webp", "webp")):
        p = ASSET_DIR / f"{dish_id}.{ext}"
        if p.is_file():
            stat = p.stat()
            return _photo_data(str(p), stat.st_mtime_ns, stat.st_size, mime)
    return None


def photo_uri(dish_id: str, image: str = "") -> Optional[str]:
    local = _local_photo(dish_id)
    if local:
        return local
    return image if image.startswith(("http://", "https://")) else None


def circle(dish_id: str, cuisine: str, image: str = "", size: int = 120) -> str:
    uri = photo_uri(dish_id, image)
    if uri:
        return (f'<div class="mm-circle" style="width:{size}px;height:{size}px;'
                f'background-image:url(\'{e(uri)}\')"></div>')
    a, b = CUISINE_GRADIENT.get(cuisine, (BRAND_A, BRAND_B))
    return (f'<div class="mm-circle" style="width:{size}px;height:{size}px;'
            f'background:linear-gradient(135deg,{a},{b})">'
            f'<span style="font-size:{int(size * 0.5)}px">{EMOJI.get(dish_id, "🍽️")}</span></div>')


@lru_cache(maxsize=2)
def chef_launcher_style(compact: bool = False) -> str:
    portrait = ROOT / "assets" / "agents" / "moody-chef.png"
    uri = "data:image/png;base64," + base64.b64encode(portrait.read_bytes()).decode()
    if compact:
        return ("<style>.st-key-moody_launcher button {background: #FFFDF8; min-height: 42px;"
                "padding: 8px 16px; border: 1px solid #E3DDCF; color: #46533F; border-radius: 12px;}"
                "</style>")
    return ("<style>.st-key-moody_launcher button {"
            f"background: #fff1e8 url('{uri}') center 12px / auto 230px no-repeat;"
            "min-height: 292px; width: 100%; padding-top: 252px; border: 2px solid #ffcfb8;"
            "border-radius: 24px; color: #963d36; box-shadow: 0 6px 22px #ff5a5f20;}"
            ".st-key-moody_launcher button:hover {border-color: #ff5a5f; background-color: #ffe5d6;}"
            ".st-key-moody_launcher button:focus-visible {outline: 3px solid #ff5a5f; outline-offset: 3px;}"
            "</style>")


@lru_cache(maxsize=1)
def agent_header() -> str:
    portrait = ROOT / "assets" / "agents" / "moody-chef.png"
    uri = "data:image/png;base64," + base64.b64encode(portrait.read_bytes()).decode()
    return (f'<div class="mm-agent"><img src="{uri}" alt="Moody, your food companion">'
            '<div><div class="mm-agent-kicker">YOUR FOOD COMPANION</div>'
            '<h2>Chef Moody</h2><div class="mm-muted">A little mood. A little magic. A great meal.</div>'
            '</div></div>')


def veg_mark(diet: str) -> str:
    color = {"vegan": "#0F8A41", "vegetarian": "#0F8A41", "eggetarian": "#E0A100"}.get(diet, "#B3261E")
    return f'<span class="mm-veg" style="border-color:{color}"><i style="background:{color}"></i></span>'


def _diet_key(label: str) -> str:
    for k, v in DIET_LABEL.items():
        if v == label:
            return k
    return "non_veg"


def inspiration_item(d: Dish) -> str:
    return (f'<div class="mm-insp mm-cuisine-{e(d.cuisine.lower())}">{circle(d.id, d.cuisine, d.image, 118)}'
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
    if ctx.item_type:
        chips.append({"drink": "Drinks only", "food": "Food only", "combo": "Combos only"}[ctx.item_type])
    if ctx.serving_temperature:
        chips.append("Served " + ctx.serving_temperature)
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
            f'<h1>A little mood.<br>A delicious match.</h1><div class="mm-hero-sub">{sub}</div></div>'
            f'<div class="mm-hero-art" aria-hidden="true"><span class="mm-weather-float">{emoji}</span>'
            '<div class="mm-plate">🥗</div><span class="mm-art-note">Made for your mood</span></div></div>')


def discovery_note(dish_count: int, cuisine_count: int) -> str:
    return (f'<div class="mm-discovery-note"><span>✦ {dish_count} dishes to discover</span>'
            f'<span>↗ {cuisine_count} cuisines to explore</span><span>♡ Matched to your preferences</span></div>')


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
    return '<div class="mm-logo">mood<span>munch</span><div class="mm-brand-sub">GOOD FOOD. YOUR WAY.</div></div>'


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Poppins', 'Segoe UI', system-ui, sans-serif; }}
.stApp {{ background: #FFFFFF; color: #1C1C1C; }}
footer, #MainMenu, [data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
[data-testid="stStatusWidget"], [data-testid="stDecoration"] {{ display: none !important; }}
/* header stays (transparent) only so the sidebar expand button works on narrow screens */
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 1480px; padding: 1.1rem 1.5rem 6rem; }}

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
.mm-agent {{ display: flex; align-items: center; gap: 16px; padding: 8px 0 18px; border-bottom: 1px solid #FFE2D6; margin-bottom: 8px; }}
.mm-agent img {{ width: 84px; height: 84px; object-fit: cover; border-radius: 50%; border: 3px solid #fff; box-shadow: 0 4px 18px rgba(255,90,95,.2); }}
.mm-agent h2 {{ margin: 0; padding: 0; font-size: 1.65rem; color: #AC3D45; }}
.mm-agent-kicker {{ font-size: .65rem; font-weight: 700; letter-spacing: 1.4px; color: #A85B49; }}
div[data-testid="stChatMessage"] {{ border-radius: 20px; padding: 14px 18px; margin-bottom: 10px; background: #FAFAFA; border: 1px solid #F1F1F1; }}
div[data-testid="stChatInput"] {{ border-radius: 999px; }}
div[data-testid="stChatInput"] textarea {{ font-family: 'Poppins', sans-serif; }}
div[data-testid="stExpander"] {{ border-radius: 14px; border-color: #EEE; }}
/* Message content must not inherit light text from a dark Streamlit theme. */
div[data-testid="stChatMessage"] {{
    background-color: #F4F3EA !important;
    color: #29392E !important;
}}
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] :is(p, span, strong, em, li, h1, h2, h3, h4, blockquote),
div[data-testid="stChatMessage"] summary,
div[data-testid="stChatMessage"] summary p {{
    color: #29392E !important;
    -webkit-text-fill-color: #29392E !important;
}}
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] a {{ color: #984024 !important; }}
div[data-testid="stChatMessage"] code {{ background: #E5E8DA !important; color: #29392E !important; }}
div[data-testid="stChatMessage"] [data-testid="stExpander"] {{ background: #FFFDF8 !important; }}
/* Explicit input colors keep the cream UI readable in either browser theme. */
div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea,
div[data-testid="stChatInput"] textarea {{
    background-color: #FFFDF8 !important;
    color: #29392E !important;
    -webkit-text-fill-color: #29392E !important;
    caret-color: #29392E !important;
    color-scheme: light;
}}
div[data-testid="stTextInput"] [data-baseweb="input"],
div[data-testid="stTextInput"] [data-baseweb="base-input"],
div[data-testid="stTextArea"] [data-baseweb="textarea"],
div[data-testid="stChatInput"] {{ background-color: #FFFDF8 !important; }}
div[data-testid="stTextInput"] input::placeholder,
div[data-testid="stTextArea"] textarea::placeholder,
div[data-testid="stChatInput"] textarea::placeholder {{
    color: #6D7165 !important;
    -webkit-text-fill-color: #6D7165 !important;
    opacity: 1;
}}
div[data-testid="stTextInput"] label,
div[data-testid="stTextArea"] label {{ color: #29392E !important; }}
/* Warm editorial theme */
.stApp {{ background: #FAF7F0; color: #29392E; }}
.block-container {{ max-width: 1440px; padding-top: 1.8rem; }}
h1, h2, h3 {{ color: #29392E; }}
.mm-logo {{ color: #29392E; font-size: 2rem; }}
.mm-brand-sub {{ font-size: .58rem; font-weight: 600; letter-spacing: 2.2px; margin: 7px 0 14px; color: #7A806F; }}
.mm-wchip {{ background: #EDF0E4; border-color: #DCE2CE; color: #4D6041; }}
.mm-wchip-off {{ background: #F0EDE5; color: #6D7165; border-color: #E2DDD1; }}
div[data-testid="stRadio"] div[role="radiogroup"] {{ border-color: #E3DFD3; padding: 12px 0 18px; gap: 10px; }}
div[data-testid="stRadio"] div[role="radiogroup"] > label {{ background: transparent; border-radius: 12px; padding: 9px 16px; }}
div[data-testid="stRadio"] div[role="radiogroup"] > label:hover {{ background: #F0E9DD; }}
div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {{ background: linear-gradient(100deg,#526B9B,#735A95); box-shadow: none; }}
.mm-hero {{ background: #EAEEDC !important; color: #304B3C; padding: 38px; box-shadow: none; border-radius: 26px; border: 1px solid #D8E6BC; margin-bottom: 22px; min-height: 245px; }}
.mm-hero h1 {{ font-family: Georgia, serif; color: #293F31; font-size: clamp(2rem, 3.8vw, 3.6rem); font-weight: 500; line-height: 1.08; letter-spacing: -1.5px; margin: 14px 0; }}
.mm-hero-kicker {{ color: #66774B; font-size: .67rem; letter-spacing: 2px; }}
.mm-hero-sub {{ color: #5C6A52; font-size: .88rem; max-width: 480px; line-height: 1.65; }}
.mm-hero-emoji {{ font-size: 4.5rem; filter: none; padding-left: 15px; }}
.mm-section {{ margin: 28px 0 16px; }}
.mm-section h2 {{ font-family: Georgia, serif; color: #293F31; font-size: 1.7rem; font-weight: 500; }}
.mm-muted {{ color: #777D70; line-height: 1.6; }}
.mm-circle {{ box-shadow: 0 5px 16px #314b3c14; border: 5px solid #fffdf8; }}
.mm-insp {{ padding: 16px 8px; background: #FFFDF8; border: 1px solid #EAE5DA; border-radius: 20px; margin-bottom: 5px; }}
.mm-insp-name {{ color: #344638; }}
.mm-card {{ background: #FFFDF8; }}
.mm-card-hero {{ height: auto; aspect-ratio: 4 / 3; min-height: 140px; max-height: 280px; }}
.mm-card-title {{ color: #293F31; }}
.mm-pills span {{ background: #F1F0E7; color: #606A57; }}
.mm-chip {{ background: #EFF1E4; color: #4B603D; border-color: #DDE4CD; }}
.stButton > button {{ background: #FFFDF8; border-color: #E3DDCF; color: #46533F; box-shadow: none; border-radius: 12px; min-height: 42px; }}
.stButton > button:hover {{ background: #F7EDE1; color: #AE4B2D; border-color: #DCA486; }}
.stButton > button[kind="primary"] {{ background: #D95D39; box-shadow: none; color: white; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ background: #FFFDF8; border-color: #E7E1D5 !important; box-shadow: 0 6px 22px #304b3c06; }}
div[data-testid="stChatMessage"] {{ background: #F4F3EA; border: none; border-radius: 16px; }}
.mm-agent h2 {{ font-family: Georgia, serif; color: #304B3C; font-weight: 500; }}
.mm-agent-kicker {{ color: #8A7053; }}
.mm-order {{ background: #F4EFE3; border-color: #E6DCC8; }}
@media (max-width: 700px) {{
  .block-container {{ padding: 1rem .8rem 3rem; }}
  .mm-hero {{ padding: 24px; min-height: 210px; }}
  .mm-hero-emoji {{ font-size: 3rem; }}
  .mm-hero h1 {{ font-size: 2.2rem; }}
  .mm-circle {{ max-width: 100%; }}
}}
/* Finishing details */
.stApp {{ background: radial-gradient(ellipse at top right, #FFE3D6 0, transparent 48%), radial-gradient(ellipse at bottom left, #E4E6FB 0, transparent 42%), #FFF9F2; }}
.block-container {{ padding-top: 2rem; }}
.mm-hero {{ position: relative; background: linear-gradient(115deg,#DFF0CE 0%,#F4EEC9 55%,#FFD9C5 100%) !important; padding: 42px; gap: 20px; }}
.mm-hero h1 {{ font-size: clamp(2.2rem,3.8vw,3.8rem); }}
.mm-hero-kicker {{ display: inline-block; border: 1px solid #C9D5B3; border-radius: 999px; padding: 6px 12px; background: #ffffff60; }}
.mm-hero-art {{ flex: 0 0 190px; position: relative; text-align: center; padding: 20px 0; }}
.mm-plate {{ display: flex; align-items: center; justify-content: center; width: 180px; height: 180px; font-size: 6rem; border: 12px solid #FFFDF4; border-radius: 50%; background: #FFF0CC; box-shadow: 0 16px 35px #344b3020, inset 0 0 0 2px #E7E4D6; transform: rotate(-12deg); }}
.mm-weather-float {{ position: absolute; right: 0; top: 0; font-size: 2.4rem; z-index: 1; }}
.mm-art-note {{ display: inline-block; background: #FFFDF8; color: #4A6041; border-radius: 999px; padding: 7px 15px; font-size: .72rem; margin-top: 10px; box-shadow: 0 4px 16px #344b3010; }}
.mm-discovery-note {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 12px; padding: 3px 6px 18px; border-bottom: 1px solid #E7E1D5; font-size: .75rem; color: #69765E; }}
.mm-insp {{ padding: 22px 12px 16px; box-shadow: 0 4px 18px #304b3c04; transition: transform .2s, box-shadow .2s; }}
.mm-insp:hover {{ transform: translateY(-4px); box-shadow: 0 12px 28px #304b3c12; }}
.mm-insp-name {{ font-size: .94rem; min-height: 2.5em; display: flex; align-items: center; justify-content: center; gap: 4px; }}
.mm-insp-sub {{ font-size: .77rem; color: #78806E; }}
.mm-circle {{ border-width: 6px; box-shadow: 0 8px 18px #304b3c14; }}
.mm-card-body {{ padding: 16px 8px 10px; }}
.mm-card-hero span {{ filter: drop-shadow(0 5px 8px #304b3c18); }}
.mm-price {{ color: #304B3C; padding: 6px 14px; }}
div[data-testid="stForm"] {{ border: 1px solid #E9E3D7; border-radius: 18px; padding: 18px; background: #FFFEFA; }}
div[data-testid="stSelectbox"] [data-baseweb="select"] > div,
div[data-testid="stNumberInput"] [data-baseweb="input"] {{ border-radius: 12px; background: #F8F6EF; color: #29392E; border-color: #E4DFD2; }}
.st-key-meal_choices label p {{ font-size: .8rem; font-weight: 600; color: #45543D; }}
.mm-agent {{ border-color: #DED7ED; background: linear-gradient(115deg,#F0EAF9,#FFF0E2); border-radius: 18px; padding: 14px; }}
.mm-agent img {{ box-shadow: 0 4px 16px #304b3c16; }}
/* Small color accents, with dark text on every pastel surface. */
.mm-insp.mm-cuisine-indian {{ background: linear-gradient(150deg,#FFF4DF,#FFFDF8); border-color: #F1D8AA; }}
.mm-insp.mm-cuisine-chinese {{ background: linear-gradient(150deg,#FFECEF,#FFFDF8); border-color: #F0CAD3; }}
.mm-insp.mm-cuisine-italian {{ background: linear-gradient(150deg,#F0F6DC,#FFFDF8); border-color: #D6E3B7; }}
.mm-insp.mm-cuisine-continental {{ background: linear-gradient(150deg,#E5F5F2,#FFFDF8); border-color: #BFDFD8; }}
[class*="st-key-mood-"] button {{ background: linear-gradient(110deg,#F1E9FA,#FFF0E3); border-color: #DDCDED; color: #59416B; }}
[class*="st-key-mood-"] button:hover {{ background: #E9DFF6; border-color: #AC8BC8; color: #49335C; }}
.mm-discovery-note span {{ border-radius: 999px; padding: 7px 12px; background: #EAF2E0; color: #445D33; }}
.mm-discovery-note span:nth-child(2) {{ background: #F0E9F9; color: #644B7F; }}
.mm-discovery-note span:nth-child(3) {{ background: #FFE8DF; color: #894735; }}
.mm-pills span:nth-child(2n) {{ background: #F1E9F8; color: #654B79; }}
.mm-pills span:nth-child(2n+1) {{ background: #EAF2DF; color: #4C6539; }}
.mm-art-note {{ background: #FFF0E2; color: #834C30; }}
/* ---- sidebar nav (buttons keyed nav-0..nav-N; active page = primary) ---- */
section[data-testid="stSidebar"] {{ background: linear-gradient(180deg,#F4EFE4 0%,#EFE8DA 100%); border-right: 1px solid #E3DCCB; }}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{ padding-top: .25rem; }}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap: 6px; }}
.mm-nav-head {{ padding: 0 6px 14px; margin-bottom: 4px; }}
.mm-nav-head .mm-logo {{ font-size: 1.7rem; padding: 0; }}
.mm-nav-head .mm-brand-sub {{ margin: 6px 0 0; }}
.mm-nav-title {{ display: flex; align-items: center; gap: 10px; margin-top: 22px; font-size: .68rem; font-weight: 700; letter-spacing: 2.2px; text-transform: uppercase; color: #8A8D7C; }}
.mm-nav-title::after {{ content: ""; flex: 1; height: 1px; background: #DDD5C3; }}
/* icon chip: each page gets its own soft colour */
[class*="st-key-nav-"] button [data-testid="stIconMaterial"] {{
    display: inline-flex; align-items: center; justify-content: center; flex: 0 0 auto;
    width: 34px; height: 34px; border-radius: 11px; font-size: 19px;
    transition: transform .18s ease;
}}
/* Streamlit's icon wrapper is a fixed 16px box; let it fit the 34px chip */
[class*="st-key-nav-"] button span:has(> [data-testid="stIconMaterial"]) {{ width: auto !important; min-width: 34px; flex: 0 0 auto; margin-right: 6px; }}
[class*="st-key-nav-"] button:hover [data-testid="stIconMaterial"] {{ transform: scale(1.08); }}
.st-key-nav-0 [data-testid="stIconMaterial"] {{ background: #FFE6DA; color: #D95D39; }}
.st-key-nav-1 [data-testid="stIconMaterial"] {{ background: #E6F0DA; color: #4C6A34; }}
.st-key-nav-2 [data-testid="stIconMaterial"] {{ background: #FCE1E6; color: #C2415B; }}
.st-key-nav-3 [data-testid="stIconMaterial"] {{ background: #FFF0CF; color: #A86F12; }}
.st-key-nav-4 [data-testid="stIconMaterial"] {{ background: #ECE4F6; color: #6B4E91; }}
.st-key-nav-5 [data-testid="stIconMaterial"] {{ background: #DDEEF6; color: #2F7194; }}
.st-key-nav-6 [data-testid="stIconMaterial"] {{ background: #E7E9E2; color: #56604C; }}
[class*="st-key-nav-"] button[kind="primary"] [data-testid="stIconMaterial"] {{ background: linear-gradient(135deg,{BRAND_A},{BRAND_B}); color: #fff; box-shadow: 0 4px 10px rgba(217,93,57,.3); }}
[class*="st-key-nav-"] button {{
    justify-content: flex-start; text-align: left; position: relative;
    min-height: 50px; padding: 7px 14px 7px 9px !important; border-radius: 14px;
    background: transparent; border: 1px solid transparent; box-shadow: none; color: #46533F;
    transition: background .18s ease, transform .18s ease, box-shadow .18s ease, color .18s ease;
}}
[class*="st-key-nav-"] button p {{ font-size: .95rem; font-weight: 600; letter-spacing: .1px; }}
[class*="st-key-nav-"] button > div {{ justify-content: flex-start; }}
[class*="st-key-nav-"] button:hover {{ background: #FFFDF8; border-color: #E3DCCB; color: #AE4B2D; transform: translateX(4px); box-shadow: 0 4px 12px rgba(41,57,46,.06); }}
[class*="st-key-nav-"] button[kind="primary"] {{
    background: #FFFDF8; color: #D95D39; border: 1px solid #EBD9C8;
    box-shadow: 0 8px 20px rgba(217,93,57,.14); transform: none;
}}
[class*="st-key-nav-"] button[kind="primary"]::before {{
    content: ""; position: absolute; left: 0; top: 10px; bottom: 10px; width: 4px;
    border-radius: 0 4px 4px 0; background: linear-gradient(180deg,{BRAND_A},{BRAND_B});
}}
[class*="st-key-nav-"] button[kind="primary"]:hover {{ color: #D95D39; filter: none; }}
[class*="st-key-nav-"] button:focus-visible {{ outline: 2px solid {BRAND_A}; outline-offset: 2px; }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; }} }}
@media (max-width: 900px) {{ .mm-hero-art {{ flex-basis: 125px; }} .mm-plate {{ width: 120px; height: 120px; font-size: 4rem; border-width: 8px; }} }}
@media (max-width: 600px) {{ .mm-hero-art {{ display: none; }} .mm-discovery-note {{ font-size: .7rem; }} .mm-hero {{ padding: 25px; }} }}
</style>
"""
