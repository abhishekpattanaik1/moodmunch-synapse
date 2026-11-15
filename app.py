"""MoodMunch - Streamlit UI.   Run:  streamlit run app.py"""
import os
import time

import streamlit as st

# Streamlit Cloud: copy Secrets into the environment BEFORE importing the app config.
try:
    for _k, _v in dict(st.secrets).items():
        if isinstance(_v, (str, int, float)):
            os.environ.setdefault(_k, str(_v))
except Exception:  # no secrets file locally
    pass

from moodmunch import ui  # noqa: E402
from moodmunch.agents.recommender import deterministic_candidates  # noqa: E402
from moodmunch.filters import KNOWN_ALLERGENS  # noqa: E402
from moodmunch.service import MoodMunch  # noqa: E402

st.set_page_config(page_title="MoodMunch · food for your mood", page_icon="🍜", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(ui.CSS, unsafe_allow_html=True)

PAGES = ["🍴 Discover", "📖 Menu", "❤️ Favorites", "🧾 Orders", "⚙️ Preferences", "🌤️ Weather", "ℹ️ About"]
DIET_OPTIONS = {"No restriction": None, "Vegan": "vegan", "Vegetarian": "vegetarian",
                "Vegetarian + eggs": "eggetarian", "Non-veg": "non_veg"}
SPICE_LEVELS = ["None", "Mild", "Medium", "Hot"]


@st.cache_resource(show_spinner=False)
def get_app() -> MoodMunch:
    return MoodMunch()


app = get_app()

if "session" not in st.session_state:
    st.session_state.session = app.new_session(user_id="demo")
    st.session_state.messages = []
    st.session_state.queued = None
session = st.session_state.session


def current_weather():
    """Weather for the city in the shared context, cached for 5 minutes per city."""
    city = session.ctx.city
    if not city:
        return None
    cached = st.session_state.get("wx")
    if cached and cached[0] == city and time.time() - cached[1] < 300:
        return cached[2]
    w = app.weather_provider(city)
    st.session_state.wx = (city, time.time(), w)
    return w


def queue(text: str) -> None:
    st.session_state.queued = text
    st.rerun()


def send(text: str) -> None:
    st.session_state.messages.append({"role": "user", "content": text})
    with st.spinner("Finding your perfect meal…"):
        result = app.chat(session, text)
    st.session_state.messages.append({
        "role": "assistant", "content": result.reply, "compact": result.reply_compact,
        "cards": result.cards, "trace": result.trace, "turn": session.turn})
    if result.order:  # shown after the st.rerun() that follows send()
        st.session_state.celebrate = result.order["order_id"]
    if session.last_weather is not None:  # fresher than our cache
        st.session_state.wx = (session.ctx.city, time.time(), session.last_weather)


# ---------------------------------------------------------------- top bar
c_logo, c_city, c_wx, c_new = st.columns([2.2, 2.4, 3, 1.3], vertical_alignment="center")
with c_logo:
    st.markdown(ui.logo(), unsafe_allow_html=True)
with c_city:
    # keep the box in sync when the chat changes the city ("I moved to Chennai")
    if st.session_state.get("_ctx_city", "__unset__") != session.ctx.city:
        st.session_state.city_input = session.ctx.city or ""
        st.session_state._ctx_city = session.ctx.city
    city = st.text_input("City", key="city_input", placeholder="📍 Your city, e.g. Delhi",
                         label_visibility="collapsed")
    if (city.strip().title() or None) != session.ctx.city:
        app.save_profile(session, city=city.strip().title() or None)
        st.session_state._ctx_city = session.ctx.city
weather = current_weather()
with c_wx:
    st.markdown(ui.weather_chip(weather), unsafe_allow_html=True)
with c_new:
    if st.button("＋ New chat", use_container_width=True):
        st.session_state.session = app.new_session(user_id="demo")
        st.session_state.messages = []
        st.rerun()

if st.session_state.get("nav_to"):  # set by buttons on other pages; must happen before the radio is created
    st.session_state.page = st.session_state.pop("nav_to")
page = st.radio("Navigate", PAGES, horizontal=True, label_visibility="collapsed", key="page")


# ---------------------------------------------------------------- Discover
def render_cards(msg: dict) -> None:
    cols = st.columns(len(msg["cards"]))
    for col, c in zip(cols, msg["cards"]):
        with col, st.container(border=True):
            st.markdown(ui.dish_card(c, app.catalog[c["id"]].image), unsafe_allow_html=True)
            b1, b2 = st.columns([3, 1])
            if b1.button("🛒 Order", key=f"o{msg['turn']}{c['id']}", type="primary", use_container_width=True):
                queue(f"order {c['name']}")
            if b2.button("❤️", key=f"f{msg['turn']}{c['id']}", help="Add to favorites", use_container_width=True):
                queue(f"add {c['name']} to favorites")


if page == PAGES[0]:
    if st.session_state.get("celebrate"):
        st.toast(f"Order {st.session_state.pop('celebrate')} placed (simulated) 🎉", icon="✅")
        st.balloons()
    st.markdown(ui.hero(weather, session.ctx.city), unsafe_allow_html=True)

    # one-tap mood / filter pills: they go through the same agent pipeline as typed messages
    pill_cols = st.columns(len(ui.QUICK_MOODS))
    for col, (label, text) in zip(pill_cols, ui.QUICK_MOODS):
        if col.button(label, key=f"mood-{label}", use_container_width=True):
            queue(text)
    cuisines = sorted({d.cuisine for d in app.catalog.values()})
    cuisine_cols = st.columns(len(cuisines))
    for col, cu in zip(cuisine_cols, cuisines):
        if col.button(cu, key=f"cu-{cu}", use_container_width=True):
            queue(f"I want {cu} food")
    chips = ui.filter_chips(session.ctx)
    if chips:
        st.markdown(chips, unsafe_allow_html=True)

    # inspiration row: deterministic, weather-aware, respects every active filter
    favs, ratings = app.db.list_favorites(session.user_id), app.db.latest_ratings(session.user_id)
    picks = deterministic_candidates(app.catalog, session.ctx, weather, favs, ratings, k=6)
    if picks:
        title = "Inspired by today's weather" if weather is not None and weather.known else "Popular right now"
        st.markdown(ui.section(title, "Tap a dish to start an order · everything respects your filters"),
                    unsafe_allow_html=True)
        cols = st.columns(len(picks))
        for col, p in zip(cols, picks):
            d = app.catalog[p["id"]]
            with col:
                st.markdown(ui.inspiration_item(d), unsafe_allow_html=True)
                if st.button(f"Order · ₹{d.price}", key=f"insp-{d.id}", use_container_width=True):
                    queue(f"order {d.name}")

    st.markdown(ui.section("Chat with MoodMunch"), unsafe_allow_html=True)
    prompt = st.chat_input("e.g. I'm in Delhi, it's raining and I want something hot and healthy under ₹300")
    if st.session_state.queued:
        prompt, st.session_state.queued = st.session_state.queued, None
    if prompt:
        send(prompt)
        st.rerun()

    msgs = st.session_state.messages
    if not msgs:
        with st.chat_message("assistant", avatar="🍜"):
            st.markdown("Hi! I'm **MoodMunch**. Tell me your city and what you're in the mood for — "
                        "or tap one of the mood pills above.")
    last = max((i for i, m in enumerate(msgs) if m["role"] == "assistant"), default=-1)
    for i, m in enumerate(msgs):
        with st.chat_message(m["role"], avatar="🍜" if m["role"] == "assistant" else "🙂"):
            if m["role"] == "user":
                st.markdown(m["content"])
                continue
            show_cards = bool(m.get("cards")) and i == last and m["compact"] != m["content"]
            st.markdown(m["compact"] if show_cards else m["content"])
            if show_cards:
                render_cards(m)
            if i == last and session.pending_order:
                d = app.catalog[session.pending_order["dish_id"]]
                st.markdown(ui.order_summary(d, session.ctx.address, session.ctx.payment), unsafe_allow_html=True)
                b1, b2, _ = st.columns([1.4, 1, 4])
                if b1.button("✅ Confirm order", key=f"yes{m['turn']}", type="primary", use_container_width=True):
                    queue("yes")
                if b2.button("✖ Cancel", key=f"no{m['turn']}", use_container_width=True):
                    queue("no")
            if m.get("trace"):
                with st.expander("How I decided · agent trace"):
                    for t in m["trace"]:
                        st.markdown(f"**{t['agent']}** — {t['summary']}")

# ---------------------------------------------------------------- Menu
elif page == PAGES[1]:
    from moodmunch.filters import eligible_dishes
    st.markdown(ui.section("Full menu", f"{len(app.catalog)} dishes · only dishes that fit your saved filters are shown"),
                unsafe_allow_html=True)
    all_cuisines = sorted({d.cuisine for d in app.catalog.values()})
    pick = st.multiselect("Cuisine", all_cuisines, default=[], placeholder="All cuisines")
    ratings_now = app.db.latest_ratings(session.user_id)
    menu_ctx = session.ctx.copy()
    menu_ctx.cuisines, menu_ctx.excluded_ids = [], []  # browsing ignores chat-only picks
    safe = [d for d in eligible_dishes(app.catalog, menu_ctx, None, ratings_now)
            if not pick or d.cuisine in pick]
    safe.sort(key=lambda d: (d.cuisine, d.price))
    hidden = len(app.catalog) - len(eligible_dishes(app.catalog, menu_ctx, None, ratings_now))
    if hidden:
        st.caption(f"{hidden} dishes hidden because of your diet / allergy / budget settings.")
    for start in range(0, len(safe), 4):
        cols = st.columns(4)
        for col, d in zip(cols, safe[start:start + 4]):
            card = {"id": d.id, "name": d.name, "price": d.price, "cuisine": d.cuisine,
                    "diet": ui.DIET_LABEL[d.diet], "spice": d.spice, "calories": d.calories,
                    "protein": d.protein, "reason": d.description, "favorite": False}
            with col, st.container(border=True):
                st.markdown(ui.dish_card(card, d.image), unsafe_allow_html=True)
                if st.button("🛒 Order", key=f"menu-{d.id}", use_container_width=True):
                    st.session_state.nav_to = PAGES[0]
                    queue(f"order {d.name}")

# ---------------------------------------------------------------- Favorites
elif page == PAGES[2]:
    st.markdown(ui.section("Your favorites", "Dishes you love — they get a ranking boost"), unsafe_allow_html=True)
    favs = app.db.list_favorites(session.user_id)
    if not favs:
        st.info("No favorites yet. In the chat say *add the first one to favorites* or tap ❤️ on a dish.")
    for start in range(0, len(favs), 3):
        cols = st.columns(3)
        for col, fid in zip(cols, favs[start:start + 3]):
            d = app.catalog[fid]
            card = {"id": d.id, "name": d.name, "price": d.price, "cuisine": d.cuisine,
                    "diet": ui.DIET_LABEL[d.diet], "spice": d.spice, "calories": d.calories,
                    "protein": d.protein, "reason": d.description, "favorite": True}
            with col, st.container(border=True):
                st.markdown(ui.dish_card(card, d.image), unsafe_allow_html=True)
                if st.button("Remove", key=f"rm{fid}", use_container_width=True):
                    app.db.remove_favorite(session.user_id, fid)
                    st.rerun()

# ---------------------------------------------------------------- Orders
elif page == PAGES[3]:
    st.markdown(ui.section("Order history", "All orders are simulated"), unsafe_allow_html=True)
    orders = app.db.list_orders(session.user_id)
    if orders:
        st.markdown("".join(ui.order_row(o) for o in orders), unsafe_allow_html=True)
    else:
        st.info("No orders yet — your first one is a chat away.")

# ---------------------------------------------------------------- Preferences
elif page == PAGES[4]:
    st.markdown(ui.section("My preferences", "Saved between sessions. Things you say with “today” or “for now” only apply to that chat."),
                unsafe_allow_html=True)
    ctx = session.ctx
    with st.form("prefs"):
        diet_label = next((k for k, v in DIET_OPTIONS.items() if v == ctx.diet), "No restriction")
        diet = st.selectbox("Dietary preference", list(DIET_OPTIONS), index=list(DIET_OPTIONS).index(diet_label))
        allergies = st.multiselect("Allergies", sorted(KNOWN_ALLERGENS),
                                   default=[a for a in ctx.allergies if a in KNOWN_ALLERGENS])
        dislikes = st.text_input("Dislikes (comma separated)", ", ".join(ctx.dislikes))
        spice = st.select_slider("Maximum spice", options=["No limit"] + SPICE_LEVELS,
                                 value="No limit" if ctx.max_spice is None else SPICE_LEVELS[ctx.max_spice])
        address = st.text_input("Delivery address (simulated)", ctx.address or "")
        payment = st.radio("Payment (simulated)", ["UPI (Simulated)", "Cash on Delivery (Simulated)"],
                           index=0 if ctx.payment.startswith("UPI") else 1, horizontal=True)
        if st.form_submit_button("Save preferences", type="primary"):
            app.save_profile(
                session, diet=DIET_OPTIONS[diet], allergies=allergies,
                dislikes=[d.strip().lower() for d in dislikes.split(",") if d.strip()],
                max_spice=None if spice == "No limit" else SPICE_LEVELS.index(spice),
                address=address.strip() or None, payment=payment)
            st.success("Saved!")

# ---------------------------------------------------------------- Weather
elif page == PAGES[5]:
    st.markdown(ui.hero(weather, session.ctx.city), unsafe_allow_html=True)
    if weather is not None and weather.known:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(weather.city or "City", f"{weather.temp_c:.0f}°C", f"feels {weather.feels_like_c:.0f}°C", delta_color="off")
        c2.metric("Humidity", f"{weather.humidity}%")
        c3.metric("Wind", f"{weather.wind_kmh} km/h")
        c4.metric("Condition", weather.description.title() or "-")
        st.caption(f"Source: {weather.source} · evidence id `{weather.evidence_id}` · bucket: {weather.bucket}"
                   f"{' · rainy' if weather.rainy else ''}")
    elif weather is not None and weather.error:
        st.warning(weather.error)
    else:
        st.info("Set your city in the top bar to see live weather.")
    with st.expander("Shared context the agents are using"):
        st.json(session.ctx.to_dict())

# ---------------------------------------------------------------- About
else:
    st.markdown(ui.section("About MoodMunch", "Six cooperating agents, one shared context"), unsafe_allow_html=True)
    st.markdown("""
1. **Dialogue** — understands the message (LLM with a rule-based safety net) and routes it.
2. **Weather** — fetches timestamped OpenWeather evidence (cached, with graceful fallback).
3. **Preference** — owns the shared context; saves lasting preferences, keeps chat-only ones temporary.
4. **Recommender** — hard filters in code (allergies, diet, budget…), then ranking, then optional LLM wording.
5. **Critic** — independently re-verifies every pick (real dish? safe? true claims?) and can send it back.
6. **Order** — simulated order state machine; nothing is ordered without an explicit *yes*.

Allergies and diet are enforced in code, never left to the model.
""")
    st.caption(f"LLM: {app.llm.label} · orchestration: {app.engine} · weather mode: {app.settings.weather_mode} · "
               f"LLM calls this run: {app.llm.calls} (tokens in/out: {app.llm.prompt_tokens}/{app.llm.completion_tokens})")
