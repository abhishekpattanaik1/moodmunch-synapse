"""MoodMunch - Streamlit UI.   Run:  streamlit run app.py"""
import time

import streamlit as st

from moodmunch import ui  # noqa: E402
from moodmunch.config import Settings, get_settings  # noqa: E402
from streamlit.errors import StreamlitSecretNotFoundError
from moodmunch.agents.recommender import deterministic_candidates  # noqa: E402
from moodmunch.filters import KNOWN_ALLERGENS, violations  # noqa: E402
from moodmunch.respond import card as build_dish_card
from moodmunch.service import MoodMunch  # noqa: E402
from moodmunch.schemas import UserContext
from moodmunch.login import require_login, show_recovery_settings

st.set_page_config(page_title="MoodMunch · food for your mood", page_icon=str(ui.LOGO_PATH), layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(ui.CSS, unsafe_allow_html=True)

PAGES = ["🍴 Discover", "📖 Menu", "❤️ Favorites", "🧾 Orders", "⚙️ Preferences", "🌤️ Weather", "💬 Feedback", "ℹ️ About"]
NAV_ICONS = [":material/explore:", ":material/restaurant_menu:", ":material/favorite:", ":material/receipt_long:",
             ":material/tune:", ":material/partly_cloudy_day:", ":material/reviews:", ":material/info:"]  # same order as PAGES
DIET_OPTIONS = {"No restriction": None, "Vegan": "vegan", "Vegetarian": "vegetarian",
                "Vegetarian + eggs": "eggetarian", "Non-veg": "non_veg"}
SPICE_LEVELS = ["None", "Mild", "Medium", "Hot"]
CITY_OPTIONS = ["Bengaluru", "Bhubaneswar", "Chennai", "Delhi", "Hyderabad", "Jaipur",
                "Kolkata", "Lucknow", "Mumbai", "Pune", "Shimla", "Other city"]
MOOD_OPTIONS = {
    "Comfort me": ("comfort", "comfort food"),
    "Keep it healthy": ("healthy", "something healthy"),
    "Something light": ("light", "something light"),
    "Feeling hungry": ("filling", "something filling"),
    "Spice it up": ("spicy", "something spicy"),
    "Sweet craving": ("sweet", "something sweet"),
    "Cool me down": ("cold_served", "something cooling"),
    "Warm me up": ("hot_served", "something hot"),
}



@st.cache_resource(show_spinner=False)
def get_app(settings: Settings) -> MoodMunch:
    return MoodMunch(settings=settings)


try:
    secrets = dict(st.secrets)
except StreamlitSecretNotFoundError as exc:
    if exc.__cause__ is not None:
        st.error("Streamlit couldn't read the Secrets TOML. Check for unquoted values or duplicate keys in App settings → Secrets.")
        st.stop()
    st.warning("Streamlit Secrets are missing. Add the app's settings in App settings → Secrets.")
    secrets = {}
app = get_app(get_settings(secrets))
account = require_login(app.db, app.settings)
_, account_label, logout_column = st.columns([6, 2, 1])
with account_label:
    st.caption(f"Signed in as {account['username']}")
with logout_column:
    if st.button('Log out', use_container_width=True):
        st.session_state.clear()
        st.rerun()

if "session" not in st.session_state:
    st.session_state.session = app.new_session(user_id=account['id'])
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


def queue(text: str, guided_context: UserContext | None = None) -> None:
    if st.session_state.queued is not None:
        return
    st.session_state.chat_open = True
    st.session_state.queued = (text, guided_context)
    st.rerun()


def send(text: str, guided_context: UserContext | None = None) -> None:
    st.session_state.messages.append({"role": "user", "content": text})
    with st.spinner("Finding your perfect meal…"):
        result = app.chat(session, text, guided_context=guided_context)
    st.session_state.messages.append({
        "role": "assistant", "content": result.reply, "compact": result.reply_compact,
        "cards": result.cards, "outcome": result.outcome, "intent": result.intent,
        "trace": result.trace, "turn": session.turn})
    if result.order:  # shown after the st.rerun() that follows send()
        st.session_state.celebrate = result.order["order_id"]
    if session.last_weather is not None:  # fresher than our cache
        st.session_state.wx = (session.ctx.city, time.time(), session.last_weather)


# ---------------------------------------------------------------- top bar
c_city, c_wx, _ = st.columns([2.4, 3, 2.2], vertical_alignment="center")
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
if st.session_state.get("page") not in PAGES:
    st.session_state.page = PAGES[0]
if st.session_state.get("nav_to"):  # set by buttons on other pages
    st.session_state.page = st.session_state.pop("nav_to")
with st.sidebar:
    st.markdown(f'<div class="mm-nav-head">{ui.logo()}<div class="mm-nav-title">Explore</div></div>',
                unsafe_allow_html=True)
    # CSS-styled nav items (see "sidebar nav" in ui.CSS); the active page uses the primary style.
    for i, name in enumerate(PAGES):
        active = name == st.session_state.page
        label = name.split(" ", 1)[-1]  # drop the emoji; a Material icon replaces it
        if st.button(label, key=f"nav-{i}", icon=NAV_ICONS[i], type="primary" if active else "secondary",
                     use_container_width=True) and not active:
            st.session_state.page = name
            st.rerun()
page = st.session_state.page
msgs = st.session_state.messages
latest_recommendation = next((
    msg for msg in reversed(msgs)
    if msg.get("intent") == "recommend" or (
        msg.get("cards") and msg.get("outcome", "recommended") == "recommended"
    )
), None)
current_picks = None
if latest_recommendation and latest_recommendation.get("cards"):
    if [c["id"] for c in latest_recommendation["cards"]] == session.last_shown:
        current_picks = latest_recommendation


# ---------------------------------------------------------------- Discover
def render_cards(msg: dict) -> None:
    favorite_ids = set(app.db.list_favorites(session.user_id))
    for start in range(0, len(msg["cards"]), 3):
        row = msg["cards"][start:start + 3]
        for col, c in zip(st.columns(len(row)), row):
            with col, st.container(border=True):
                display_card = {**c, "favorite": c["id"] in favorite_ids}
                st.markdown(ui.dish_card(display_card, app.catalog[c["id"]].image), unsafe_allow_html=True)
                b1, b2 = st.columns([3, 1])
                if b1.button("🛒 Order", key=f"o{msg['turn']}{c['id']}", type="primary", use_container_width=True):
                    queue(f"order {c['name']}")
                if b2.button("❤️", key=f"f{msg['turn']}{c['id']}", help="Add to favorites", use_container_width=True):
                    queue(f"add {c['name']} to favorites")


if page == PAGES[0]:
    if st.session_state.get("celebrate"):
        st.toast(f"Order {st.session_state.pop('celebrate')} placed (simulated) 🎉", icon="✅")
        st.balloons()
    chat_open = st.session_state.get("chat_open", False)
    browse, chat = st.columns([1.65, 1] if chat_open else [4, 1], gap="large")
    last = max((i for i, m in enumerate(msgs)
                if m["role"] == "assistant" and m.get("intent") != "general_question"), default=-1)
    with browse:
        st.markdown(ui.hero(weather, session.ctx.city), unsafe_allow_html=True)
        st.markdown(ui.discovery_note(len(app.catalog), len({d.cuisine for d in app.catalog.values()})),
                    unsafe_allow_html=True)

        # one-tap mood / filter pills: they go through the same agent pipeline as typed messages
        st.markdown(ui.section("What are you craving?", "Pick a mood. Chef Moody will take it from here."), unsafe_allow_html=True)
        for start in range(0, len(ui.QUICK_MOODS), 3):
            for col, (label, text) in zip(st.columns(3), ui.QUICK_MOODS[start:start + 3]):
                if col.button(label, key=f"mood-{label}", use_container_width=True):
                    queue(text)
        with st.expander("Explore cuisines"):
            cuisines = sorted({d.cuisine for d in app.catalog.values()})
            for start in range(0, len(cuisines), 3):
                for col, cuisine in zip(st.columns(3), cuisines[start:start + 3]):
                    if col.button(cuisine, key=f"cu-{cuisine}", use_container_width=True):
                        queue(f"I want {cuisine} food")
        chips = ui.filter_chips(session.ctx)
        if chips:
            st.markdown(chips, unsafe_allow_html=True)

        if current_picks:
            st.markdown(ui.section("Picked for you", "Chef Moody’s recommendations and dishes you add from the menu"),
                        unsafe_allow_html=True)
            render_cards(current_picks)
        elif last >= 0 and msgs[last].get("cards"):
            render_cards(msgs[last])

        # inspiration row: deterministic, weather-aware, respects every active filter
        favs, ratings = app.db.list_favorites(session.user_id), app.db.latest_ratings(session.user_id)
        picks = deterministic_candidates(app.catalog, session.ctx, weather, favs, ratings, k=6)
        if picks:
            title = "Inspired by today's weather" if weather is not None and weather.known else "Popular right now"
            st.markdown(ui.section(title), unsafe_allow_html=True)
            for start in range(0, len(picks), 3):
                for col, p in zip(st.columns(3), picks[start:start + 3]):
                    d = app.catalog[p["id"]]
                    with col, st.container(border=True):
                        st.markdown(ui.inspiration_item(d), unsafe_allow_html=True)
                        if st.button(f"Order · ₹{d.price}", key=f"insp-{d.id}", use_container_width=True):
                            queue(f"order {d.name}")

    with chat:
        st.markdown(ui.chef_launcher_style(compact=chat_open), unsafe_allow_html=True)
        controls = st.columns(2) if chat_open else [st.container()]
        with controls[0]:
            if st.button("Close chat" if chat_open else "Chat with Chef Moody",
                         key="moody_launcher", help="Open or close your conversation with Chef Moody",
                         use_container_width=True):
                st.session_state.chat_open = not chat_open
                st.rerun()
        if chat_open:
            with controls[1]:
                if st.button("＋ New chat", key="new_chat", use_container_width=True):
                    st.session_state.session = app.new_session(user_id=session.user_id)
                    st.session_state.messages = []
                    st.session_state.queued = None
                    for key in list(st.session_state):
                        if key.startswith("meal_") or key in ("moody_message", "celebrate"):
                            st.session_state.pop(key, None)
                    st.rerun()
    if chat_open:
        with chat, st.container(border=True):
            portrait = str(ui.ROOT / "assets" / "agents" / "moody-chef.png")
            st.markdown(ui.agent_header(), unsafe_allow_html=True)
            loading = st.empty()
            queued = st.session_state.queued
            working = queued is not None
            if not msgs or msgs[-1].get("intent") in {"llm_error", "llm_rate_limited", "llm_billing_error"}:
                with st.chat_message("assistant", avatar=portrait):
                    st.markdown("Hi, I'm **Chef Moody**, your MoodMunch food companion. "
                                "Choose your city, mood, food, and budget below — I'll check the weather and find your next meal.")
            guided_prompt = None
            guided_context = None
            # Guided picker is a starting point only; once chatting, the message box takes over.
            if not msgs:
                st.caption("Choose below, or just type a message. I'll check your city's weather automatically.")
                with st.form("meal_choices"):
                    cities = list(CITY_OPTIONS)
                    if session.ctx.city and session.ctx.city not in cities:
                        cities.insert(0, session.ctx.city)
                    selected_city = st.selectbox(
                        "Your city", cities, index=cities.index(session.ctx.city) if session.ctx.city in cities else None,
                        placeholder="Select your city", key="meal_city",
                    )
                    other_city = st.text_input("Other city (optional)", key="meal_other_city",
                                               help="Choose Other city above and type the city here.")
                    mood = st.selectbox("How are you feeling?", list(MOOD_OPTIONS), key="meal_mood")
                    food = st.selectbox("Kind of food", list(DIET_OPTIONS),
                                        index=list(DIET_OPTIONS.values()).index(session.ctx.diet), key="meal_food")
                    cuisines = ["Any cuisine"] + sorted({d.cuisine for d in app.catalog.values()})
                    cuisine = st.selectbox("Cuisine", cuisines,
                                           index=cuisines.index(session.ctx.cuisines[0]) if len(session.ctx.cuisines) == 1 and session.ctx.cuisines[0] in cuisines else 0,
                                           key="meal_cuisine")
                    budget = st.number_input("Amount per dish (₹)", min_value=1,
                                             value=session.ctx.budget if session.ctx.budget is not None else 300,
                                             step=50, key="meal_budget")
                    find_meal = st.form_submit_button(
                        "Find my meal", type="primary", use_container_width=True, disabled=working,
                    )
                if find_meal:
                    chosen_city = other_city.strip().title() if selected_city == "Other city" else selected_city
                    if not chosen_city:
                        st.warning("Please select your city, or enter it under Other city.")
                    else:
                        # These explicit form choices are structured constraints;
                        # they do not depend on the dialogue parser extracting them.
                        ctx = session.ctx.copy()
                        ctx.city, ctx.diet, ctx.budget = chosen_city, DIET_OPTIONS[food], int(budget)
                        ctx.requested_diet = DIET_OPTIONS[food]
                        ctx.item_type = None
                        ctx.serving_temperature = None
                        ctx.cuisines = [] if cuisine == "Any cuisine" else [cuisine]
                        ctx.needs = [MOOD_OPTIONS[mood][0]]
                        guided_context = ctx
                        guided_prompt = (f"Suggest {MOOD_OPTIONS[mood][1]} in {chosen_city}. "
                                         f"Food preference: {food}. Cuisine: {cuisine}. Budget under ₹{int(budget)}.")
            with st.container(height=340, border=False):
                for i, m in enumerate(msgs):
                    with st.chat_message(m["role"], avatar=portrait if m["role"] == "assistant" else "🙂"):
                        if m["role"] == "user":
                            st.markdown(m["content"])
                            continue
                        # Keep dish names, prices and reasons visible in the
                        # conversation even when the cards are outside the panel.
                        if m.get("intent") == "general_question":
                            st.text(m["content"])
                        else:
                            st.markdown(m["content"])
                        if i == last and session.pending_order:
                            ids = session.pending_order.get("dish_ids") or [session.pending_order["dish_id"]]
                            for did in ids:
                                st.markdown(ui.order_summary(app.catalog[did], session.ctx.address, session.ctx.payment), unsafe_allow_html=True)
                            if len(ids) > 1:
                                st.markdown(f"**Total: ₹{sum(app.catalog[did].price for did in ids)}**")
                            b1, b2 = st.columns([1.5, 1])
                            if b1.button("✅ Confirm order", key=f"yes{m['turn']}", type="primary", use_container_width=True):
                                queue("yes")
                            if b2.button("✖ Cancel", key=f"no{m['turn']}", use_container_width=True):
                                queue("no")
            with st.form("moody_message_form", clear_on_submit=True):
                message = st.text_input(
                    "Anything else? Message Chef Moody", key="moody_message",
                    placeholder="e.g. less spicy, show more, or order the first one",
                )
                submitted = st.form_submit_button(
                    "Send message", type="primary", use_container_width=True, disabled=working,
                )
            if queued is not None:
                st.session_state.queued = None
                with loading.container():
                    send(*queued)
                st.rerun()
            prompt = guided_prompt or (message.strip() if submitted else None)
            if prompt:
                queue(prompt, guided_context)

# ---------------------------------------------------------------- Menu
elif page == PAGES[1]:
    st.markdown(ui.section("Full menu", f"{len(app.catalog)} dishes"),
                unsafe_allow_html=True)
    if current_picks and st.button(f"View picks ({len(session.last_shown)})", key="menu-view-picks"):
        st.session_state.nav_to = PAGES[0]
        st.rerun()
    all_cuisines = sorted({d.cuisine for d in app.catalog.values()})
    pick = st.multiselect("Cuisine", all_cuisines, default=[], placeholder="All cuisines")
    ratings_now = app.db.latest_ratings(session.user_id)
    favorite_ids = set(app.db.list_favorites(session.user_id))
    menu_ctx = session.ctx.copy()
    menu_ctx.cuisines, menu_ctx.excluded_ids = [], []  # browsing ignores chat-only picks
    dishes = [(d, violations(d, menu_ctx, ratings_now)) for d in app.catalog.values()
              if not pick or d.cuisine in pick]
    dishes.sort(key=lambda row: (bool(row[1]), row[0].cuisine, row[0].price))
    hidden = sum(bool(issues) for _, issues in dishes)
    show_hidden = False
    if hidden:
        reason_labels = {
            "allergen": "allergy settings", "diet": "diet preferences",
            "requested_diet": "diet preferences", "budget": "budget limit",
            "spice": "spice limit", "item_type": "requested food or drink type",
            "serving_temperature": "serving temperature", "dislike": "ingredients you avoid",
            "low_rating": "previous low ratings",
        }
        reasons = sorted({
            reason_labels.get(issue.code, issue.code.replace("_", " "))
            for _, issues in dishes for issue in issues
        })
        st.caption("Hidden by your current filters · " + " · ".join(reasons))
        show_hidden = st.checkbox(f"Show hidden dishes ({hidden})", key="menu-show-hidden")
    visible = [(d, issues) for d, issues in dishes if show_hidden or not issues]
    for start in range(0, len(visible), 4):
        cols = st.columns(4)
        for col, (d, issues) in zip(cols, visible[start:start + 4]):
            filtered = bool(issues)
            card = {"id": d.id, "name": d.name, "price": d.price, "cuisine": d.cuisine,
                    "diet": ui.DIET_LABEL[d.diet], "spice": d.spice, "calories": d.calories,
                    "protein": d.protein, "reason": d.description, "favorite": False}
            with col, st.container(border=True):
                st.markdown(ui.dish_card(card, d.image), unsafe_allow_html=True)
                if filtered:
                    st.warning("Hidden by your filters · " + " · ".join(issue.detail for issue in issues))
                if current_picks:
                    already_added = d.id in session.last_shown
                    if st.button("In your picks" if already_added else "Add to picks",
                                 key=f"menu-add-{d.id}", disabled=already_added or filtered, use_container_width=True):
                        current_picks["cards"].append(build_dish_card(d, d.description, d.id in favorite_ids))
                        session.last_shown.append(d.id)
                        current_picks["content"] += (
                            f"\n\n**{len(session.last_shown)}. {d.name}** — ₹{d.price} · Added from the menu."
                        )
                        st.toast(f"Added {d.name} to your picks.")
                        st.rerun()
                order_action, favorite_action = st.columns([2, 1])
                if order_action.button("🛒 Order", key=f"menu-{d.id}", disabled=filtered, use_container_width=True):
                    st.session_state.nav_to = PAGES[0]
                    queue(f"order {d.name}")
                is_favorite = d.id in favorite_ids
                if favorite_action.button(
                    "♥" if is_favorite else "♡", key=f"menu-favorite-{d.id}",
                    help=f"{'Remove from' if is_favorite else 'Add to'} favorites · {d.name}",
                    use_container_width=True,
                ):
                    if is_favorite:
                        app.db.remove_favorite(session.user_id, d.id)
                        st.toast(f"Removed {d.name} from favorites.")
                    else:
                        app.db.add_favorite(session.user_id, d.id)
                        st.toast(f"Added {d.name} to favorites.")
                    st.rerun()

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
    show_recovery_settings(app.db, account)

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

# ---------------------------------------------------------------- Feedback
elif page == PAGES[6]:
    from datetime import datetime
    st.markdown(ui.section("Dish Feedback & Ratings", "Your reviews instantly influence the recommender and critic agents. Rating a dish 1-2★ filters it out; rating 4-5★ boosts it!"), unsafe_allow_html=True)
    
    # Form to add feedback
    with st.expander("📝 Leave new feedback on a dish"):
        with st.form("new_feedback_form"):
            # Select from all catalog dishes
            dish_names = sorted([(d.name, d.id) for d in app.catalog.values()])
            selected_dish_name, selected_dish_id = st.selectbox(
                "Choose a dish",
                options=dish_names,
                format_func=lambda x: x[0]
            )
            rating = st.slider("Rating (Stars)", min_value=1, max_value=5, value=5, help="1-2 stars: Blocked from recommendations. 4-5 stars: Boosted!")
            comment = st.text_input("Comment (optional)", placeholder="e.g. delicious, too spicy, perfect dessert")
            
            if st.form_submit_button("Submit Feedback", type="primary"):
                app.db.add_feedback(session.user_id, selected_dish_id, rating, comment.strip() or None)
                st.success(f"Successfully saved feedback for {selected_dish_name}! Ratings: {rating}★")
                st.toast(f"Feedback saved for {selected_dish_name}")
                st.rerun()

    # List past feedback
    feedbacks = app.db.list_feedback(session.user_id)
    if not feedbacks:
        st.info("No feedback left yet. Submit a rating above or say something like 'rate Paneer Tikka 5 stars' in the chat!")
    else:
        st.write("### Your Saved Ratings & Feedback History")
        for fb in feedbacks:
            d = app.catalog.get(fb["dish_id"])
            if d:
                with st.container(border=True):
                    c1, c2 = st.columns([1, 4])
                    with c1:
                        # Display stars
                        stars = "★" * fb["rating"] + "☆" * (5 - fb["rating"])
                        color = "red" if fb["rating"] <= 2 else "green"
                        st.markdown(f"<h3 style='color: {color}; margin:0;'>{stars}</h3>", unsafe_allow_html=True)
                        st.caption(f"{fb['rating']}/5 stars")
                    with c2:
                        st.markdown(f"**{d.name}** ({d.cuisine} · {ui.DIET_LABEL[d.diet]})")
                        if fb["comment"]:
                            st.markdown(f"💬 *\"{fb['comment']}\"*")
                        formatted_date = datetime.fromtimestamp(fb["ts"]).strftime("%b %d, %Y %I:%M %p")
                        st.caption(f"Submitted on {formatted_date}")

# ---------------------------------------------------------------- About
else:
    st.markdown(ui.section("About MoodMunch", "Six cooperating agents, one shared context"), unsafe_allow_html=True)
    st.markdown("""
1. **Dialogue** — uses the LLM to understand intent, preferences and dish references.
2. **Weather** — fetches timestamped OpenWeather evidence (cached, with graceful fallback).
3. **Preference** — owns the shared context; saves lasting preferences, keeps chat-only ones temporary.
4. **Recommender** — hard filters in code (allergies, diet, budget…), then ranking, then optional LLM wording.
5. **Critic** — checks catalog and dietary constraints, then uses LLM inference to review explanation claims.
6. **Order** — simulated order state machine; nothing is ordered without an explicit *yes*.

Allergies and diet are enforced in code, never left to the model.
""")
    st.markdown(ui.section("Meet the team", "Team 17 · IIT Roorkee"), unsafe_allow_html=True)
    members = (
        ("Abhishek Patnaik", "Architecture and integration",
         "Worked on LLM prompts, LangGraph orchestration, shared context, and interface integration."),
        ("Rupesh Kumar", "Recommendations and data",
         "Worked on the Weather and Preference agents, the dish catalog, ranking, favorites, and feedback."),
        ("Sushree Dash", "User experience and quality",
         "Worked on the Critic and Order agents, Chef Moody chat, confirmation flows, and multi-turn testing."),
    )
    for column, (name, role, contribution) in zip(st.columns(3), members):
        with column, st.container(border=True):
            st.markdown(f"#### {name}")
            st.markdown(f"**{role}**")
            st.markdown(contribution)
    st.caption(f"LLM: {app.llm.label} · orchestration: {app.engine} · weather mode: {app.settings.weather_mode} · "
               f"LLM calls this run: {app.llm.calls} (tokens in/out: {app.llm.prompt_tokens}/{app.llm.completion_tokens})")
    st.caption(f"Primary model key: {'configured' if app.settings.llm_api_key else 'missing'} · "
               f"Cohere fallback: {'configured' if app.deps.fallback_llm else 'inactive'} · "
               f"OpenWeather key: {'configured' if app.settings.openweather_api_key else 'missing'}")

# Attribution for the real photographs used throughout the catalog.
photo_credits = ui.ASSET_DIR / "CREDITS.md"
if photo_credits.exists():
    with st.expander("Food photo credits"):
        st.markdown(photo_credits.read_text(encoding="utf-8"))
