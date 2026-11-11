"""MoodMunch - Streamlit UI.   Run:  streamlit run app.py"""
import os

import streamlit as st

# Streamlit Cloud: copy Secrets into the environment BEFORE importing the app config.
try:
    for _k, _v in dict(st.secrets).items():
        if isinstance(_v, (str, int, float)):
            os.environ.setdefault(_k, str(_v))
except Exception:  # no secrets file locally
    pass

from moodmunch.agents.recommender import NEED_LABEL  # noqa: E402
from moodmunch.filters import KNOWN_ALLERGENS  # noqa: E402
from moodmunch.service import MoodMunch  # noqa: E402

st.set_page_config(page_title="MoodMunch", page_icon="🍜", layout="wide")

PAGES = ["💬 Chat", "🌤️ Weather", "⚙️ My Preferences", "❤️ Favorites", "🧾 Order History", "ℹ️ About"]
DIET_OPTIONS = {"No restriction": None, "Vegan": "vegan", "Vegetarian": "vegetarian",
                "Vegetarian + eggs": "eggetarian", "Non-veg": "non_veg"}


@st.cache_resource(show_spinner=False)
def get_app() -> MoodMunch:
    return MoodMunch()


app = get_app()

if "session" not in st.session_state:
    st.session_state.session = app.new_session(user_id="demo")
    st.session_state.messages = []
    st.session_state.queued = None
session = st.session_state.session


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🍜 MoodMunch")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()
    # keep the box in sync when the chat changes the city ("I moved to Chennai")
    if st.session_state.get("_ctx_city", "__unset__") != session.ctx.city:
        st.session_state.city_input = session.ctx.city or ""
        st.session_state._ctx_city = session.ctx.city
    city = st.text_input("📍 Your city", key="city_input", placeholder="e.g. Delhi")
    if (city.strip().title() or None) != session.ctx.city:
        app.save_profile(session, city=city.strip().title() or None)
        st.session_state._ctx_city = session.ctx.city
    st.caption(f"LLM: **{app.llm.label}**")
    st.caption(f"Orchestration: **{app.engine}** · Weather: **{app.settings.weather_mode}**")
    if st.button("🔄 New chat"):
        st.session_state.session = app.new_session(user_id="demo")
        st.session_state.messages = []
        st.rerun()


def send(text: str) -> None:
    st.session_state.messages.append({"role": "user", "content": text})
    with st.spinner("Thinking…"):
        result = app.chat(session, text)
    st.session_state.messages.append({
        "role": "assistant", "content": result.reply, "cards": result.cards, "trace": result.trace,
        "turn": session.turn})


# ---------------------------------------------------------------- pages
if page == PAGES[0]:
    st.title("Chat with MoodMunch")
    st.caption("Personalised food picks based on weather, your tastes and your budget.")
    prompt = st.chat_input("e.g. I'm in Delhi, it's raining and I want something hot and healthy under ₹300")
    if st.session_state.queued:
        prompt, st.session_state.queued = st.session_state.queued, None
    if prompt:
        send(prompt)

    msgs = st.session_state.messages
    if not msgs:
        with st.chat_message("assistant"):
            st.markdown("Hi! I'm **MoodMunch** 🍜 Tell me where you are and what you're in the mood for.")
    last_idx = max((i for i, m in enumerate(msgs) if m["role"] == "assistant"), default=-1)
    for i, m in enumerate(msgs):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                if m.get("cards") and i == last_idx:
                    cols = st.columns(len(m["cards"]))
                    for col, c in zip(cols, m["cards"]):
                        with col:
                            with st.container(border=True):
                                st.markdown(f"**{c['name']}**  \n₹{c['price']} · {c['diet']}")
                                st.caption(f"{c['calories']} kcal · {c['protein']} g protein · {c['fat']} g fat")
                                if st.button("🛒 Order", key=f"o{m['turn']}{c['id']}"):
                                    st.session_state.queued = f"order {c['name']}"
                                    st.rerun()
                                if st.button("❤️ Favorite", key=f"f{m['turn']}{c['id']}"):
                                    st.session_state.queued = f"add {c['name']} to favorites"
                                    st.rerun()
                if i == last_idx and session.pending_order:
                    b1, b2, _ = st.columns([1, 1, 4])
                    if b1.button("✅ Confirm order", key=f"yes{m['turn']}"):
                        st.session_state.queued = "yes"
                        st.rerun()
                    if b2.button("✖ Cancel", key=f"no{m['turn']}"):
                        st.session_state.queued = "no"
                        st.rerun()
                if m.get("trace"):
                    with st.expander("How I decided (agent trace)"):
                        for t in m["trace"]:
                            st.markdown(f"**{t['agent']}** — {t['summary']}")

elif page == PAGES[1]:
    st.title("Weather & context")
    w = session.last_weather
    if w is not None and w.known:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(w.city or "City", f"{w.temp_c:.0f}°C", f"feels {w.feels_like_c:.0f}°C", delta_color="off")
        c2.metric("Humidity", f"{w.humidity}%")
        c3.metric("Wind", f"{w.wind_kmh} km/h")
        c4.metric("Condition", w.description.title() or "-")
        st.caption(f"Source: {w.source} · evidence id `{w.evidence_id}` · bucket: {w.bucket}"
                   f"{' · rainy' if w.rainy else ''}")
    elif w is not None and w.error:
        st.warning(w.error)
    else:
        st.info("Ask for a recommendation in the chat (with your city set) and the weather evidence will show here.")
    st.subheader("Shared context the agents are using")
    st.json(session.ctx.to_dict())

elif page == PAGES[2]:
    st.title("My preferences")
    st.caption("Saved preferences are remembered between sessions. Things you say in chat with "
               "'today' or 'for now' only apply to that chat.")
    ctx = session.ctx
    with st.form("prefs"):
        diet_label = next((k for k, v in DIET_OPTIONS.items() if v == ctx.diet), "No restriction")
        diet = st.selectbox("Dietary preference", list(DIET_OPTIONS), index=list(DIET_OPTIONS).index(diet_label))
        allergies = st.multiselect("Allergies", sorted(KNOWN_ALLERGENS), default=[a for a in ctx.allergies if a in KNOWN_ALLERGENS])
        dislikes = st.text_input("Dislikes (comma separated)", ", ".join(ctx.dislikes))
        spice = st.select_slider("Maximum spice", options=["No limit", "None", "Mild", "Medium", "Hot"],
                                 value="No limit" if ctx.max_spice is None else ["None", "Mild", "Medium", "Hot"][ctx.max_spice])
        address = st.text_input("Delivery address (simulated)", ctx.address or "")
        payment = st.radio("Payment (simulated)", ["UPI (Simulated)", "Cash on Delivery (Simulated)"],
                           index=0 if ctx.payment.startswith("UPI") else 1, horizontal=True)
        if st.form_submit_button("Save preferences"):
            app.save_profile(
                session, diet=DIET_OPTIONS[diet], allergies=allergies,
                dislikes=[d.strip().lower() for d in dislikes.split(",") if d.strip()],
                max_spice=None if spice == "No limit" else ["None", "Mild", "Medium", "Hot"].index(spice),
                address=address.strip() or None, payment=payment)
            st.success("Saved!")

elif page == PAGES[3]:
    st.title("Favorites")
    favs = app.db.list_favorites(session.user_id)
    if not favs:
        st.info("No favorites yet. In the chat say *add the first one to favorites*.")
    for fid in favs:
        d = app.catalog[fid]
        with st.container(border=True):
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"**{d.name}** — ₹{d.price} · {d.cuisine}  \n{d.description}")
            if c2.button("Remove", key=f"rm{fid}"):
                app.db.remove_favorite(session.user_id, fid)
                st.rerun()

elif page == PAGES[4]:
    st.title("Order history (simulated)")
    orders = app.db.list_orders(session.user_id)
    if orders:
        st.dataframe(orders, use_container_width=True, hide_index=True)
    else:
        st.info("No orders yet.")

else:
    st.title("About MoodMunch")
    st.markdown("""
**Six cooperating agents** share one structured context so instructions are never lost between steps:

1. **Dialogue** — understands the message (LLM with a rule-based safety net) and routes it.
2. **Weather** — fetches timestamped OpenWeather evidence (cached, with graceful fallback).
3. **Preference** — owns the shared context; saves lasting preferences, keeps chat-only ones temporary.
4. **Recommender** — hard filters in code (allergies, diet, budget…), then ranking, then optional LLM wording.
5. **Critic** — independently re-verifies every pick (real dish? safe? true claims?) and can send it back.
6. **Order** — simulated order state machine; nothing is ordered without an explicit *yes*.

Allergies and diet are enforced in code, never left to the model.
""")
    st.caption(f"LLM provider: {app.llm.label} · LLM calls this run: {app.llm.calls} "
               f"(tokens in/out: {app.llm.prompt_tokens}/{app.llm.completion_tokens})")
