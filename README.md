# MoodMunch 🍜
**A context-preserving multi-agent assistant for weather- and preference-aware food recommendations**
IIT Roorkee · Agentic AI capstone · Team 17

Six cooperating agents (Dialogue, Weather, Preference, Recommender, Critic, Order) orchestrated with **LangGraph**, a **Streamlit** UI, **SQLite** persistence and a provider-agnostic LLM client (local **Ollama**, Groq, Gemini, OpenRouter, OpenAI — or no LLM at all).

## 1. Quick start (local, plain venv)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env   then edit it
```

**An LLM provider is required.** Configure `.streamlit/secrets.toml` with
`LLM_PROVIDER = "openrouter"`, `OPENROUTER_API_KEY`, and your `LLM_MODEL`.
There is no offline dialogue parser or mock application mode.

**Step 2 – add the real pieces** by editing `.env`:
```
OPENWEATHER_API_KEY=your_key
WEATHER_MODE=live
LLM_PROVIDER=ollama          # needs: install Ollama, then `ollama pull llama3.2:3b`
```
Other low-cost options: `groq` (fast, free tier, `GROQ_API_KEY`), `gemini`, `openrouter`, `openai` (`gpt-4o-mini`).
Override the model with `LLM_MODEL=...`. Model names change over time — check your provider's current list.

**Step 3 – run the app:**
```bash
streamlit run app.py
```

## 1b. The UI (food-app style)
Top bar (logo · city box · live-weather chip · new chat), pill navigation, a **weather-themed hero banner**
(rain → indigo ☔, heat → orange ☀️, cold → blue ❄️), one-tap **mood pills** (they go through the same agent
pipeline as typed text, so context is preserved), live **active-filter chips**, an **"Inspired by today's weather"**
row of round dish images, rich recommendation cards (price badge, Indian veg/non-veg mark, spice/kcal/protein,
the agents' reason), a simulated-checkout card, and a "How I decided" agent trace under each reply.

**Menu variety:** 58 dishes across 12 cuisines (Indian, South Indian, Street Food, Chinese, Italian, Thai,
Japanese, Mexican, Mediterranean, Continental, Dessert, Beverage). Browse them on the **Menu** page, tap a
cuisine pill on Discover, or just say *"I want Thai"*. Saying *"Indian"* also covers South Indian and street food.

**Real food photos — one command (run on your machine, needs internet):**
```bash
python -m tools.fetch_photos --dry-run     # preview which photo would be chosen per dish
python -m tools.fetch_photos               # download, square-crop to 640px -> assets/dishes/<id>.jpg
python -m tools.fetch_photos --only masala_dosa --force   # redo one dish
```
It pulls only CC0 / public-domain / CC BY / CC BY-SA images from Wikimedia Commons and writes the required
attribution to `assets/dishes/CREDITS.md` (keep it, and cite it in your report). Search can pick a wrong
image, so eyeball the results and drop your own `<dish_id>.jpg` over any you dislike.

**Manual photos:** drop `assets/dishes/<dish_id>.jpg` (ids are in `data/dishes.json`) or set `"image": "https://…"`
on a dish. Without a photo each dish gets a coloured emoji disc. Use photos you own or that are licensed
(your own, Unsplash/Pexels) — don't copy images from Zomato/Swiggy. Styling lives in `moodmunch/ui.py`
(colours at the top: `BRAND_A`, `BRAND_B`).

## 2. Architecture

```
                         ┌────────────┐   ┌─────────────┐
 user message ─────────▶ │  Dialogue  │──▶│ Preference  │──┬─ recommend ─▶ Weather ─▶ Recommender ⇄ Critic ─┐
                         └────────────┘   └─────────────┘  ├─ order / favorite / feedback / history ─▶ Order ┤
                                                           └─ greet / thanks / other ───────────────────────┴▶ Respond
 Shared context: UserContext · Weather evidence · last shown dishes · pending order   (SQLite: profile, favorites, feedback, orders, traces)
```

| Agent | Role | LLM? |
|---|---|---|
| Dialogue | Intent + context-update extraction; rule parser is the fallback and the gate for order confirmation | optional |
| Weather | OpenWeather call, 10-min cache, timeout, graceful fallback, timestamped evidence id | no |
| Preference | Single owner of `UserContext`; saved vs. this-chat-only updates; reloads favorites/ratings | no |
| Recommender | Hard filters **in code** → deterministic ranking → optional LLM re-rank + one-line reasons | optional |
| Critic | Independently re-derives the safe pool; checks grounding, constraints, false claims ("vegan", "gluten-free"…); bounded revise loop with verified fallback | no (rules) |
| Order | Strict state machine `idle → pending → placed`; re-checks allergy/diet at confirmation | no |

### Design decisions (and why)
- **Safety is code, not prompts.** Allergies and diet are hard filters in `filters.py`. The Recommender and the Critic both call it, so "safe" has one definition. Allergy removal is allowed but always comes with a double-check warning; allergy/diet are never auto-relaxed.
- **The LLM is optional and fenced in.** It can't confirm an order, can't drop an allergy the rules detected, and everything it outputs is validated. Bad JSON/outage → rule-based fallback.
- **Critic loop is bounded** (`MAX_REVISIONS`, default 2); afterwards a deterministic verified fallback is used, so a turn always ends.
- **Context changes mid-conversation** ("actually my budget is 150", "I moved to Chennai", "I'm not vegetarian today") re-run the pipeline with the updated shared context. Scope matters: lasting facts are saved; "today / for now" is chat-only.
- **FastAPI was skipped** (Streamlit calls the graph directly) — fewer moving parts and it deploys to Streamlit Cloud as-is. **Chroma was skipped** because with 20 dishes tag-based ranking is exact and simpler; the catalog loader is isolated if you want to add embeddings later.
- **Dataclasses instead of Pydantic** for the shared context; LLM output is validated by hand in `_validate_llm`. Swapping in Pydantic only touches `schemas.py`.

## 3. Evaluation (31 multi-turn scenarios)

```bash
python -m eval.run_eval                       # multi-agent; calls the configured LLM
LLM_PROVIDER=ollama python -m eval.run_eval --baseline   # multi-agent (LLM) vs single-agent baseline
python -m eval.run_eval --only B02 --verbose
```
Categories: basic · mid-chat context changes · safety/allergies · order flow · memory · robustness.
Safety is judged against **ground-truth constraints written in each scenario**, not against what either system believes. Metrics: scenario/turn pass rate, constraint-violation rate over all shown dishes, hallucinated dishes, per-category pass. Results are written to `eval/results/latest.json`.

The **single-agent baseline** gets the same catalog, the weather (generously supplied by the harness) and the full chat history in one prompt. It has no tools, so order-flow expectations are scored only for the multi-agent app.

## 4. Deploy to Streamlit Community Cloud
1. Push to GitHub (`.env` and `data/moodmunch.db` are git-ignored).
2. New app → select `app.py`. In **Secrets**, paste the contents of `.streamlit/secrets.toml.example` with real keys.
3. Use a **hosted** LLM there (e.g. `groq`); a local Ollama is not reachable from the cloud.
4. The filesystem is ephemeral: saved preferences/orders reset when the app restarts. For persistence swap `db.py` to a hosted database.

## 5. Project layout
```
app.py                 Streamlit UI (Discover/Chat, Menu, Favorites, Orders, Preferences, Weather, About)
chat_cli.py            terminal chat for quick tests
moodmunch/
  graph.py             LangGraph wiring + built-in fallback runner
  service.py           MoodMunch.chat(): the one entry point
  agents/              dialogue, preference, recommender, critic, order
  filters.py           deterministic constraint engine + ranking
  weather.py llm.py db.py schemas.py respond.py config.py catalog.py
data/dishes.json       58 dishes, 12 cuisines (each has a photo_query for the photo fetcher)
tools/fetch_photos.py  downloads openly licensed dish photos from Wikimedia Commons
eval/                  scenarios.py (31) · run_eval.py
tests/test_core.py     40 offline tests
assets/dishes/         put real dish photos here
moodmunch/ui.py        CSS theme + HTML builders for the UI
```

## 6. What has and hasn't been verified
Tests cover typed model outputs, constraint enforcement, critic rejection, and UI behavior using model-response fixtures. Live model behavior requires separate integration checks.

## Secrets for development and Community Cloud

For local development, put top-level settings in `.streamlit/secrets.toml`
(which is ignored by Git):

```toml
LLM_PROVIDER = "openai"
OPENAI_API_KEY = "your-key"
WEATHER_MODE = "live"
OPENWEATHER_API_KEY = "your-weather-key"
```

On Streamlit Community Cloud, paste those settings into the app's **Settings → Secrets**.
The UI reads `st.secrets` in both environments. CLI and evaluation runs can also
read the local secrets file directly. Each setting is resolved in this order:
process environment, secrets, `.env`, then built-in defaults. Use each key once.
Restart the app after changing secrets, since the application resource is cached.
Python 3.11 or later is required for TOML support.

## LLM dialogue understanding

With OpenRouter enabled, Dialogue uses the model to interpret every chat message,
including confirmations and follow-ups. It does not run the regex parser or
silently fall back to it. If interpretation fails, the app asks the user to retry.
Structured validation, catalog constraints, Critic checks, and the pending-order
state remain enforced in code. The legacy offline parser has been removed. Tests use explicit model-response fixtures instead of a runtime parser.
