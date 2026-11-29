# MoodMunch 🍜
**A context-preserving multi-agent assistant for weather- and preference-aware food recommendations**
IIT Roorkee · Agentic AI capstone · Team 17

Six cooperating agents (Dialogue, Weather, Preference, Recommender, Critic, Order) orchestrated with **LangGraph**, a **Streamlit** UI, **SQLite** persistence and a provider-agnostic LLM client (local **Ollama**, Groq, Gemini, OpenRouter, OpenAI — or no LLM at all).

## 1. Quick start (local, plain venv)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**An LLM provider is required.** Configure `.streamlit/secrets.toml` with
`LLM_PROVIDER = "openrouter"`, `OPENROUTER_API_KEY`, and your `LLM_MODEL`.
There is no offline dialogue parser or mock application mode.

**Step 2 – configure the app** in `.streamlit/secrets.toml`. Set
`OPENWEATHER_API_KEY` and `WEATHER_MODE = "live"` for live weather.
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

**Menu variety:** 70 dishes across 15 cuisines (Indian, South Indian, Street Food, Chinese, Italian, Thai,
Japanese, Mexican, Mediterranean, Middle Eastern, Korean, Vietnamese, Continental, Dessert, Beverage). Browse them on the **Menu** page, tap a
cuisine pill on Discover, or just say *"I want Thai"*. Saying *"Indian"* also covers South Indian and street food.

**Food photographs:** the catalog uses local images in `assets/dishes/<dish_id>.jpg`.
Replace a photo using the same dish ID to update it. Source and license information
is preserved in `assets/dishes/CREDITS.md` and `photo_sources.json`; credits are
also available through the UI. The former download script has been removed.

### Accounts

The app opens on a login page. Use **Create account** to choose a username and
a password of at least 12 characters. Accounts and salted PBKDF2 password hashes
are stored in the configured SQLite database. Each account has separate saved
preferences, favorites, feedback and orders. Five failed login attempts lock that
username for 15 minutes. **Log out** clears the browser session's chat and account
state. Refreshing or reconnecting may require signing in again.

Existing shared demo data is retained in SQLite and is not assigned to new accounts.
For password recovery, save an email at signup or under **Preferences → Password
recovery**. You can also generate and save a one-time recovery code there.
Use the **Reset password** tab on the sign-in page to enter either code.
Email reset codes expire after 15 minutes. Resetting a password signs out older sessions.

To enable email delivery, set `SMTP_HOST` and `SMTP_FROM` in Streamlit Secrets.
Set `SMTP_USERNAME` and `SMTP_PASSWORD` if your relay
requires authentication. `SMTP_PORT` defaults to 587 with STARTTLS. Port 465
uses implicit TLS.

On Community Cloud, local SQLite data can be lost when the app is redeployed or
its filesystem is reset; use persistent storage for durable accounts.

### Response validation and monitoring

`MoodMunch.chat()` returns a Pydantic `TurnResult` with validated reply text,
dish cards, weather, order receipt and trace events. Use `result.model_dump(mode="json")`
when a caller needs a JSON-compatible dictionary.

To enable LangSmith, set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in
Streamlit Secrets. Set `LANGSMITH_PROJECT` to choose a
project. It defaults to `MoodMunch`. Restart the app after changing these settings.

Each LangSmith run records the turn's latency, intent, outcome, recommendation
count and agent sequence. Chat text, preferences, reply text and order details
stay out of LangSmith. Local SQLite traces remain available.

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
| Critic | Re-derives the eligible pool in code, then uses independent LLM inference to review explanation claims against catalog facts and context; bounded revise loop and reviewed fallback | yes |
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
python -m eval.run_eval                                    # multi-agent, 1 run
python -m eval.run_eval --runs 5 --conditions multi,no-critic,single,tool,self-refine
python -m eval.run_eval --only A01,B02 --runs 2 --verbose  # quick check
python -m eval.run_eval --category safety --runs 5
```
Categories: basic · mid-chat context changes · safety/allergies · order flow · memory · robustness.
Safety is judged against **ground-truth constraints written in each scenario**, not against what either system believes.

**Conditions (ablations).** Each isolates one design factor:

| Condition | What it is | Isolates |
|---|---|---|
| `multi` | Full system (code filters + LLM Critic) | — reference |
| `no-critic` | Same, `CRITIC_MODE=structural` (deterministic checks only) | Marginal value of the LLM Critic |
| `single` | One LLM call, whole catalog in the prompt, no code filters | Everything |
| `tool` | One LLM agent whose only catalog access is a code-filtered `search_dishes` tool | Agent decomposition vs. code filtering |
| `self-refine` | `single` + one self-critique/revision by the same model | Independent vs. self critique |

**Statistics.** `--runs k` repeats every scenario to measure LLM variance. Reported per condition: scenario pass rate with a bootstrap 95% CI over scenarios, turn pass and violation rates with Wilson 95% CIs, flakiness (scenarios whose verdict changes across runs), LLM calls / tokens / p95 latency per turn, and a failure taxonomy. Conditions are compared with an **exact McNemar test** on per-scenario majority verdicts. Comparisons use only the **common checks** that apply to every system; order-flow, reply-text and shared-state checks need the multi-agent machinery and are reported separately.

**Reproducibility.** Every run writes `eval/results/<timestamp>[_label].json` (plus `latest.json`) with the model, provider, git commit and dirty flag, arguments and per-turn records. Weather uses fixtures, so the remaining variance is the LLM's. `eval/results/` is git-ignored: copy the runs you cite into the report.

**Experience log (self-improving loop).** Each recommendation turn is appended to `eval/results/experience.jsonl` as a `(context, action, reward)` record (`moodmunch/experience.py`): the constraints and weather the agents acted on, the dishes shown with the ranker's feature vector, and a reward with failure reasons. The ranker is linear (`score = RANK_WEIGHTS · dish_features`, `moodmunch/filters.py`), so a learning-to-rank model or contextual bandit can learn new weights from this log, and later from live rewards (orders, ratings), without changing the safety filters.

## 4. Deploy to Streamlit Community Cloud
1. Push to GitHub (`.env` and `data/moodmunch.db` are git-ignored).
2. New app → select `app.py`. In **Secrets**, enter the top-level settings shown below with real keys.
3. Use a **hosted** LLM there (e.g. `groq`); a local Ollama is not reachable from the cloud.
4. The filesystem is ephemeral: saved preferences/orders reset when the app restarts. For persistence swap `db.py` to a hosted database.

## 5. Project layout
```
app.py                 Streamlit UI (Discover/Chat, Menu, Favorites, Orders, Preferences, Weather, About)
moodmunch/
  graph.py             LangGraph wiring + built-in fallback runner
  service.py           MoodMunch.chat(): the one entry point
  agents/              dialogue, preference, recommender, critic, order
  filters.py           deterministic constraint engine + ranking
  weather.py llm.py db.py schemas.py respond.py config.py catalog.py
data/dishes.json       70 dishes, 15 cuisines, diet/allergen/category metadata
eval/                  scenarios.py (31) · run_eval.py
tests/test_core.py     40 offline tests
assets/dishes/         local photographs and source/license credits
moodmunch/ui.py        CSS theme + HTML builders for the UI
```

## 6. What has and hasn't been verified
Tests cover typed model outputs, constraint enforcement, critic rejection, and UI behavior using model-response fixtures. Live model behavior requires separate integration checks.

## Secrets for development and Community Cloud

For local development, put top-level settings in `.streamlit/secrets.toml`
(which is ignored by Git):

```toml
LLM_PROVIDER = "openrouter"
OPENROUTER_API_KEY = "your-primary-key"
LLM_FALLBACK_PROVIDER = "cohere"
COHERE_API_KEY = "your-fallback-key"
WEATHER_MODE = "live"
OPENWEATHER_API_KEY = "your-weather-key"
```

On Streamlit Community Cloud, enter those settings in **Settings → Secrets**.
The shared `.streamlit/config.toml` contains only Streamlit theme settings.
The web app reads all provider, weather, monitoring and email settings from
`st.secrets`, with built-in defaults for omitted settings. Keep the keys at
the top level and define each key once. CLI and evaluation runs still resolve
settings from the process environment, local secrets, `.env`, then built-in defaults.
Restart the app after changing secrets, since the application resource is cached.
Python 3.11 or later is required for TOML support.

## LLM dialogue understanding

With OpenRouter enabled, Dialogue uses the model to interpret every chat message,
including confirmations and follow-ups. It does not run the regex parser or
silently fall back to it. If interpretation fails, the app asks the user to retry.
Structured validation, catalog constraints, Critic checks, and the pending-order
state remain enforced in code. The legacy offline parser has been removed. Tests use explicit model-response fixtures instead of a runtime parser.

### Critic inference

Set `LLM_FALLBACK_PROVIDER = "cohere"` and `COHERE_API_KEY` in Streamlit Secrets to use Cohere when
Dialogue cannot interpret a chat turn with the primary provider, and for the
final recommendation fallback. Order selections still require a separate
confirmation. `COHERE_MODEL` can override the default `command-a-plus-05-2026`.
Without a Cohere key, the final recommendation fallback uses the primary model.

The Critic no longer uses regex claim matching. A separate LLM call reviews candidate explanations against structured catalog facts, user constraints and weather evidence. It handles paraphrases and negation and returns typed issues. Catalog membership, eligibility and structural checks remain deterministic. If semantic review is unavailable or invalid, the graph makes one more model call to select eligible IDs. Recommender receives Dialogue’s interpretation, the latest message and recent conversation on both passes. The fallback uses a fixed explanation and checks each ID against the catalog and current constraints.

### No regex-based interpretation

Application modules do not import or call Python regex. Dialogue and Critic use LLM inference for language understanding and semantic review. Allergy labels come from the model rather than a keyword/alias table. Standard JSON decoding validates model responses; standard URL encoding formats weather evidence identifiers. Typed catalog comparisons, numeric limits and database operations remain deterministic.
