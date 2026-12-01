# MoodMunch

MoodMunch helps you choose a meal based on your mood, budget, dietary needs and
local weather. Use the guided picker or chat with Chef Moody, then select dishes
and confirm a simulated order. The app includes 70 dishes across 15 cuisine labels.

IIT Roorkee · Agentic AI capstone · Team 17

**Live app:** [https://mood-munch.streamlit.app/](https://mood-munch.streamlit.app/)
**GitHub repository:** [GitHub repository](https://github.com/abhishekpattanaik1/moodmunch-synapse)

## Run locally

**Prerequisites:** Python 3.11 or later, pip, and internet access for installing
dependencies or calling hosted services. Chef Moody chat requires an LLM provider
key. The guided picker can rank dishes without an LLM. Live weather requires an
OpenWeather key.

1. From the project folder, create an environment and install the dependencies.

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

   On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` for the activation step.

2. If you do not already have `.streamlit/secrets.toml`, copy the example file.

   ```bash
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml
   ```

   The guided picker uses sample weather and works without API keys. To enable
   Chef Moody chat, uncomment `OPENROUTER_API_KEY` in your copy and add your key.

   Set `LLM_MODEL` if you want to override the provider default. For live weather,
   set `WEATHER_MODE = "live"` and add `OPENWEATHER_API_KEY`. To enable Cohere as
   the fallback for chat and recommendation failures, add
   `LLM_FALLBACK_PROVIDER = "cohere"` and `COHERE_API_KEY`.

3. Start Streamlit.

   ```bash
   python -m streamlit run app.py
   ```

   Open [http://localhost:8501](http://localhost:8501). Select **Create account**
   and choose a password of at least 12 characters. In **Discover**, open
   **Chat with Chef Moody** or use the guided picker. Try “Something cooling in
   Hyderabad under ₹300.”

### Main dependencies

[requirements.txt](requirements.txt) lists the Python packages. Streamlit displays
the app, LangGraph coordinates the agents, Pydantic validates model output and
responses, and the OpenAI Python SDK connects to compatible model providers.
Python’s built-in SQLite module stores accounts and app data.

## How a request flows through the code

**Streamlit → MoodMunch service → LangGraph → Reply → Streamlit**

1. [app.py](app.py) receives a chat message or guided-picker submission and passes
   it, along with the current session, to `MoodMunch.chat()`.
2. [service.py](moodmunch/service.py) starts a turn and invokes the graph.
   **Dialogue** interprets chat with the configured model. Guided picks already
   supply structured choices. **Preference** applies updates and loads favorites
   and ratings.
3. [graph.py](moodmunch/graph.py) routes the request based on the intent.

   | Request | Route |
   | --- | --- |
   | Recommend dishes or show more | **Weather → Recommender → Critic**. Recommender ranks eligible dishes. Critic checks IDs and constraints, and can request a revision or an LLM fallback. |
   | Select, confirm or cancel an order | **Order**. Selection opens a pending basket. Confirmation rechecks diet and allergies before saving the simulated order. |
   | Ask for local weather | **Weather → Respond**. |
   | Ask a general question | **Respond** displays the answer from Dialogue. |

4. [respond.py](moodmunch/respond.py) builds the reply and dish cards. The service
   returns them to Streamlit. The session carries chat history, temporary
   preferences, shown dish IDs and the pending basket into later turns. SQLite
   keeps saved preferences, favorites, ratings, completed simulated orders and
   local traces.

## Important files

| File | What it does |
| --- | --- |
| [app.py](app.py), [ui.py](moodmunch/ui.py) | Run the Streamlit screens and render chat, the guided picker and dish cards. |
| [service.py](moodmunch/service.py), [graph.py](moodmunch/graph.py) | Start each turn and determine which agents run. |
| [agents/](moodmunch/agents/) | Contains Dialogue, Preference, Recommender, Critic and Order. Weather’s graph node calls [weather.py](moodmunch/weather.py) for live or sample conditions. |
| [filters.py](moodmunch/filters.py), [catalog.py](moodmunch/catalog.py), [dishes.json](data/dishes.json) | Load the menu, enforce constraints such as diet and allergies, and rank eligible dishes. |
| [llm.py](moodmunch/llm.py), [config.py](moodmunch/config.py), [schemas.py](moodmunch/schemas.py) | Connect to model providers, load settings, and define the structures used for preferences, sessions and replies. |
| [login.py](moodmunch/login.py), [auth.py](moodmunch/auth.py), [recovery_mail.py](moodmunch/recovery_mail.py), [db.py](moodmunch/db.py) | Handle accounts, password recovery, reset emails and SQLite storage. |
| [respond.py](moodmunch/respond.py), [monitoring.py](moodmunch/monitoring.py) | Format user-facing responses and, if enabled, send operational metrics to LangSmith. |
| [assets/dishes/](assets/dishes/) | Stores local dish photos and [photo credits](assets/dishes/CREDITS.md). |
| [tests/](tests/), [eval/](eval/) | Contains automated tests and a separate multi-turn evaluation harness. |

## Optional features and deployment

- **Feedback:** Rate a dish in the **Feedback** tab or in chat. The latest
  rating affects future picks. One- and two-star ratings exclude a dish.
  Four- and five-star ratings increase its ranking score.
- **Password recovery:** Save a recovery email at signup or under
  **Preferences → Password recovery**. You can also generate a one-time code
  there. Email delivery requires `SMTP_HOST` and `SMTP_FROM`, plus any relay
  credentials in `SMTP_USERNAME` and `SMTP_PASSWORD`. Emailed codes expire after
  15 minutes. The default port is 587 with STARTTLS. Port 465 uses implicit TLS.
- **Monitoring:** Set `LANGSMITH_TRACING = true` and `LANGSMITH_API_KEY` to enable
  LangSmith metrics. The integration sends latency, intent, outcome, pick count
  and agent names. Chat text and order details stay out of those metrics.
- **Streamlit Community Cloud:** Deploy with `app.py` as the entry point. Put the
  same top-level settings in the hosted app’s **Settings → Secrets**. Local
  `.streamlit/secrets.toml` is ignored by Git. The shared `.streamlit/config.toml`
  is for theme settings. Cloud SQLite data can be lost if the filesystem is reset.

## Run checks

Run the automated tests from the project folder.

```bash
python -m unittest discover -s tests
```

The tests use controlled model responses. For a separate evaluation using a
configured provider, run `python -m eval.run_eval`. Use
`python -m eval.run_eval --help` for scenario filters and comparison options.
Evaluation uses weather fixtures and saves results under `eval/results/`.
Command-line tools resolve settings from the environment, local secrets,
`.env` and built-in defaults, in that order.
