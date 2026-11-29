"""Regression checks for recommendations being visible in the conversation."""
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

_TIMEOUT = 30  # seconds – generous enough for cold imports on Windows


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit is not installed")
class TestChatRecommendations(unittest.TestCase):
    def test_guided_and_free_text_recommendations_are_visible(self):
        from streamlit.testing.v1 import AppTest
        from unittest.mock import Mock
        from moodmunch.llm import LLMError
        llm = Mock(enabled=True)
        def response(system, user, **kwargs):
            if "independent Critic" in system:
                return {"issues": []}
            if "SHORTLIST:" in user:
                return {"picks": []}
            return {"intent": "recommend", "updates": [
                {"field": "diet", "op": "set", "value": "vegan"},
                {"field": "budget", "op": "set", "value": 200}]}
        llm.complete_json.side_effect = response
        with patch("moodmunch.service.get_llm", return_value=llm):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
            app.secrets["LLM_PROVIDER"] = "openrouter"
            app.secrets["LLM_FALLBACK_PROVIDER"] = "none"
            app.secrets["DB_PATH"] = ":memory:"
            app.secrets["WEATHER_MODE"] = "fixture"
            app.secrets["OPENWEATHER_API_KEY"] = "fake-weather-key"
            app.run(timeout=_TIMEOUT)
            self.assertFalse(app.exception)
            self.assertFalse(any(b.key == 'moody_launcher' for b in app.button))
            app.text_input(key='signup_username').set_value('chat-user')
            app.text_input(key='signup_password').set_value('a long secret password')
            app.text_input(key='signup_confirm').set_value('a long secret password')
            next(b for b in app.button if b.label == 'Create account').click().run(timeout=_TIMEOUT)
            app.button(key="moody_launcher").click().run(timeout=_TIMEOUT)
            app.selectbox(key="meal_city").select("Hyderabad")
            app.selectbox(key="meal_mood").select("Cool me down")
            llm.complete_json.side_effect = LLMError("provider unavailable")
            import streamlit as st
            with patch.object(st, "form_submit_button", wraps=st.form_submit_button) as submit_button:
                next(b for b in app.button if b.label == "Find my meal").click().run(timeout=_TIMEOUT)
            self.assertTrue(any(call.args == ("Find my meal",) and call.kwargs.get("disabled")
                                for call in submit_button.call_args_list))
            self._assert_visible_recommendations(app)
            ctx = app.session_state.session.ctx
            self.assertEqual((ctx.city, ctx.diet, ctx.cuisines, ctx.budget, ctx.needs),
                             ("Hyderabad", None, [], 300, ["cold_served"]))
            self.assertTrue(all(card["price"] <= 300 for card in app.session_state.messages[-1]["cards"]))
            llm.complete_json.assert_not_called()
            original_ids = list(app.session_state.session.last_shown)
            app.button(key="nav-1").click().run(timeout=_TIMEOUT)
            self.assertFalse(any(b.key == "menu-butter_chicken" for b in app.button))
            self.assertTrue(any("Hidden by your current filters · budget limit" in caption.value
                                for caption in app.caption))
            app.checkbox(key="menu-show-hidden").check().run()
            self.assertTrue(app.button(key="menu-butter_chicken").disabled)
            self.assertTrue(app.button(key="menu-add-butter_chicken").disabled)
            self.assertTrue(any("₹360, above the ₹300 budget" in warning.value for warning in app.warning))
            app.checkbox(key="menu-show-hidden").uncheck().run()
            self.assertFalse(any(b.key == "menu-butter_chicken" for b in app.button))
            additions = [b.key for b in app.button if b.key and b.key.startswith("menu-add-") and not b.disabled][:2]
            self.assertEqual(len(additions), 2)
            call_count = llm.complete_json.call_count
            dish_id = additions[0].removeprefix("menu-add-")
            heart = f"menu-favorite-{dish_id}"
            self.assertEqual(app.button(key=heart).label, "♡")
            app.button(key=heart).click().run()
            self.assertEqual(app.button(key=heart).label, "♥")
            app.button(key="nav-2").click().run()
            self.assertEqual(app.button(key=f"rm{dish_id}").label, "Remove")
            app.button(key="nav-1").click().run()
            app.button(key=heart).click().run()
            self.assertEqual(app.button(key=heart).label, "♡")
            for key in additions:
                app.button(key=key).click().run(timeout=_TIMEOUT)
                self.assertTrue(app.button(key=key).disabled)
            self.assertEqual(llm.complete_json.call_count, call_count)
            expected_ids = original_ids + [key.removeprefix("menu-add-") for key in additions]
            self.assertEqual(app.session_state.session.last_shown, expected_ids)
            self.assertIsNone(app.session_state.session.pending_order)
            app.button(key="menu-view-picks").click().run(timeout=_TIMEOUT)
            self._assert_visible_recommendations(app)
            self.assertEqual([c["id"] for c in app.session_state.messages[-1]["cards"]], expected_ids)
            llm.complete_json.side_effect = response
            next(b for b in app.button if b.label == 'Log out').click().run(timeout=_TIMEOUT)
            self.assertFalse(app.exception)
            self.assertFalse(any(b.key == 'moody_launcher' for b in app.button))
            self.assertNotIn('session', app.session_state)
            app.text_input(key='login_username').set_value('chat-user')
            app.text_input(key='login_password').set_value('a long secret password')
            next(b for b in app.button if b.label == 'Log in').click().run(timeout=_TIMEOUT)
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state.messages, [])
            app.button(key="moody_launcher").click().run(timeout=_TIMEOUT)
            app.text_input(key="moody_message").set_value("Suggest a vegan meal under 200")
            next(b for b in app.button if b.label == "Send message").click().run(timeout=_TIMEOUT)
            self._assert_visible_recommendations(app)
            app.button(key="nav-7").click().run()
            self.assertFalse(app.exception)
            about = "\n".join(element.value for element in app.markdown)
            for name in ("Abhishek Patnaik", "Rupesh Kumar", "Sushree Dash"):
                self.assertIn(name, about)
            captions = "\n".join(element.value for element in app.caption)
            self.assertIn("OpenWeather key: configured", captions)
            self.assertNotIn("fake-weather-key", captions)

    def _assert_visible_recommendations(self, app):
        self.assertFalse(app.exception)
        message = app.session_state.messages[-1]
        self.assertTrue(message["cards"])
        reply = app.chat_message[-1].markdown[0].value
        for card in message["cards"]:
            self.assertIn(card["name"], reply)
            self.assertIn(str(card["price"]), reply)
        self.assertFalse(any("trace" in e.label.lower() for e in app.expander))
