"""Configuration loading with fake keys only; no network calls."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from moodmunch.config import get_settings


class TestSecretSettings(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.root_patch = patch("moodmunch.config.ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.env_patch = patch.dict(os.environ, {}, clear=True)
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

    def test_local_development_secrets(self):
        (self.root / ".streamlit").mkdir()
        (self.root / ".streamlit" / "secrets.toml").write_text(
            'LLM_PROVIDER = "openai"\nOPENAI_API_KEY = "fake-local"\n'
            'OPENWEATHER_API_KEY = "fake-weather"\nMAX_REVISIONS = 3\n')
        settings = get_settings()
        self.assertEqual(settings.llm_provider, "openai")
        self.assertEqual(settings.llm_api_key, "fake-local")
        self.assertEqual(settings.openweather_api_key, "fake-weather")
        self.assertEqual(settings.max_revisions, 3)
        self.assertNotIn("OPENAI_API_KEY", os.environ)

    def test_cloud_secrets_override_dotenv(self):
        (self.root / ".env").write_text('LLM_PROVIDER=groq\nOPENAI_API_KEY=fake-dotenv\n')
        settings = get_settings({"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "fake-cloud",
                                 "OPENWEATHER_API_KEY": "fake-cloud-weather", "nested": {"key": "unused"}})
        self.assertEqual(settings.llm_provider, "openai")
        self.assertEqual(settings.llm_api_key, "fake-cloud")
        self.assertEqual(settings.openweather_api_key, "fake-cloud-weather")

    def test_cli_environment_overrides_local_secrets(self):
        (self.root / ".streamlit").mkdir()
        (self.root / ".streamlit" / "secrets.toml").write_text(
            'LLM_PROVIDER = "openai"\nWEATHER_MODE = "live"\n')
        with patch.dict(os.environ, {"LLM_PROVIDER": "groq", "WEATHER_MODE": "fixture"}):
            settings = get_settings()
        self.assertEqual(settings.llm_provider, "groq")
        self.assertEqual(settings.weather_mode, "fixture")

    def test_cloud_weather_key_ignores_environment(self):
        for env_key in ("", "   ", " fake-env-weather "):
            with self.subTest(env_key=env_key):
                with patch.dict(os.environ, {"OPENWEATHER_API_KEY": env_key}):
                    settings = get_settings({"OPENWEATHER_API_KEY": " fake-cloud-weather "})
                self.assertEqual(settings.openweather_api_key, "fake-cloud-weather")

    def test_streamlit_uses_only_its_secrets(self):
        environment = {"LLM_PROVIDER": "groq", "WEATHER_MODE": "fixture",
                       "LLM_API_KEY": "env-primary", "COHERE_API_KEY": "env-fallback",
                       "LANGSMITH_API_KEY": "env-tracing", "SMTP_PASSWORD": "env-smtp"}
        (self.root / ".env").write_text("OPENWEATHER_API_KEY=dotenv-weather\n")
        with patch.dict(os.environ, environment):
            settings = get_settings({"OPENROUTER_API_KEY": "cloud-primary",
                                     "COHERE_API_KEY": "cloud-fallback",
                                     "LANGSMITH_API_KEY": "cloud-tracing",
                                     "SMTP_PASSWORD": "cloud-smtp"})
            empty = get_settings({})
        self.assertEqual(settings.llm_provider, "openrouter")
        self.assertEqual(settings.weather_mode, "live")
        self.assertEqual(settings.llm_api_key, "cloud-primary")
        self.assertEqual(settings.cohere_api_key, "cloud-fallback")
        self.assertEqual(settings.langsmith_api_key, "cloud-tracing")
        self.assertEqual(settings.smtp_password, "cloud-smtp")
        self.assertIsNone(settings.openweather_api_key)
        self.assertIsNone(empty.llm_api_key)
        self.assertIsNone(empty.cohere_api_key)

    def test_missing_secrets_uses_defaults(self):
        settings = get_settings()
        self.assertEqual(settings.llm_provider, "openrouter")
        self.assertIsNone(settings.llm_api_key)

    def test_invalid_local_secrets_are_not_silently_ignored(self):
        import tomllib
        (self.root / ".streamlit").mkdir()
        (self.root / ".streamlit" / "secrets.toml").write_text('KEY = "first"\nKEY = "duplicate"\n')
        with self.assertRaises(tomllib.TOMLDecodeError):
            get_settings()
