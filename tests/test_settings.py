import pytest
from pydantic import ValidationError
from pydantic_settings import SettingsConfigDict

from src.settings import Settings


class IsolatedSettings(Settings):
    model_config = SettingsConfigDict(env_file=None, case_sensitive=False)

    # Мы не хотим, чтобы на наши тесты влияли переменные окружения машины,
    # поэтому игнорируем все sources, кроме `init_settings`
    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        return (init_settings,)


VALID_BASE = {
    "openai_api_key": "sk-test-key",
    "base_url": "http://localhost:11434/v1",
}


def test_valid_config():
    settings = IsolatedSettings(**VALID_BASE)
    assert settings.openai_api_key == "sk-test-key"
    assert settings.base_url == "http://localhost:11434/v1"


def test_defaults():
    settings = IsolatedSettings(**VALID_BASE)
    assert settings.default_model == "http://localhost:11434/v1"
    assert settings.max_tokens == 1000
    assert settings.log_level == "INFO"
    assert settings.debug is False
    assert settings.qdrant_host == "qdrant"
    assert settings.qdrant_port == 6333 
    

def test_missing_api_key():
    with pytest.raises(ValidationError) as exc_info:
        IsolatedSettings(base_url="http://localhost:11434/v1")
    errors = exc_info.value.errors()
    fields = [e["loc"][0] for e in errors]
    assert "openai_api_key" in fields


def test_missing_base_url():
    with pytest.raises(ValidationError) as exc_info:
        IsolatedSettings(openai_api_key="sk-test-key")
    errors = exc_info.value.errors()
    fields = [e["loc"][0] for e in errors]
    assert "base_url" in fields
    # Ошибка отсутствующего поля не должна раскрывать переданный API-ключ.
    message = str(exc_info.value)
    assert "sk-test-key" not in message
    assert "input_value" not in message
    assert "input_type" not in message


def test_invalid_max_tokens():
    with pytest.raises(ValidationError):
        IsolatedSettings(**VALID_BASE, max_tokens=0)


def test_max_tokens_upper_bound():
    with pytest.raises(ValidationError):
        IsolatedSettings(**VALID_BASE, max_tokens=99999)


def test_invalid_log_level():
    with pytest.raises(ValidationError):
        IsolatedSettings(**VALID_BASE, log_level="VERBOSE")


def test_log_level_case_insensitive():
    settings = IsolatedSettings(**VALID_BASE, log_level="debug")
    assert settings.log_level == "DEBUG"
