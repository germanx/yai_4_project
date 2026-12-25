from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        hide_input_in_errors=True,
        extra="ignore",
    )

    openai_api_key: str
    base_url: str  = "http://host.docker.internal:11434/v1"
    default_model: str =  "qwen2.5:7b"
    max_tokens: int = 1000
    log_level: str = "INFO"
    debug: bool = False

    booking_service_url: str = "http://booking-service:8671"
    
    batch_size: int = 8
    batch_window_ms: int = 200 
    
    max_concurrent_requests: int = 2 
    chat_rate_limit: str = "100/minute" 
    rate_limit_retry_after: int = 60 

    @field_validator("max_tokens")
    @classmethod
    def validate_max_tokens(cls, v: int) -> int:
        if v < 1 or v > 32000:
            raise ValueError("max_tokens должен быть от 1 до 32000")
        return v

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level должен быть одним из: {allowed}")
        return upper


@lru_cache
def get_settings() -> Settings:
    return Settings()
