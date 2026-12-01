"""Application configuration loaded strictly from environment variables."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Predictify API service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="Predictify ML Prediction API")
    app_env: str = Field(default="development")
    model_path: str = Field(default="models/model_v1.joblib")
    api_key: str | None = Field(default=None)
    log_level: str = Field(default="INFO")
    max_batch_size: int = Field(default=500, ge=1, le=5000)


def get_settings() -> Settings:
    """Return current environment-backed settings."""
    return Settings()
