"""Application settings, loaded once from environment / .env.

Every tunable lives here. Nothing else reads os.environ directly.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProviderName = Literal["none", "groq", "openai", "anthropic", "ollama"]
EgressMode = Literal["off", "redacted", "stats"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="MMX_", extra="ignore")

    # --- app ---
    app_name: str = "MMX Agents"
    environment: Literal["dev", "demo", "prod"] = "dev"
    data_dir: Path = Path("data")
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    log_level: str = "INFO"

    # --- LLM ---
    llm_provider: LLMProviderName = "none"
    llm_model: str = ""  # empty = provider default
    llm_fallback_provider: LLMProviderName = "none"
    llm_fallback_model: str = ""
    llm_egress: EgressMode = "redacted"
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    llm_breaker_threshold: int = 3
    llm_replay_cache: bool = False  # off by default: agents run live
    llm_verify_ssl: bool = True
    llm_ca_bundle: str = ""  # path to corporate CA bundle, preferred over disabling SSL
    llm_temperature: float = 0.0

    groq_api_key: str = Field(default="", repr=False)
    openai_api_key: str = Field(default="", repr=False)
    anthropic_api_key: str = Field(default="", repr=False)
    ollama_base_url: str = ""  # e.g. http://localhost:11434 when Ollama is running

    # --- security ---
    secret_key: str = Field(default="", repr=False)  # empty = generated once into data/.secret
    default_user: str = "analyst"

    # --- model fitting ---
    fit_timeout_quick_s: int = 2700
    fit_timeout_full_s: int = 10800
    fit_stall_s: int = 900  # no new posterior draws for this long while the process is alive -> flagged as stalled

    # --- agents ---
    agent_max_iterations: int = 3
    agent_max_llm_calls: int = 12
    approval_ttl_minutes: int = 30

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "llm_cache"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.runs_dir.mkdir(parents=True, exist_ok=True)
    s.cache_dir.mkdir(parents=True, exist_ok=True)
    return s
