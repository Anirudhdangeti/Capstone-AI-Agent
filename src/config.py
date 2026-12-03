"""Application configuration, provider defaults, and safety limits."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
}

PROVIDER_ENV_KEYS: dict[str, str] = {
    "gemini": "GOOGLE_API_KEY",
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
}


def _env_int(name: str, default: str) -> int:
    return int(os.getenv(name, default).strip() or default)


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini").strip().lower())
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "").strip())
    google_api_key: str = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", "").strip())
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    max_papers: int = field(default_factory=lambda: _env_int("MAX_PAPERS", "5"))
    min_papers: int = field(default_factory=lambda: _env_int("MIN_PAPERS", "2"))
    max_file_size_mb: int = field(default_factory=lambda: _env_int("MAX_FILE_SIZE_MB", "25"))
    min_extractable_chars: int = field(default_factory=lambda: _env_int("MIN_EXTRACTABLE_CHARS", "250"))
    max_paper_chars_for_llm: int = 28000

    def get_api_key(self, provider: str | None = None) -> str:
        """Return the API key for the requested or configured provider."""
        target = (provider or self.llm_provider).strip().lower()
        mapping = {
            "gemini": self.google_api_key or os.getenv("GOOGLE_API_KEY", "").strip(),
            "openai": self.openai_api_key or os.getenv("OPENAI_API_KEY", "").strip(),
            "groq": self.groq_api_key or os.getenv("GROQ_API_KEY", "").strip(),
        }
        return mapping.get(target, "")

    def get_model_name(self, provider: str | None = None, model_override: str | None = None) -> str:
        """Resolve the model name using override, matching env setting, or provider default."""
        target = (provider or self.llm_provider).strip().lower()
        if model_override and model_override.strip():
            return model_override.strip()
        if self.llm_model and target == self.llm_provider:
            return self.llm_model
        return DEFAULT_MODELS.get(target, DEFAULT_MODELS["gemini"])


def get_settings() -> Settings:
    """Create a fresh Settings instance from the current environment."""
    return Settings()
