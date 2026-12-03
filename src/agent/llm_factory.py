"""Configurable LLM provider factory with key validation and retry/structured-output helpers."""

from __future__ import annotations

import json
import re
import time
from typing import Type, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from src.config import PROVIDER_ENV_KEYS, Settings, get_settings

T = TypeVar("T", bound=BaseModel)


class ConfigurationError(RuntimeError):
    """Raised when required provider configuration or API key is missing/invalid."""


class LLMExecutionError(RuntimeError):
    """Raised when an LLM call fails after bounded retries."""


def build_chat_model(
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.2,
    settings: Settings | None = None,
) -> BaseChatModel:
    """Instantiate a LangChain chat model for OpenAI, Gemini, or Groq."""
    cfg = settings or get_settings()
    chosen_provider = (provider or cfg.llm_provider).strip().lower()
    if chosen_provider not in PROVIDER_ENV_KEYS:
        supported = ", ".join(sorted(PROVIDER_ENV_KEYS.keys()))
        raise ConfigurationError(
            f"Unsupported LLM provider '{chosen_provider}'. Supported providers: {supported}."
        )

    resolved_key = (api_key or "").strip() or cfg.get_api_key(chosen_provider)
    if not resolved_key:
        env_var = PROVIDER_ENV_KEYS[chosen_provider]
        raise ConfigurationError(
            f"Missing API key for '{chosen_provider}'. Set {env_var} in your .env file "
            f"or enter it in the sidebar."
        )

    chosen_model = cfg.get_model_name(chosen_provider, model)

    if chosen_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=chosen_model,
            google_api_key=resolved_key,
            temperature=temperature,
        )

    if chosen_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=chosen_model,
            api_key=resolved_key,
            temperature=temperature,
        )

    from langchain_groq import ChatGroq

    return ChatGroq(
        model=chosen_model,
        api_key=resolved_key,
        temperature=temperature,
    )


def _extract_json_block(raw_text: str) -> str:
    """Extract a JSON object from markdown code fences or raw text."""
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw_text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    first_brace = raw_text.find("{")
    last_brace = raw_text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return raw_text[first_brace : last_brace + 1]
    return raw_text


def _is_non_retryable_error(exc: Exception) -> bool:
    """Return True for permanent client/auth/model-not-found errors that shouldn't be retried."""
    msg = str(exc).upper()
    permanent_markers = (
        "404",
        "NOT_FOUND",
        "401",
        "UNAUTHENTICATED",
        "403",
        "PERMISSION_DENIED",
        "API_KEY_INVALID",
        "INVALID_API_KEY",
    )
    return any(marker in msg for marker in permanent_markers)


def invoke_structured_with_retry(
    llm: BaseChatModel,
    schema: Type[T],
    system_prompt: str,
    user_prompt: str,
    max_attempts: int = 3,
    base_delay_sec: float = 1.5,
) -> T:
    """Invoke a chat model with structured Pydantic validation and exponential backoff."""
    last_error: Exception | None = None
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]

    for attempt in range(1, max_attempts + 1):
        try:
            if hasattr(llm, "with_structured_output"):
                structured_llm = llm.with_structured_output(schema)
                result = structured_llm.invoke(messages)
                if isinstance(result, schema):
                    return result
                if isinstance(result, dict):
                    return schema.model_validate(result)

            # Fallback: plain invocation + strict JSON validation
            schema_json = json.dumps(schema.model_json_schema(), indent=2)
            fallback_messages = [
                SystemMessage(
                    content=(
                        f"{system_prompt}\n\n"
                        f"Return ONLY valid JSON conforming strictly to this JSON Schema:\n{schema_json}"
                    )
                ),
                HumanMessage(content=user_prompt),
            ]
            raw_resp = llm.invoke(fallback_messages)
            content = raw_resp.content if isinstance(raw_resp.content, str) else str(raw_resp.content)
            payload = _extract_json_block(content)
            return schema.model_validate_json(payload)
        except Exception as exc:
            last_error = exc
            if _is_non_retryable_error(exc):
                hint = ""
                upper_err = str(exc).upper()
                if "404" in upper_err or "NOT_FOUND" in upper_err:
                    hint = (
                        " Check the Model Name in the sidebar or .env "
                        "(e.g., 'gemini-3.5-flash-lite' for Gemini, 'gpt-4o-mini' for OpenAI, "
                        "or 'llama-3.3-70b-versatile' for Groq)."
                    )
                raise LLMExecutionError(
                    f"LLM call failed for schema {schema.__name__}:{hint} Details: {exc}"
                ) from exc
            if attempt < max_attempts:
                time.sleep(base_delay_sec * (2 ** (attempt - 1)))

    raise LLMExecutionError(
        f"LLM call failed after {max_attempts} attempt(s) for schema {schema.__name__}: {last_error}"
    )
