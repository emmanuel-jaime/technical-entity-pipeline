"""Configuración adaptada del AsyncLLMManager de la pre-entrega 1."""
import os
from typing import Literal

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError


class ConfigurationError(ValueError):
    """Configuración local inválida; no se reintenta."""


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    provider: Literal["openai", "anthropic"]
    model: str = Field(min_length=1, pattern=r"\S")
    temperature: float = Field(default=1.0, ge=0, le=2)
    max_tokens: int = Field(default=1024, gt=0, strict=True)
    timeout: float = Field(default=30, gt=0)
    api_key: SecretStr


def get_config() -> ModelConfig:
    load_dotenv()
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if provider not in {"openai", "anthropic"}:
        raise ConfigurationError("LLM_PROVIDER debe ser openai o anthropic.")
    prefix = provider.upper()
    key = os.getenv(prefix + "_API_KEY", "").strip()
    if not key or key.startswith("your_"):
        raise ConfigurationError("Falta " + prefix + "_API_KEY.")
    try:
        config = ModelConfig(
            provider=provider,
            model=os.getenv(prefix + "_MODEL", "").strip(),
            temperature=float(os.getenv("LLM_TEMPERATURE", "1.0")),
            max_tokens=int(os.getenv("LLM_MAX_TOKENS", "1024")),
            timeout=float(os.getenv("LLM_TIMEOUT", "30")),
            api_key=key,
        )
    except (ValueError, ValidationError):
        raise ConfigurationError(
            "Revisá modelo, temperatura, max_tokens y timeout."
        ) from None
    if config.provider == "anthropic" and config.temperature != 1.0:
        raise ConfigurationError(
            "Para Anthropic, mantené LLM_TEMPERATURE=1.0 (valor por defecto)."
        )
    return config


def create_model(config: ModelConfig | None = None) -> BaseChatModel:
    config = config if config is not None else get_config()
    # El pipeline controla los reintentos por salida inválida; evitamos
    # que los SDK multipliquen silenciosamente el número de solicitudes.
    kwargs = {
        "model": config.model,
        "api_key": config.api_key.get_secret_value(),
        "max_tokens": config.max_tokens,
        "timeout": config.timeout,
        "max_retries": 0,
    }
    if config.provider == "openai":
        from langchain_openai import ChatOpenAI

        if config.temperature != 1.0:
            kwargs["temperature"] = config.temperature
        return ChatOpenAI(**kwargs)

    from langchain_anthropic import ChatAnthropic

    if config.temperature != 1.0:
        raise ConfigurationError("Anthropic requiere la temperatura por defecto.")
    return ChatAnthropic(**kwargs)
