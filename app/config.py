"""Runtime configuration, read once from environment variables.

Design decision: every knob that can change answer quality (chunk size, overlap, top-k,
refusal distance, model) is an env var. That makes a "before/after" experiment a config
change, not a code change, and lets CI run the same image with different settings.
No secrets have defaults here; provider SDKs read their own credentials from the env.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

VALID_PROVIDERS = ("groq", "gemini", "ollama", "anthropic", "openai", "bedrock", "extractive")


@dataclass(frozen=True)
class CompatPreset:
    """A provider reached through its OpenAI-compatible endpoint (same client code, different URL)."""

    base_url: str
    key_env: str | None  # env var holding the API key; None = no key needed
    model_env: str
    default_model: str
    reasoning_effort: str | None = None


# Free options first. Design decision: all three speak the OpenAI chat-completions protocol, so
# one code path (LangChain's ChatOpenAI / the openai SDK with base_url) covers them all, and
# switching provider is an env var, not a code change.
# - groq:   hosted, free API key with no credit card; per-model rate limits (see docs/CI_SETUP.md).
# - gemini: Google AI Studio free tier, free API key with no credit card.
# - ollama: a model running on your own machine; no key, no limits, no cost.
COMPAT_PRESETS: dict[str, CompatPreset] = {
    # gpt-oss is a reasoning model; "low" keeps hidden reasoning tokens (which count against
    # the free per-minute token budget) small. Short factual answers don't need more.
    "groq": CompatPreset("https://api.groq.com/openai/v1", "GROQ_API_KEY", "GROQ_MODEL", "openai/gpt-oss-20b", "low"),
    "gemini": CompatPreset(
        "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "GEMINI_MODEL", "gemini-3.1-flash-lite"
    ),
    "ollama": CompatPreset("http://localhost:11434/v1", None, "OLLAMA_MODEL", "llama3.2:3b"),
}


def compat_base_url(provider: str) -> str:
    preset = COMPAT_PRESETS[provider]
    if provider == "ollama":
        return os.getenv("OLLAMA_BASE_URL", preset.base_url)
    return preset.base_url


def compat_api_key(provider: str) -> str:
    preset = COMPAT_PRESETS[provider]
    if preset.key_env is None:
        return "ollama"  # the OpenAI client requires a non-empty key; Ollama ignores it
    key = os.getenv(preset.key_env, "")
    if not key:
        raise RuntimeError(f"{provider} needs {preset.key_env}; get a free key and put it in .env")
    return key


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return default if raw in (None, "") else int(raw)


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return default if raw in (None, "") else float(raw)


@dataclass(frozen=True)
class Settings:
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "extractive").lower())
    # Model for the OpenAI-compatible presets (groq / gemini / ollama), from GROQ_MODEL etc.
    compat_model: str = field(
        default_factory=lambda: (
            os.getenv(COMPAT_PRESETS[p].model_env) or COMPAT_PRESETS[p].default_model
            if (p := os.getenv("LLM_PROVIDER", "extractive").lower()) in COMPAT_PRESETS
            else ""
        )
    )
    # Paid providers (optional). Small, cheap models by default: the app only has to read a few chunks and answer.
    anthropic_model: str = field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    # Bedrock model IDs vary by region and account; confirm yours in the Bedrock console.
    bedrock_model_id: str = field(default_factory=lambda: os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-haiku-5-5"))
    aws_region: str = field(default_factory=lambda: os.getenv("AWS_REGION", "us-east-1"))
    # Answers are 1-3 sentences. Free tiers count the requested max_tokens against the per-minute
    # token budget, so asking for 1024 "just in case" cuts throughput for nothing.
    max_answer_tokens: int = field(default_factory=lambda: _get_int("MAX_ANSWER_TOKENS", 512))

    chroma_dir: str = field(default_factory=lambda: os.getenv("CHROMA_DIR", "./data/chroma"))
    collection_name: str = field(default_factory=lambda: os.getenv("CHROMA_COLLECTION", "documents"))

    chunk_size: int = field(default_factory=lambda: _get_int("CHUNK_SIZE", 1000))
    chunk_overlap: int = field(default_factory=lambda: _get_int("CHUNK_OVERLAP", 100))
    top_k: int = field(default_factory=lambda: _get_int("TOP_K", 4))
    # Cosine distance in [0, 2]. If even the best chunk is farther than this, refuse
    # without calling the LLM. 2.0 disables the gate. See docs/DESIGN_DECISIONS.md.
    retrieval_max_distance: float = field(default_factory=lambda: _get_float("RETRIEVAL_MAX_DISTANCE", 0.75))

    max_upload_mb: int = field(default_factory=lambda: _get_int("MAX_UPLOAD_MB", 20))

    def __post_init__(self) -> None:
        if self.llm_provider not in VALID_PROVIDERS:
            raise ValueError(f"LLM_PROVIDER must be one of {VALID_PROVIDERS}, got {self.llm_provider!r}")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.top_k < 1:
            raise ValueError("TOP_K must be at least 1")

    def public_dict(self) -> dict:
        """Config that is safe to log and to stamp into eval reports (no secrets live here)."""
        return {
            "llm_provider": self.llm_provider,
            "model": self.model_name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "top_k": self.top_k,
            "retrieval_max_distance": self.retrieval_max_distance,
        }

    @property
    def model_name(self) -> str:
        if self.llm_provider in COMPAT_PRESETS:
            return self.compat_model
        return {
            "anthropic": self.anthropic_model,
            "openai": self.openai_model,
            "bedrock": self.bedrock_model_id,
            "extractive": "extractive-baseline",
        }[self.llm_provider]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
