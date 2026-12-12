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

VALID_PROVIDERS = ("anthropic", "openai", "bedrock", "extractive")


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return default if raw in (None, "") else int(raw)


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return default if raw in (None, "") else float(raw)


@dataclass(frozen=True)
class Settings:
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "extractive").lower())
    # Small, cheap models by default: the app only has to read a few chunks and answer.
    anthropic_model: str = field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    # Bedrock model IDs vary by region and account; confirm yours in the Bedrock console.
    bedrock_model_id: str = field(default_factory=lambda: os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-haiku-5-5"))
    aws_region: str = field(default_factory=lambda: os.getenv("AWS_REGION", "us-east-1"))
    max_answer_tokens: int = field(default_factory=lambda: _get_int("MAX_ANSWER_TOKENS", 1024))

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
        return {
            "anthropic": self.anthropic_model,
            "openai": self.openai_model,
            "bedrock": self.bedrock_model_id,
            "extractive": "extractive-baseline",
        }[self.llm_provider]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
