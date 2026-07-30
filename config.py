"""
config.py — Central configuration for Research Harness.
All tunables live here; import from anywhere.
"""
from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
GROQ_API_KEY: str      = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY: str    = os.getenv("GEMINI_API_KEY", "")
HF_TOKEN: str          = os.getenv("HF_TOKEN", "")
TAVILY_API_KEY: str    = os.getenv("TAVILY_API_KEY", "")

# ── Default models per provider ───────────────────────────────────────────────
# NOTE: Use full chat/instruction models here.
# Groq hosts many models — pick a large chat model, NOT classifiers like
# "llama-prompt-guard-*" which have tiny context windows (<=512 tokens).
DEFAULT_MODELS: dict[str, str] = {
    "anthropic":   os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
    "groq":        os.getenv("GROQ_MODEL",      "groq/compound"),
    "gemini":      os.getenv("GEMINI_MODEL",     "gemini-2.0-flash"),
    "ollama":      os.getenv("OLLAMA_MODEL",     "qwen2.5:3b"),
    "huggingface": os.getenv("HF_MODEL",         "Qwen/Qwen2.5-3B-Instruct:featherless-ai"),
}

# ── Per-provider max output tokens ────────────────────────────────────────────
# These are safe upper bounds — actual API limits vary by model.
# The LLMClient picks min(LLM_MAX_TOKENS, DEFAULT_MAX_TOKENS[provider]).
DEFAULT_MAX_TOKENS: dict[str, int] = {
    "anthropic":   8192,   # claude-sonnet supports up to 8192 output tokens
    "groq":        8192,   # llama-3.3-70b-versatile supports up to 32k ctx / 8k out
    "gemini":      8192,   # gemini-2.0-flash supports large outputs
    "ollama":      4096,   # typical local LLM context limit
    "huggingface": 4096,   # HF Serverless Inference default
}

# Legacy single-var kept for backward compat; points at the anthropic model
LLM_MODEL: str = DEFAULT_MODELS["anthropic"]

LLM_MAX_TOKENS: int = int(os.getenv("MAX_TOKENS", "4096"))

# ── Tavily Search ─────────────────────────────────────────────────────────────
# (key already set above)

# ── Extraction ───────────────────────────────────────────────────────────────
# Default chunk size — ~1500 tokens at ~4 chars/token.
CHUNK_SIZE_CHARS: int = 6_000

# Per-provider overrides: smaller chunks avoid HTTP 413 on APIs with tight
# request-body limits (e.g. Groq's compound/smaller models).
CHUNK_SIZE_BY_PROVIDER: dict[str, int] = {
    "anthropic":   6_000,
    "groq":        2_500,   # Groq caps total request body; stay well under 413
    "gemini":      6_000,
    "ollama":      4_000,   # can be tuned depending on your machine's VRAM
    "huggingface": 4_000,   # HF Serverless Inference context budget
}

DEDUP_SIMILARITY_THRESHOLD: float = 0.85  # SequenceMatcher ratio

# ── Verification ─────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.45"))
CONFIDENCE_BY_SOURCES: dict[int, float] = {
    1: 0.50,   # single-source: borderline — passes default threshold
    2: 0.75,
}
CONFIDENCE_MULTI: float = 0.95         # 3+ agreeing sources

# Embedding model for semantic claim comparison (verifier)
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
SEMANTIC_SIMILARITY_THRESHOLD: float = float(
    os.getenv("SEMANTIC_SIMILARITY_THRESHOLD", "0.65")
)

# ── Cache / Storage ───────────────────────────────────────────────────────────
SQLITE_DB_PATH: str = os.getenv("SQLITE_DB_PATH", "research_cache.db")
CACHE_TTL_SECONDS: int = int(os.getenv("CACHE_TTL_SECONDS", "86400"))
CACHE_SIMILARITY_THRESHOLD: float = 0.90

# ── Report Output ─────────────────────────────────────────────────────────────
REPORT_OUTPUT_DIR: str = os.getenv("REPORT_OUTPUT_DIR", "reports")

# ── LangGraph ────────────────────────────────────────────────────────────────
MAX_RETRIES: int = 3

# ── Cost per 1K tokens (USD) ─────────────────────────────────────────────────
# Used for cost estimation in token usage logs.
COST_PER_1K_TOKENS: dict[str, dict[str, float]] = {
    "anthropic":   {"prompt": 0.003,   "completion": 0.015},    # claude-sonnet-4
    "groq":        {"prompt": 0.00059, "completion": 0.00079},  # llama-3.3-70b
    "gemini":      {"prompt": 0.0,     "completion": 0.0},      # gemini-2.0-flash free tier
    "ollama":      {"prompt": 0.0,     "completion": 0.0},      # local
    "huggingface": {"prompt": 0.0,     "completion": 0.0},      # free serverless tier
}


def available_providers() -> list[str]:
    """Return provider names whose API keys are present in the environment."""
    providers = []
    if ANTHROPIC_API_KEY:
        providers.append("anthropic")
    if GROQ_API_KEY:
        providers.append("groq")
    if GEMINI_API_KEY:
        providers.append("gemini")
    if HF_TOKEN:
        providers.append("huggingface")
    
    # Local providers don't require API keys
    providers.append("ollama")
    
    return providers
