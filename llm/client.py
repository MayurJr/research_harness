"""
llm/client.py — Multi-provider LLM wrapper.

Supported providers:
  - anthropic   -- Claude models via Anthropic SDK
  - groq        -- Meta / Mistral models via Groq SDK
  - gemini      -- Google Gemini models via google-genai SDK
  - ollama      -- Local models via Ollama
  - huggingface -- HF Serverless Inference via huggingface_hub

IMPORTANT: This is the ONLY file that may import any LLM provider SDK.
All other modules call LLMClient.generate() (or the module-level helpers).

Provider selection order (when provider=None):
  1. Use the first provider whose API key is present in the environment.
  2. Raises EnvironmentError if no keys are configured at all.

You can also pass provider explicitly: LLMClient(provider="groq")
or use the CLI --provider flag in agent/controller.py.
"""
from __future__ import annotations

from typing import Literal

import config
from llm.tracker import tracker

Provider = Literal["anthropic", "groq", "gemini", "ollama", "huggingface"]

_PROVIDERS: list[Provider] = ["anthropic", "groq", "gemini", "ollama", "huggingface"]


# ── helpers ──────────────────────────────────────────────────────────────────

def _resolve_provider(provider: Provider | None) -> Provider:
    """
    Pick a provider name, validating that its API key exists.

    If *provider* is None, the first configured provider is used.
    Raises EnvironmentError for missing keys or unknown names.
    """
    if provider is not None:
        if provider not in _PROVIDERS:
            raise ValueError(
                f"Unknown provider {provider!r}. Choose from: {_PROVIDERS}"
            )
        
        if provider == "ollama":
            return provider
        if provider == "huggingface":
            key = config.HF_TOKEN
            if not key:
                raise EnvironmentError(
                    "Provider 'huggingface' is not configured: "
                    "HF_TOKEN is missing from the environment."
                )
            return provider
            
        key = _key_for(provider)
        if not key:
            raise EnvironmentError(
                f"Provider {provider!r} is not configured: "
                f"{_env_var_for(provider)} is missing from the environment."
            )
        return provider

    # Auto-detect
    available = config.available_providers()
    if not available:
        raise EnvironmentError(
            "No LLM provider API keys found in the environment. "
            "Set at least one of: ANTHROPIC_API_KEY, GROQ_API_KEY, GEMINI_API_KEY."
        )
    return available[0]  # type: ignore[return-value]


def _key_for(provider: Provider) -> str:
    return {
        "anthropic":   config.ANTHROPIC_API_KEY,
        "groq":        config.GROQ_API_KEY,
        "gemini":      config.GEMINI_API_KEY,
        "huggingface": config.HF_TOKEN,
    }[provider]


def _env_var_for(provider: Provider) -> str:
    return {
        "anthropic":   "ANTHROPIC_API_KEY",
        "groq":        "GROQ_API_KEY",
        "gemini":      "GEMINI_API_KEY",
        "huggingface": "HF_TOKEN",
    }[provider]


# ── provider backends ─────────────────────────────────────────────────────────

def _generate_anthropic(prompt: str, system: str, model: str, max_tokens: int) -> tuple[str, int, int]:
    import anthropic as _anthropic  # local import — keeps SDK isolated

    client = _anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    kwargs: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        kwargs["system"] = system

    message = client.messages.create(**kwargs)
    content = message.content[0].text
    return content, message.usage.input_tokens, message.usage.output_tokens


def _generate_groq(prompt: str, system: str, model: str, max_tokens: int) -> tuple[str, int, int]:
    from groq import Groq as _Groq  # local import

    client = _Groq(api_key=config.GROQ_API_KEY)
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
    )
    content = completion.choices[0].message.content
    usage = completion.usage
    return content, usage.prompt_tokens, usage.completion_tokens


def _generate_gemini(prompt: str, system: str, model: str, max_tokens: int) -> tuple[str, int, int]:
    from google import genai as _genai          # local import
    from google.genai import types as _types

    client = _genai.Client(api_key=config.GEMINI_API_KEY)

    config_kwargs: dict = {"max_output_tokens": max_tokens}
    if system:
        config_kwargs["system_instruction"] = system

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=_types.GenerateContentConfig(**config_kwargs),
    )
    usage = response.usage_metadata
    return response.text, getattr(usage, "prompt_token_count", 0), getattr(usage, "candidates_token_count", 0)


def _generate_ollama(prompt: str, system: str, model: str, max_tokens: int) -> tuple[str, int, int]:
    import ollama  # local import

    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = ollama.chat(
        model=model,
        messages=messages,
        options={"num_predict": max_tokens},
    )
    content = response['message']['content']
    p_tokens = response.get('prompt_eval_count', 0)
    c_tokens = response.get('eval_count', 0)
    return content, p_tokens, c_tokens


def _generate_huggingface(prompt: str, system: str, model: str, max_tokens: int) -> tuple[str, int, int]:
    from huggingface_hub import InferenceClient  # local import

    client = InferenceClient(api_key=config.HF_TOKEN)
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = client.chat_completion(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
    )
    content = response.choices[0].message.content
    usage = response.usage
    return content, usage.prompt_tokens, usage.completion_tokens


# ── public class ──────────────────────────────────────────────────────────────

class LLMClient:
    """
    Unified LLM client supporting Anthropic, Groq, and Google Gemini.

    Usage::

        # auto-detect first configured provider
        client = LLMClient()

        # explicit provider
        client = LLMClient(provider="groq")

        text = client.generate("Explain quantum entanglement.", system="Be concise.")
    """

    def __init__(
        self,
        provider: Provider | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.provider: Provider = _resolve_provider(provider)
        self.model: str = model or config.DEFAULT_MODELS[self.provider]
        # Respect per-provider output-token ceilings so we never exceed API limits
        provider_ceiling = config.DEFAULT_MAX_TOKENS.get(self.provider, config.LLM_MAX_TOKENS)
        requested = max_tokens or config.LLM_MAX_TOKENS
        self.max_tokens: int = min(requested, provider_ceiling)

    # ── Public API ────────────────────────────────────────────────────────

    def generate(self, prompt: str, system: str = "", category: str = "Uncategorized") -> str:
        """
        Send *prompt* to the configured LLM provider and return the text response.

        Parameters
        ----------
        prompt:
            The user-turn message.
        system:
            Optional system prompt.
        category:
            The module/step calling this, used for tracking token usage.

        Returns
        -------
        str
            Raw text content of the response.
        """
        import time
        import sys

        max_retries = 6
        for attempt in range(max_retries):
            try:
                if self.provider == "anthropic":
                    content, p, c = _generate_anthropic(prompt, system, self.model, self.max_tokens)
                elif self.provider == "groq":
                    content, p, c = _generate_groq(prompt, system, self.model, self.max_tokens)
                elif self.provider == "gemini":
                    content, p, c = _generate_gemini(prompt, system, self.model, self.max_tokens)
                elif self.provider == "ollama":
                    content, p, c = _generate_ollama(prompt, system, self.model, self.max_tokens)
                elif self.provider == "huggingface":
                    content, p, c = _generate_huggingface(prompt, system, self.model, self.max_tokens)
                else:
                    raise ValueError(f"Unsupported provider: {self.provider!r}")

                tracker.add(category, p, c)
                return content
            
            except Exception as e:
                # Do not retry if the provider itself is invalid
                if isinstance(e, ValueError) and str(e).startswith("Unsupported provider"):
                    raise e
                
                if attempt == max_retries - 1:
                    print(f"[llm] Fatal error after {max_retries} attempts: {e}", file=sys.stderr)
                    raise e
                    
                sleep_time = 2 ** (attempt + 1)
                print(f"[llm] API error ({type(e).__name__}: {e}). Retrying in {sleep_time}s...", file=sys.stderr)
                time.sleep(sleep_time)
        
        # Fallback (should never be reached due to raise e above)
        return ""

    def __repr__(self) -> str:
        return f"LLMClient(provider={self.provider!r}, model={self.model!r})"


# ── Module-level singleton ────────────────────────────────────────────────────

_default_client: LLMClient | None = None
_default_provider: Provider | None = None


def set_provider(provider: Provider) -> None:
    """
    Set the global provider for the module-level singleton.

    Call this once at startup (e.g. from the CLI) before any agent modules
    call get_client().
    """
    global _default_client, _default_provider
    _default_provider = provider
    _default_client = None  # force re-init on next get_client() call


def get_client() -> LLMClient:
    """Return the module-level singleton LLMClient (lazy init)."""
    global _default_client
    if _default_client is None:
        _default_client = LLMClient(provider=_default_provider)
    return _default_client
