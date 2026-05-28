"""
LLM utilities for EbloaSci.

Backends:
- openai: OpenAI-compatible API using OPENAI_API_KEY
- deepseek: DeepSeek OpenAI-compatible API using DEEPSEEK_API_KEY
- local: local Hugging Face causal LM using EBLOASCI_LOCAL_MODEL_PATH
"""

from __future__ import annotations

import logging
import os
import re
import sys
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)
_LOCAL_LLM_CACHE: dict[str, Any] = {}


def normalize_backend(explicit_backend: str | None = None) -> str:
    backend = (explicit_backend or os.getenv("EBLOASCI_LLM_BACKEND") or "").strip().lower()
    if backend:
        return backend
    if os.getenv("DEEPSEEK_API_KEY"):
        return "deepseek"
    return "openai"


def ensure_extra_site_packages() -> None:
    extra_paths = os.getenv("EBLOASCI_EXTRA_SITE_PACKAGES", "").strip()
    if not extra_paths:
        return
    for raw_path in extra_paths.split(os.pathsep):
        candidate = raw_path.strip()
        if candidate and candidate not in sys.path:
            sys.path.append(candidate)


@dataclass
class SimpleResponse:
    content: str


class LocalChatLLM:
    def __init__(
        self,
        model_path: str,
        temperature: float = 0.1,
        max_new_tokens: int = 1024,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        **_: Any,
    ) -> None:
        ensure_extra_site_packages()
        if not model_path:
            raise ValueError("Local backend requires EBLOASCI_LOCAL_MODEL_PATH")

        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.tokenizer = self._load_tokenizer(AutoTokenizer, model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            device_map=device_map,
            torch_dtype=torch_dtype,
        )

    def _load_tokenizer(self, auto_tokenizer_cls: Any, model_path: str) -> Any:
        attempts = [
            {"trust_remote_code": True, "use_fast": False},
            {"trust_remote_code": True},
        ]
        last_error: Exception | None = None
        for kwargs in attempts:
            try:
                return auto_tokenizer_cls.from_pretrained(model_path, **kwargs)
            except Exception as exc:
                last_error = exc

        transformers_path = None
        try:
            import transformers

            transformers_path = getattr(transformers, "__file__", None)
        except Exception:
            pass

        raise RuntimeError(
            f"Failed to load tokenizer from {model_path}. Imported transformers path: {transformers_path}. "
            "For Qwen models, use a transformers version that supports the tokenizer and avoid older "
            "site-packages paths shadowing the active qwen environment."
        ) from last_error

    def _messages_to_prompt(self, messages: list[Any]) -> str:
        chat_messages: list[dict[str, str]] = []
        for message in messages:
            role = getattr(message, "type", None) or message.__class__.__name__.replace("Message", "").lower()
            if role in {"human", "user"}:
                chat_role = "user"
            elif role in {"ai", "assistant"}:
                chat_role = "assistant"
            elif role == "system":
                chat_role = "system"
            else:
                chat_role = "user"
            chat_messages.append({"role": chat_role, "content": getattr(message, "content", str(message))})

        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    chat_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(
                    chat_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass

        prompt_parts: list[str] = []
        for message in messages:
            role = getattr(message, "type", None) or message.__class__.__name__.replace("Message", "").lower()
            content = getattr(message, "content", str(message))
            prompt_parts.append(f"{role.upper()}:\n{content}")
        return "\n\n".join(prompt_parts) + "\n\nASSISTANT:\n"

    def _clean_output(self, text: str) -> str:
        """Remove visible chain-of-thought and keep the final answer."""
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
        cleaned = re.sub(r"(?im)^\s*\.(MODEL|NO)\s*$", "", cleaned).strip()
        cleaned = re.sub(r"(?i)^\s*\.?(MODEL|NO)\s+", "", cleaned).strip()
        if cleaned:
            return cleaned

        # Some Qwen builds emit an opening <think> without a closing tag. If the
        # requested final JSON appears after the reasoning, keep the JSON block.
        json_match = re.search(r"\{[\s\S]*\}\s*$", text)
        if json_match:
            return json_match.group(0).strip()

        return text.replace("<think>", "").replace("</think>", "").strip()

    def invoke(self, messages: list[Any]) -> SimpleResponse:
        import torch

        prompt = self._messages_to_prompt(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        generation_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "temperature": self.temperature if self.temperature > 0 else None,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        generation_kwargs = {k: v for k, v in generation_kwargs.items() if v is not None}

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **generation_kwargs)

        generated = outputs[0][inputs["input_ids"].shape[1] :]
        raw_text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return SimpleResponse(content=self._clean_output(raw_text))


def create_chat_llm(
    model: str | None = None,
    temperature: float = 0.1,
    max_tokens: int | None = None,
    backend: str | None = None,
    **kwargs: Any,
) -> Any:
    resolved_backend = normalize_backend(backend)

    if resolved_backend == "local":
        model_path = os.getenv("EBLOASCI_LOCAL_MODEL_PATH", "")
        cache_key = f"local::{model_path}"
        if cache_key not in _LOCAL_LLM_CACHE:
            _LOCAL_LLM_CACHE[cache_key] = LocalChatLLM(
                model_path=model_path,
                temperature=temperature,
                max_new_tokens=max_tokens or int(os.getenv("EBLOASCI_LLM_MAX_TOKENS", "1024")),
                **kwargs,
            )
        llm = _LOCAL_LLM_CACHE[cache_key]
        llm.temperature = temperature
        llm.max_new_tokens = max_tokens or int(os.getenv("EBLOASCI_LLM_MAX_TOKENS", str(llm.max_new_tokens)))
        return llm

    from langchain_openai import ChatOpenAI

    if resolved_backend == "deepseek":
        api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
        api_base = os.getenv("DEEPSEEK_API_BASE") or os.getenv("OPENAI_API_BASE") or "https://api.deepseek.com/v1"
        resolved_model = model or os.getenv("EBLOASCI_LLM_MODEL") or "deepseek-chat"
        return ChatOpenAI(
            model=resolved_model,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
            base_url=api_base,
            **kwargs,
        )

    api_key = os.getenv("OPENAI_API_KEY")
    api_base = os.getenv("OPENAI_API_BASE")
    resolved_model = model or os.getenv("EBLOASCI_LLM_MODEL") or "gpt-4o"
    llm_kwargs: dict[str, Any] = {"model": resolved_model, "temperature": temperature}
    if max_tokens is not None:
        llm_kwargs["max_tokens"] = max_tokens
    if api_key:
        llm_kwargs["api_key"] = api_key
    if api_base:
        llm_kwargs["base_url"] = api_base
    llm_kwargs.update(kwargs)
    return ChatOpenAI(**llm_kwargs)


def describe_active_llm_backend(model: str | None = None) -> dict[str, Any]:
    return {
        "backend": normalize_backend(),
        "model": model or os.getenv("EBLOASCI_LLM_MODEL"),
        "local_model_path": os.getenv("EBLOASCI_LOCAL_MODEL_PATH"),
        "extra_site_packages": os.getenv("EBLOASCI_EXTRA_SITE_PACKAGES"),
    }
