"""Build the two desktop configurations without changing explicitly named GGUFs."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .local_llm import LocalLlamaDialogue


MODELS = {"quality": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
          "light": "qwen2.5-0.5b-instruct-q4_k_m.gguf"}
SMALL_MODEL_PROMPT = "你是中文语音助手。参考前文，按用户最新的要求回答。用一两句口语，不用标题、列表或Markdown。"


def open_profile(model_path: str, profile: str, **options) -> LocalLlamaDialogue:
    """Keep the smaller model's original prompt and decoding prior."""
    from .local_llm import LocalLlamaDialogue

    if profile not in MODELS:
        raise ValueError(f"Unknown dialogue profile: {profile}")
    if profile == "light":
        options.setdefault("system_prompt", SMALL_MODEL_PROMPT)
        options.setdefault("repeat_penalty", 1.18)
    return LocalLlamaDialogue(model_path, **options)
