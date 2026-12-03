"""Load runtime settings without changing the frozen audio interfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from core import DEFAULT_BACKCHANNEL_MAX_MS
from core.interfaces import FRAME_MS, SAMPLE_RATE

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
EngineOptions = dict[str, bool | int | float]
DuplexOptions = dict[str, str | bool | int | float]
DEFAULT_DIALOGUE_OPTIONS = {
    "backend": "llama_cpp",
    "model_path": "~/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "server_bin": "/opt/venv/bin/llama-server",
    "threads": 3,
    "n_ctx": 512,
    "max_tokens": 48,
}


@dataclass(frozen=True)
class RuntimeConfig:
    engine_options: EngineOptions
    log_dir: Path
    duplex_options: DuplexOptions = field(default_factory=lambda: {
        "mode": "single",
        "ducking_gain": 0.3,
        "backchannel_max_ms": DEFAULT_BACKCHANNEL_MAX_MS,
        "kws_enabled": False,
    })
    qa_backend: str = "bm25"
    qa_polish: bool = False
    qa_threads: int = 4
    hotwords_file: Path | None = None
    dialogue_options: dict[str, str | int] = field(default_factory=DEFAULT_DIALOGUE_OPTIONS.copy)


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> RuntimeConfig:
    path = Path(path).expanduser()
    with path.open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")

    def section(name: str) -> dict:
        value = values.get(name, {})
        if not isinstance(value, dict):
            raise ValueError(f"{path}: {name} must be a mapping")
        return value

    def setting(group: str, name: str, default: bool | float | int | str):
        value = section(group).get(name, default)
        if type(value) is type(default) or type(default) is float and type(value) is int:
            return value
        raise ValueError(f"{path}: {group}.{name} must be {type(default).__name__}")

    fixed_audio = {"sample_rate": SAMPLE_RATE, "channels": 1, "dtype": "int16", "frame_ms": FRAME_MS}
    for name, expected in fixed_audio.items():
        if setting("audio", name, expected) != expected:
            raise ValueError(f"{path}: audio.{name} must match the frozen interface ({expected})")
    if setting("logging", "format", "jsonl") != "jsonl":
        raise ValueError(f"{path}: logging.format must be jsonl")

    options: EngineOptions = {
        "streaming": setting("streaming", "enabled", True),
        "barge_in": setting("barge_in", "enabled", True),
        "vad_threshold": setting("barge_in", "vad_threshold", 0.5),
        "trigger_frames": setting("barge_in", "trigger_frames", 6),
        "preroll_sec": setting("audio", "preroll_sec", 0.8),
        "qa_score_threshold": setting("qa", "score_threshold", 0.65),
        "qa_margin_threshold": setting("qa", "margin_threshold", 0.0),
        "first_chunk_split_comma": setting("streaming", "first_chunk_split_comma", True),
        "min_first_chunk_chars": setting("streaming", "min_first_chunk_chars", 4),
    }
    for name in ("vad_threshold", "qa_score_threshold", "qa_margin_threshold"):
        if not 0 <= options[name] <= 1:
            raise ValueError(f"{path}: {name} must be between 0 and 1")
    for name in ("trigger_frames", "min_first_chunk_chars"):
        if options[name] < 1:
            raise ValueError(f"{path}: {name} must be positive")
    if not 0 <= options["preroll_sec"] < float("inf"):
        raise ValueError(f"{path}: audio.preroll_sec must be finite and nonnegative")

    duplex_mode = setting("duplex", "mode", "single")
    if duplex_mode not in ("single", "multi"):
        raise ValueError(f"{path}: duplex.mode must be 'single' or 'multi'")
    ducking_gain = float(setting("duplex", "ducking_gain", 0.3))
    if not 0.0 <= ducking_gain <= 1.0:
        raise ValueError(f"{path}: duplex.ducking_gain must be between 0 and 1")
    backchannel_max_ms = int(setting("duplex", "backchannel_max_ms", DEFAULT_BACKCHANNEL_MAX_MS))
    if backchannel_max_ms < 100:
        raise ValueError(f"{path}: duplex.backchannel_max_ms must be >= 100")
    kws_enabled = bool(setting("duplex", "kws_enabled", False))

    duplex_options: DuplexOptions = {
        "mode": duplex_mode,
        "ducking_gain": ducking_gain,
        "backchannel_max_ms": backchannel_max_ms,
        "kws_enabled": kws_enabled,
    }
    backend = setting("qa", "backend", "bm25")
    if backend not in {"bm25", "bge", "hybrid"}:
        raise ValueError(f"{path}: qa.backend must be bm25, bge or hybrid")
    qa_threads = setting("qa", "threads", 4)
    if qa_threads < 1:
        raise ValueError(f"{path}: qa.threads must be positive")
    dialogue_options = {
        key: setting("dialogue", key, default) for key, default in DEFAULT_DIALOGUE_OPTIONS.items()
    }
    if dialogue_options["backend"] not in {"llama_cpp", "llama_server"}:
        raise ValueError(f"{path}: dialogue.backend must be llama_cpp or llama_server")
    if dialogue_options["threads"] < 1 or dialogue_options["max_tokens"] < 1:
        raise ValueError(f"{path}: dialogue.threads and dialogue.max_tokens must be positive")
    if dialogue_options["n_ctx"] <= dialogue_options["max_tokens"] + 64:
        raise ValueError(f"{path}: dialogue.n_ctx must exceed dialogue.max_tokens + 64")
    for key in ("model_path", "server_bin"):
        if not dialogue_options[key].strip():
            raise ValueError(f"{path}: dialogue.{key} must contain a path")
        location = Path(dialogue_options[key]).expanduser()
        dialogue_options[key] = str(path.parent.resolve() / location)
    hotwords = section("asr").get("hotwords_file")
    if hotwords is not None and not isinstance(hotwords, str):
        raise ValueError(f"{path}: asr.hotwords_file must be a path or null")
    hotwords_file = (path.parent / Path(hotwords).expanduser()).resolve() if hotwords else None
    return RuntimeConfig(options, Path(setting("logging", "dir", "logs")).expanduser(),
                         duplex_options, backend, setting("qa", "polish", False), qa_threads,
                         dialogue_options=dialogue_options, hotwords_file=hotwords_file)
