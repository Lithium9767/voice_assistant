"""Load runtime settings without changing the frozen audio interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from core.interfaces import FRAME_MS, SAMPLE_RATE

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
EngineOptions = dict[str, bool | int | float]


@dataclass(frozen=True)
class RuntimeConfig:
    engine_options: EngineOptions
    log_dir: Path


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

    return RuntimeConfig(options, Path(setting("logging", "dir", "logs")).expanduser())
