"""成员 1：语音输入侧（VAD + WeNet 基线 / sherpa-onnx 流式识别 + 阶段二附和语门控）。"""

from __future__ import annotations

__all__ = [
    "RuleBackchannelFilter",
    "SherpaStreamingASR",
    "SileroVAD",
    "SoundDeviceMic",
    "TimelineWavMic",
    "WeNetASR",
]


def __getattr__(name: str):
    if name in ("SherpaStreamingASR", "SileroVAD", "SoundDeviceMic", "TimelineWavMic"):
        from asr import sherpa_asr

        return getattr(sherpa_asr, name)
    if name == "WeNetASR":
        from asr import wenet_asr

        return wenet_asr.WeNetASR
    if name == "RuleBackchannelFilter":
        from asr import backchannel

        return backchannel.RuleBackchannelFilter
    raise AttributeError(f"module 'asr' has no attribute {name!r}")
