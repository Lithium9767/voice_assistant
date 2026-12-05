"""成员 4：语音唤醒（`qa/kws.py`，sherpa-onnx `KeywordSpotter` 封装）。

设计要点（与 `core/interfaces.py` 的帧约定保持一致）：
- 输入是 16 kHz 单声道 int16 的 20 ms 帧，与 VAD / ASR 共用同一条采集流；
- `feed()` 返回命中的唤醒词字符串，未命中返回 None；
- 未安装 sherpa-onnx 或模型文件缺失时，构造期给出**明确的可执行提示**，不影响其它模块。

模型（官方预训练，中文）：
    sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01
    ├── encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx
    ├── decoder-epoch-12-avg-2-chunk-16-left-64.onnx
    ├── joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx
    ├── tokens.txt
    └── keywords.txt        ← 由 `qa/make_keywords.py` 生成

用法：
    kws = WakeWordSpotter(model_dir="~/models/kws", keywords_file="~/models/kws/keywords.txt")
    for frame in mic_frames():
        word = kws.feed(frame)
        if word:
            print("唤醒：", word)
"""

from __future__ import annotations

from pathlib import Path
from typing import Collection, List, Optional

import numpy as np

from core.interfaces import FRAME_SAMPLES, SAMPLE_RATE, WakeWordDetector

DEFAULT_KEYWORDS = ("你好小派", "小派小派")


def _glob_one(model_dir: Path, pattern: str) -> Optional[Path]:
    hits = sorted(model_dir.glob(pattern))
    return hits[0] if hits else None


def resolve_model_files(model_dir: str | Path) -> dict:
    """在模型目录里定位 transducer 三件套与 tokens.txt，找不到就抛带指引的异常。"""
    d = Path(model_dir).expanduser()
    if not d.is_dir():
        raise FileNotFoundError(f"KWS 模型目录不存在：{d}")
    files = {
        "encoder": _glob_one(d, "*encoder*.onnx"),
        "decoder": _glob_one(d, "*decoder*.onnx"),
        "joiner": _glob_one(d, "*joiner*.onnx"),
        "tokens": d / "tokens.txt",
    }
    missing = [k for k, v in files.items() if not v or not Path(v).is_file()]
    if missing:
        raise FileNotFoundError(
            f"KWS 模型目录 {d} 缺少 {missing}；请下载 sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01 并解压到该目录"
        )
    return {k: str(v) for k, v in files.items()}


class WakeWordSpotter(WakeWordDetector):
    """流式关键词唤醒：逐帧喂入，命中即返回唤醒词。"""

    def __init__(
        self,
        model_dir: str | Path,
        keywords_file: str | Path | None = None,
        keywords: Optional[List[str]] = None,
        boost: float = 2.0,
        threshold: float = 0.35,
        threads: int = 2,
        accepted_words: Collection[str] | None = None,
    ):
        try:
            import sherpa_onnx
        except ImportError as exc:  # pragma: no cover - 环境依赖
            raise ImportError(
                "语音唤醒需要 sherpa-onnx：pip install sherpa-onnx（与成员 1/2 同一份依赖）"
            ) from exc

        self._sherpa = sherpa_onnx
        self.accepted_words = None if accepted_words is None else frozenset(accepted_words)
        self.model_dir = Path(model_dir).expanduser()
        files = resolve_model_files(self.model_dir)

        if keywords_file is None:
            keywords_file = self.model_dir / "keywords.txt"
        keywords_file = Path(keywords_file).expanduser()
        if not keywords_file.is_file():
            raise FileNotFoundError(
                f"缺少 keywords 文件：{keywords_file}；先运行 "
                f"python qa/make_keywords.py --tokens {files['tokens']} --words {' '.join(keywords or DEFAULT_KEYWORDS)} "
                f"--out {keywords_file}"
            )

        self.spotter = sherpa_onnx.KeywordSpotter(
            tokens=files["tokens"],
            encoder=files["encoder"],
            decoder=files["decoder"],
            joiner=files["joiner"],
            num_threads=max(1, int(threads)),
            max_active_paths=4,
            keywords_file=str(keywords_file),
            keywords_score=float(boost),
            keywords_threshold=float(threshold),
            provider="cpu",
        )
        self.stream = self.spotter.create_stream()
        self._pending = np.zeros(0, dtype=np.float32)

    def feed(self, frame: np.ndarray) -> Optional[str]:
        """喂入一帧 20 ms int16 音频，命中唤醒词则返回该词。"""
        if frame is None or frame.size == 0:
            return None
        pcm = frame.astype(np.float32) / 32768.0 if frame.dtype == np.int16 else frame.astype(np.float32)
        self._pending = np.concatenate([self._pending, pcm])
        result = None
        # sherpa-onnx 的 KWS 要求以块喂入，这里按 100 ms 一块处理，兼顾延迟与效率
        chunk = SAMPLE_RATE // 10
        while self._pending.size >= chunk:
            block, self._pending = self._pending[:chunk], self._pending[chunk:]
            self.stream.accept_waveform(sample_rate=SAMPLE_RATE, waveform=block)
            while self.spotter.is_ready(self.stream):
                self.spotter.decode_stream(self.stream)
                text = self.spotter.get_result(self.stream)
                if text:
                    if self.accepted_words is None or text in self.accepted_words:
                        result = text
                    self.spotter.reset_stream(self.stream)
        return result

    def reset(self) -> None:
        # A new listening interval must not inherit encoder context from an earlier one.
        self.stream = self.spotter.create_stream()
        self._pending = np.zeros(0, dtype=np.float32)

    def close(self) -> None:
        self.stream = None

    @property
    def frame_samples(self) -> int:
        return FRAME_SAMPLES
