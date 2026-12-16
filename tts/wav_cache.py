"""按允许的 FAQ 文本复用板端 TTS 结果，不缓存自由对话或指定音色的合成。"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import soundfile as sf

from core.interfaces import TTS
from dialogue.spoken_math import DIGITS, _speak_integer


_DIGIT_NAMES = str.maketrans("0123456789", DIGITS)
_NUMBER = re.compile(r"[0-9]{1,2}:[0-9]{2}|[0-9]+(?:\.[0-9]+)?%?")


def _spoken_faq(text: str) -> str:
    """Matcha 直接跳过阿拉伯数字。仅改合成输入，不改原始题库和界面文本。"""
    def read_number(match: re.Match[str]) -> str:
        number = match.group()
        if ":" in number:
            hour, minute = map(int, number.split(":"))
            return _speak_integer(hour) + "点" + (_speak_integer(minute) + "分" if minute else "")
        if number.endswith("%"):
            return "百分之" + read_decimal(number[:-1])
        suffix = text[match.end():].lstrip()
        # 公交线路、房间、年份、电话和铁路服务号按编号逐位读；门牌号按整数读。
        if (suffix.startswith(("路", "室")) or len(number) >= 7 or number == "12306"
                or (len(number) == 4 and suffix.startswith(("年", "级", "到", "、")))):
            return number.translate(_DIGIT_NAMES)
        return read_decimal(number)

    def read_decimal(number: str) -> str:
        integer, point, fraction = number.partition(".")
        return _speak_integer(int(integer)) + ("点" + fraction.translate(_DIGIT_NAMES) if point else "")

    return _NUMBER.sub(read_number, text)


class WavCachedTTS(TTS):
    """单路合成器。voice_signature 应包含模型版本、默认说话人和语速。"""

    def __init__(
        self,
        tts: TTS,
        *,
        allowed_sentences: Iterable[str],
        voice_signature: str,
        cache_dir: str | Path = "~/models/tts_cache",
    ):
        self._tts = tts
        matcha = "matcha" in voice_signature.lower()
        self._allowed = {
            text.strip(): _spoken_faq(text.strip()) if matcha else text.strip()
            for text in allowed_sentences if text.strip()
        }
        self._voice_signature = voice_signature
        self._cache_dir = Path(cache_dir).expanduser()
        self._lock = threading.Lock()
        self._cancelled = threading.Event()

    @property
    def sample_rate(self) -> int:
        return self._tts.sample_rate

    def cache_path(self, sentence: str) -> Path:
        spoken = self._allowed.get(sentence.strip(), sentence.strip())
        key = json.dumps([self._voice_signature, self.sample_rate, spoken])
        return self._cache_dir / (hashlib.sha256(key.encode()).hexdigest() + ".wav")

    def cancel(self) -> None:
        with self._lock:
            self._cancelled.set()
            self._tts.cancel()

    def synth(self, sentence: str, sid: int = -1) -> Iterator[np.ndarray]:
        # 旧迭代器与下一句各持有独立的取消信号，包括读取已缓存的音频时。
        with self._lock:
            self._cancelled.set()
            self._cancelled = threading.Event()
            cancelled = self._cancelled
        return self._stream(sentence, sid, cancelled)

    def _stream(self, sentence: str, sid: int, cancelled: threading.Event) -> Iterator[np.ndarray]:
        if cancelled.is_set():
            return
        path = self.cache_path(sentence) if sid < 0 and sentence.strip() in self._allowed else None
        if path is not None:
            sentence = self._allowed[sentence.strip()]
            audio = self._read(path)
            if audio is not None:
                # 与 Sherpa 的 100 ms 分块保持一致，允许句中打断。
                step = max(1, self.sample_rate // 10)
                for start in range(0, len(audio), step):
                    if cancelled.is_set():
                        return
                    yield audio[start:start + step]
                return

        if cancelled.is_set():
            return
        chunks = []
        source = self._tts.synth(sentence) if sid < 0 else self._tts.synth(sentence, sid=sid)
        for chunk in source:
            if cancelled.is_set():
                return
            if path is not None and chunk.size:
                chunks.append(chunk.copy())
            yield chunk
            if cancelled.is_set():
                return
        # 只有下层合成正常结束、调用者也消费完整句子才落盘。
        if path is not None and chunks and not cancelled.is_set():
            self._store(path, np.concatenate(chunks), cancelled)

    def _read(self, path: Path) -> np.ndarray | None:
        try:
            with path.open("rb") as stream:
                # libsndfile 对短读可能只返回截断后的帧，先核对 RIFF 声明的文件大小。
                header = stream.read(12)
                expected_bytes = int.from_bytes(header[4:8], "little") + 8
                if header[:4] != b"RIFF" or header[8:] != b"WAVE":
                    return None
                if expected_bytes != os.fstat(stream.fileno()).st_size:
                    return None
                stream.seek(0)
                with sf.SoundFile(stream) as wav:
                    if wav.channels != 1 or wav.samplerate != self.sample_rate or not wav.frames:
                        return None
                    dtype = {"FLOAT": "float32", "PCM_16": "int16"}.get(wav.subtype)
                    if dtype is None:
                        return None
                    samples = wav.read(dtype=dtype)
                    if len(samples) == wav.frames and np.isfinite(samples).all():
                        return samples
        except (OSError, RuntimeError, ValueError):
            return None
        return None

    def _store(self, path: Path, samples: np.ndarray, cancelled: threading.Event) -> None:
        subtype = {np.dtype("float32"): "FLOAT", np.dtype("int16"): "PCM_16"}.get(samples.dtype)
        if not subtype or samples.ndim != 1 or not np.isfinite(samples).all():
            return
        temporary_path = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                temporary_path = Path(tmp.name)
            # 用文件名让 libsndfile 直接处理写入失败，关闭临时文件后再原子替换。
            sf.write(str(temporary_path), samples, self.sample_rate, format="WAV", subtype=subtype)
            if not cancelled.is_set():
                os.replace(temporary_path, path)
        except (OSError, RuntimeError, ValueError) as exc:
            logging.getLogger(__name__).warning("FAQ audio cache write failed: %s", exc)
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass
