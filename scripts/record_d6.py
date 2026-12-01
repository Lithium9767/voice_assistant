"""阶段二 D6 真人评测音频一键标准录制脚本（16kHz / 单声道 / 16-bit PCM + 自动生成 manifest.tsv）。

用法：
    python scripts/record_d6.py --speaker m1 --subset backchannel
    python scripts/record_d6.py --speaker m2 --subset barge_in
    python scripts/record_d6.py --speaker m4 --subset kws

说明：
    - 按屏幕提示回车开始录音、再次回车停止录音；
    - 自动保存为 16000 Hz 单声道 16-bit PCM .wav，并严格同步写入 manifest.tsv，杜绝文件名与清单不一致。
"""

from __future__ import annotations

import argparse
import os
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000

PROMPTS = {
    "backchannel": [
        ("嗯", "backchannel"),
        ("嗯嗯", "backchannel"),
        ("好的", "backchannel"),
        ("对对对", "backchannel"),
        ("明白", "backchannel"),
        ("知道了", "backchannel"),
        ("行", "backchannel"),
        ("哦好的", "backchannel"),
    ],
    "barge_in": [
        ("等一下，先去加油站", "barge_in"),
        ("先别说了，换个话题聊聊今天天气", "barge_in"),
        ("停一下，我想问别的问题", "barge_in"),
        ("不对，改成周日下午两点", "barge_in"),
        ("等等，你讲得太长了，说重点就行", "barge_in"),
        ("先不讲这个了，图书馆几点关门", "barge_in"),
    ],
    "kws": [
        ("你好小派", "kws_pos"),
        ("你好小派，今天天气怎么样", "kws_pos"),
        ("你好小派，先去加油站", "kws_pos"),
        ("你好小白，今天去哪吃饭", "kws_hard_neg"),
        ("小排骨做得不错啊", "kws_hard_neg"),
        ("今天下午三点在实验室开会", "kws_neg"),
    ],
}


def save_pcm16_wav(path: Path, pcm16: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.astype(np.int16).tobytes())
    return len(pcm16) / float(sample_rate)


def record_one_clip() -> np.ndarray:
    import sounddevice as sd

    chunks: list[np.ndarray] = []

    def cb(indata, frames, time_info, status):
        chunks.append(indata[:, 0].copy())

    input("  >>> 按 [回车] 开始录音...")
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=cb):
        input("  >>> 正在录音（说完按 [回车] 停止）...")
    if not chunks:
        return np.zeros(0, dtype=np.int16)
    return np.concatenate(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="阶段二 D6 标准 16kHz 录音与 manifest 生成工具")
    parser.add_argument("--speaker", required=True, help="录音人代号，如 m1 / m2 / m3 / m4 / m5")
    parser.add_argument("--subset", required=True, choices=list(PROMPTS.keys()), help="录制的子集类别")
    parser.add_argument("--out-dir", default="data/d6_phase2", help="输出根目录")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) / f"{args.subset}_{args.speaker}"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.tsv"
    existing = set()
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing.add(line.split("\t")[0])

    items = PROMPTS[args.subset]
    print(f"=== 开始录制 [{args.subset}]（共 {len(items)} 条，输出目录：{out_dir}）===")
    with open(manifest_path, "a", encoding="utf-8") as mf:
        for idx, (text, scene) in enumerate(items, 1):
            fname = f"{args.speaker}_{args.subset}_{idx:02d}.wav"
            if fname in existing:
                print(f"[{idx}/{len(items)}] 已存在，跳过: {fname}")
                continue
            print(f"\n[{idx}/{len(items)}] 请朗读：「{text}」  (场景: {scene})")
            while True:
                pcm = record_one_clip()
                if len(pcm) < SAMPLE_RATE // 4:
                    print("  录音过短（<0.25s），请重录。")
                    continue
                rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
                dur = save_pcm16_wav(out_dir / fname, pcm)
                print(f"  已保存 {fname}: dur={dur:.2f}s, RMS={rms:.4f}")
                ans = input("  满意直接按 [回车] 下一条，输入 r 重录: ").strip().lower()
                if ans != "r":
                    mf.write(f"{fname}\t{text}\t{scene}\n")
                    mf.flush()
                    break
    print(f"\n录制完成！清单已保存至：{manifest_path}")


if __name__ == "__main__":
    main()
