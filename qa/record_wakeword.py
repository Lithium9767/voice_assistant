"""录制唤醒词测试集（`qa/record_wakeword.py`）—— 有麦克风的同学在本机跑。

沙箱/服务器环境通常没有麦克风，所以这个脚本是给**持有麦克风的同学**用的：
按提示念 15 条正样本 + 15 条负样本，自动切成 16 kHz 单声道 wav 并生成 manifest。

    pip install sounddevice soundfile

    # 正样本（唤醒词）：默认念「你好小派」
    python qa/record_wakeword.py --mode pos --word 你好小派 --n 15 --out assets/kws/pos

    # 负样本（日常说话、相似发音）：会给出提示句，也可以自由说
    python qa/record_wakeword.py --mode neg --n 15 --out assets/kws/neg

录完直接跑评测：

    python qa/bench_kws.py --pos-dir assets/kws/pos --neg-dir assets/kws/neg \
        --model-dir ~/models/kws --keywords-file ~/models/kws/keywords.txt

采集参数建议（报告里要写）：
- 正样本覆盖 ≥3 人、2 种距离（0.5 m / 2 m）、安静与带背景噪声各一半；
- 负样本总时长 ≥ 1 小时才有统计意义，不够时 `bench_kws.py` 会按比例外推“次/小时”，必须注明；
- 每条录 2 秒，前后各留 0.3 秒静音，避免首字被切。
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

SR = 16000
FRAME = 320  # 20 ms


def record_one(seconds: float):
    import numpy as np
    import sounddevice as sd

    frames = int(seconds * SR)
    audio = sd.rec(frames, samplerate=SR, channels=1, dtype="int16")
    sd.wait()
    return np.asarray(audio).reshape(-1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="录制唤醒词正/负样本")
    ap.add_argument("--mode", choices=["pos", "neg"], required=True)
    ap.add_argument("--word", default="你好小派", help="正样本的唤醒词")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speaker", default="s1", help="说话人编号，便于多人录制")
    args = ap.parse_args(argv)

    try:
        import soundfile as sf
    except ImportError:
        print("需要 soundfile：pip install soundfile", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.tsv"
    new_file = not manifest.exists()
    rows = []

    neg_hints = [
        "今天天气怎么样", "图书馆几点关门", "我不想听这个", "小派同学你好忙",
        "你好小爱", "派小派", "帮我查一下课表", "我们开始吧", "这个功能怎么用", "随便聊聊",
    ]

    print(f"模式：{args.mode}  条数：{args.n}  每条约 {args.seconds}s  →  {out}")
    print("提示：按回车开始录音，录完自动保存；输入 q 回车退出。\n")
    for i in range(1, args.n + 1):
        hint = args.word if args.mode == "pos" else neg_hints[(i - 1) % len(neg_hints)]
        cmd = input(f"[{i}/{args.n}] 请念：{hint}    （回车开始 / q 退出）").strip()
        if cmd.lower() == "q":
            break
        print("  ● 录音中…", end="", flush=True)
        pcm = record_one(args.seconds)
        print("\r  ✓ 已录 %.1fs          " % (len(pcm) / SR))
        name = f"{args.speaker}_{args.mode}_{i:02d}.wav"
        sf.write(str(out / name), pcm, SR, subtype="PCM_16")
        scene = "wake_word" if args.mode == "pos" else "neg_speech"
        rows.append((name, hint, scene))

    with manifest.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        if new_file:
            w.writerow(["filename", "text", "scene"])
        w.writerows(rows)
    print(f"\n已保存 {len(rows)} 条到 {out}，manifest 追加 {manifest.name}")
    print("下一步：python qa/bench_kws.py --pos-dir ... --neg-dir ... --model-dir ~/models/kws")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
