"""Benchmark the member-2 TTS implementation on a local machine or Pi.

The script measures wall-clock synthesis time, time to the first emitted
audio chunk, generated audio duration, and real-time factor for a small,
repeatable Chinese sentence set.  It writes one CSV row per sentence so the
same results can be reused in the project report.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from statistics import median
from typing import Iterable

import numpy as np

if __package__ in (None, ""):
    # Allow ``python tts/bench_tts.py`` from the repository root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


DEFAULT_SENTENCES = (
    "你好。",
    "请介绍一下树莓派四。",
    "树莓派是一台体积很小的单板计算机。",
    "今天的天气怎么样？",
    "请告诉我天津有哪些值得参观的地方。",
    "语音交互系统需要同时处理识别、对话和语音合成。",
    "如果我在播放过程中插话，系统应该立即停止当前回答。",
    "第一句可以在逗号处提前合成，从而降低首次出声延迟。",
    "请把这句话中的数字一百二十三和日期二零二六年十一月分辨清楚。",
    "播放队列需要支持连续多句衔接，也需要支持打断时快速清空。",
    "这是一个包含顿号、逗号、分号和句号的标点测试句。",
    "请用简短的一句话回答这个问题。",
    "全双工系统在播放语音时仍然要检测用户是否开始说话。",
    "模型推理速度应该通过音频时长和实际耗时计算实时率。",
    "请重复一遍，树莓派四可以运行离线语音交互系统。",
    "测试结束。",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark sherpa-onnx VITS TTS")
    parser.add_argument(
        "--backend",
        choices=("sherpa_vits", "tacotron2"),
        default="sherpa_vits",
        help="TTS implementation to benchmark",
    )
    parser.add_argument(
        "--model-dir",
        help="Directory containing the sherpa VITS .onnx model, lexicon.txt and tokens.txt",
    )
    parser.add_argument("--teacher-repo", help="Teacher Tacotron2 repository directory")
    parser.add_argument("--checkpoint", help="Tacotron2 checkpoint path")
    parser.add_argument("--device", default="auto", help="Tacotron2 device, e.g. cpu, cuda, or auto")
    parser.add_argument("--tacotron-speaker-id", type=int, default=0)
    parser.add_argument("--tacotron-speaker-num", type=int, default=1)
    parser.add_argument("--decoder-rnn-dim", type=int, default=1024)
    parser.add_argument("--decoder-n-lstms", type=int, default=2)
    parser.add_argument("--max-decoder-steps", type=int, default=1000)
    parser.add_argument("--griffin-lim-iters", type=int, default=50)
    parser.add_argument("--output", default="outputs/tts_benchmark.csv", help="CSV output path")
    parser.add_argument("--threads", type=int, default=4, help="Number of CPU inference threads")
    parser.add_argument("--sid", type=int, default=21, help="Default speaker ID")
    parser.add_argument("--speed", type=float, default=1.0, help="Synthesis speed")
    parser.add_argument("--repeats", type=int, default=1, help="Number of passes over the sentence set")
    parser.add_argument(
        "--sentence-file",
        type=Path,
        help="Optional UTF-8 text file with one sentence per line",
    )
    return parser.parse_args()


def _load_sentences(path: Path | None) -> list[str]:
    if path is None:
        return list(DEFAULT_SENTENCES)
    sentences = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()]
    sentences = [line for line in sentences if line]
    if not sentences:
        raise ValueError(f"Sentence file is empty: {path}")
    return sentences


def _measure_sentence(tts, sentence: str, sid: int) -> dict[str, object]:
    started = time.perf_counter()
    first_chunk_time: float | None = None
    chunks = 0
    samples = 0

    for chunk in tts.synth(sentence, sid=sid):
        now = time.perf_counter()
        if first_chunk_time is None:
            first_chunk_time = now - started
        audio = np.asarray(chunk)
        if audio.ndim != 1:
            audio = audio.reshape(-1)
        samples += int(audio.size)
        chunks += 1

    elapsed = time.perf_counter() - started
    audio_seconds = samples / float(tts.sample_rate)
    rtf = elapsed / audio_seconds if audio_seconds > 0 else float("nan")
    return {
        "sentence": sentence,
        "elapsed_sec": elapsed,
        "audio_sec": audio_seconds,
        "rtf": rtf,
        "first_chunk_sec": first_chunk_time if first_chunk_time is not None else float("nan"),
        "chunk_count": chunks,
        "sample_rate": tts.sample_rate,
    }


def _write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "repeat",
        "sentence_id",
        "sentence",
        "elapsed_sec",
        "audio_sec",
        "rtf",
        "first_chunk_sec",
        "chunk_count",
        "sample_rate",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = _parse_args()
    if args.threads < 1:
        raise ValueError("--threads must be at least 1")
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    if args.speed <= 0:
        raise ValueError("--speed must be greater than 0")

    sentences = _load_sentences(args.sentence_file)
    if args.backend == "sherpa_vits":
        if not args.model_dir:
            raise ValueError("--model-dir is required for the sherpa_vits backend")
        # Import after argument parsing so --help works without sherpa-onnx.
        from tts.sherpa_tts import SherpaVitsTTS

        tts = SherpaVitsTTS(
            model_dir=args.model_dir,
            num_threads=args.threads,
            default_sid=args.sid,
            speed=args.speed,
        )
    else:
        if not args.teacher_repo or not args.checkpoint:
            raise ValueError("--teacher-repo and --checkpoint are required for tacotron2")
        if args.griffin_lim_iters < 1:
            raise ValueError("--griffin-lim-iters must be at least 1")
        from tts.tacotron2_tts import Tacotron2TTS

        import torch

        torch.set_num_threads(args.threads)
        tts = Tacotron2TTS(
            repo_dir=args.teacher_repo,
            checkpoint_path=args.checkpoint,
            device=args.device,
            speaker_id=args.tacotron_speaker_id,
            speaker_num=args.tacotron_speaker_num,
            decoder_rnn_dim=args.decoder_rnn_dim,
            decoder_n_lstms=args.decoder_n_lstms,
            max_decoder_steps=args.max_decoder_steps,
            griffin_lim_iters=args.griffin_lim_iters,
        )

    rows: list[dict[str, object]] = []
    for repeat in range(1, args.repeats + 1):
        for sentence_id, sentence in enumerate(sentences, start=1):
            result = _measure_sentence(tts, sentence, sid=args.sid)
            result["repeat"] = repeat
            result["sentence_id"] = sentence_id
            rows.append(result)
            print(
                f"[{repeat}/{args.repeats} {sentence_id}/{len(sentences)}] "
                f"RTF={result['rtf']:.3f} "
                f"first_chunk={result['first_chunk_sec']:.3f}s "
                f"audio={result['audio_sec']:.2f}s | {sentence}",
                flush=True,
            )

    output = Path(args.output)
    _write_csv(output, rows)
    valid_rtf = [float(row["rtf"]) for row in rows if np.isfinite(float(row["rtf"]))]
    valid_first = [
        float(row["first_chunk_sec"])
        for row in rows
        if np.isfinite(float(row["first_chunk_sec"]))
    ]
    print(f"\nWrote {len(rows)} rows to {output}")
    if valid_rtf:
        print(f"Median RTF: {median(valid_rtf):.3f}")
    if valid_first:
        print(f"Median first chunk: {median(valid_first):.3f}s")


if __name__ == "__main__":
    main()
