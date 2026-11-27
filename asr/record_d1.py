"""Interactive helper to record D1 test audio clips (16kHz, mono, 16-bit PCM WAV)
and automatically generate manifest.tsv (filename<TAB>text<TAB>scenario).

Usage:
    python asr/record_d1.py --speaker m1
    python asr/record_d1.py --list-devices
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
from typing import List, Tuple

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16000
CHANNELS = 1

# 10 balanced prompts covering quiet questions, longer sentences, and barge-in phrases
DEFAULT_PROMPTS: List[Tuple[str, str]] = [
    ("quiet_qa", "简单介绍一下树莓派是什么"),
    ("quiet_qa", "天津大学在哪里"),
    ("quiet_qa", "天津有什么好玩的地方"),
    ("quiet_qa", "头晕心慌应该怎么办"),
    ("long_sentence", "我们这套语音助手完全离线运行在树莓派上，支持流式语音识别和随时插话打断"),
    ("long_sentence", "今天下午我想去实验室调试一下麦克风和音箱，顺便测一下识别准确率"),
    ("long_sentence", "广州市房地产中介协会分析认为，近期二手房市场成交量保持平稳"),
    ("barge_in", "先别说了，换个话题聊聊今天天气"),
    ("barge_in", "停一下，我想问别的问题"),
    ("barge_in", "等等，你讲得太长了，说重点就行"),
]


def list_devices() -> None:
    print("=== Available Audio Devices ===")
    devs = sd.query_devices()
    print(f"Default (input, output): {sd.default.device}")
    for i, d in enumerate(devs):
        if d["max_input_channels"] > 0 or d["max_output_channels"] > 0:
            print(
                f"  [{i:2d}] {d['name']} "
                f"(in={d['max_input_channels']}, out={d['max_output_channels']}, "
                f"default_sr={int(d['default_samplerate'])})"
            )


def record_until_enter(device: int | str | None = None) -> np.ndarray:
    q: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(f"  [audio warning] {status}", file=sys.stderr)
        q.put(indata[:, 0].copy())

    chunks: List[np.ndarray] = []
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        blocksize=320,
        device=device,
        callback=callback,
    ):
        input("  >>> RECORDING... Speak clearly now, then press [Enter] to stop: ")

    while not q.empty():
        chunks.append(q.get_nowait())

    if not chunks:
        return np.zeros(0, dtype=np.int16)
    return np.concatenate(chunks)


def save_manifest(manifest_path: str, rows: List[Tuple[str, str, str]]) -> None:
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        for fname, text, scenario in rows:
            f.write(f"{fname}\t{text}\t{scenario}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record D1 16kHz mono 16-bit PCM WAV test clips")
    parser.add_argument("--speaker", default="m1", help="Filename prefix, e.g. m1 -> m1_01.wav")
    parser.add_argument("--out-dir", default=os.path.join("outputs", "d1_recordings"), help="Output directory")
    parser.add_argument("--device", default=None, help="Input device index or name (see --list-devices)")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return

    device = int(args.device) if (args.device is not None and args.device.isdigit()) else args.device
    os.makedirs(args.out_dir, exist_ok=True)
    manifest_path = os.path.join(args.out_dir, "manifest.tsv")

    print(f"Output directory : {os.path.abspath(args.out_dir)}")
    print(f"Audio format     : {SAMPLE_RATE} Hz, mono, 16-bit PCM WAV")
    print(f"Total prompts    : {len(DEFAULT_PROMPTS)} (press 's' to skip any, Ctrl+C to finish early)\n")

    recorded_rows: List[Tuple[str, str, str]] = []
    try:
        for idx, (scenario, text) in enumerate(DEFAULT_PROMPTS, start=1):
            fname = f"{args.speaker}_{idx:02d}.wav"
            fpath = os.path.join(args.out_dir, fname)

            print(f"--- [{idx}/{len(DEFAULT_PROMPTS)}] ({scenario}) -> {fname} ---")
            print(f"  Read aloud:  {text}")

            while True:
                cmd = input("  Press [Enter] to record, or type 's' to skip: ").strip().lower()
                if cmd == "s":
                    print("  Skipped.\n")
                    break

                pcm = record_until_enter(device=device)
                dur = len(pcm) / float(SAMPLE_RATE)
                peak = int(np.max(np.abs(pcm))) if len(pcm) > 0 else 0
                rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2))) if len(pcm) > 0 else 0.0
                print(f"  Captured {dur:.2f}s | peak={peak}/32767 | rms={rms:.0f}")
                if dur < 0.4:
                    print("  [!] Clip is very short (<0.4s) — consider re-recording.")
                if peak < 1500:
                    print("  [!] Very quiet recording — speak closer to the mic or raise mic gain.")
                elif peak >= 32700:
                    print("  [!] Audio clipped — move slightly farther from the mic.")

                while True:
                    act = input("  [Enter]=keep, 'p'=play back, 'r'=re-record, 's'=skip: ").strip().lower()
                    if act == "p":
                        sd.play(pcm, SAMPLE_RATE)
                        sd.wait()
                    elif act == "r":
                        break
                    elif act == "s":
                        print("  Skipped.\n")
                        pcm = None
                        break
                    else:
                        sf.write(fpath, pcm, SAMPLE_RATE, subtype="PCM_16")
                        recorded_rows.append((fname, text, scenario))
                        save_manifest(manifest_path, recorded_rows)
                        print(f"  Saved {fpath}\n")
                        pcm = None
                        break

                if pcm is None:
                    break
    except KeyboardInterrupt:
        print("\nStopped early by user.")

    save_manifest(manifest_path, recorded_rows)
    print(f"\nDone! Recorded {len(recorded_rows)} clip(s).")
    print(f"Manifest written to: {os.path.abspath(manifest_path)}")
    print("Send the WAV files + manifest.tsv in that folder to Member 5 to merge into D1.")


if __name__ == "__main__":
    main()
