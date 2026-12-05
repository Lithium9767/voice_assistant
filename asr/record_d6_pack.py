"""One-click Stage 2 D6 voice recorder & auto-organizer (16 kHz, mono, 16-bit PCM WAV).

Records all 20 D6 prompts (8 backchannel + 6 barge_in + 6 kws) in one smooth session,
saves them in Member 5's exact `scripts/record_d6.py` folder & manifest.tsv format,
generates a readable script.txt, and auto-zips everything into `outputs/d6_recordings_<speaker>.zip`.

Usage:
    python asr/record_d6_pack.py --speaker m1
    python asr/record_d6_pack.py --speaker m1 --subset backchannel
    python asr/record_d6_pack.py --speaker m1 --zip-only
    python asr/record_d6_pack.py --list-devices
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import wave
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
CHANNELS = 1

# Exact 20 prompts matching scripts/record_d6.py and the Phase 2 specification
PROMPTS: Dict[str, List[Tuple[str, str]]] = {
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

SUBSET_TITLES = {
    "backchannel": "D6-A 附和（让助手继续说，8 条）",
    "barge_in": "D6-B 插话（要助手停下来听你说，6 条）",
    "kws": "D6-C 唤醒词正负样本（前 3 条唤醒 + 后 3 条忽略，6 条）",
}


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


def save_pcm16_wav(path: Path, pcm16: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.astype(np.int16).tobytes())
    return len(pcm16) / float(sample_rate)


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


def load_existing_manifest(manifest_path: Path) -> Dict[str, Tuple[str, str]]:
    rows: Dict[str, Tuple[str, str]] = {}
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                rows[parts[0]] = (parts[1], parts[2])
    return rows


def write_manifest(manifest_path: Path, ordered_rows: List[Tuple[str, str, str]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        for fname, text, scene in ordered_rows:
            f.write(f"{fname}\t{text}\t{scene}\n")


def package_d6(out_root: Path, speaker: str, zip_path: Path) -> None:
    """Write readable script.txt and package all recorded subsets into a clean ZIP."""
    script_lines: List[str] = []
    files_to_zip: List[Tuple[Path, str]] = []
    total_clips = 0

    for subset in ("backchannel", "barge_in", "kws"):
        sub_dir = out_root / f"{subset}_{speaker}"
        manifest_path = sub_dir / "manifest.tsv"
        if not manifest_path.is_file():
            continue

        rows = []
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 3 and (sub_dir / parts[0]).is_file():
                rows.append((parts[0], parts[1], parts[2]))

        if not rows:
            continue

        script_lines.append(f"[{SUBSET_TITLES[subset]}]")
        files_to_zip.append((manifest_path, f"{subset}_{speaker}/manifest.tsv"))
        for idx, (fname, text, scene) in enumerate(rows, 1):
            wav_p = sub_dir / fname
            files_to_zip.append((wav_p, f"{subset}_{speaker}/{fname}"))
            script_lines.append(f"{idx}. {text}  ({fname}, {scene})")
            total_clips += 1
        script_lines.append("")

    script_path = out_root / f"script_{speaker}.txt"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text("\n".join(script_lines).strip() + "\n", encoding="utf-8")

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arc in files_to_zip:
            zf.write(src, arcname=arc)
        zf.write(script_path, arcname=f"script_{speaker}.txt")

    print("\n" + "=" * 60)
    print(f"Packaged {total_clips} clip(s) cleanly!")
    print(f"Folder : {out_root.resolve()}")
    print(f"Script : {script_path.resolve()}")
    print(f"ZIP    : {zip_path.resolve()} ({zip_path.stat().st_size / 1024:.1f} KB)")
    print("Send that ZIP straight to the group chat for Member 5 to merge into data/d6_phase2/!")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record & auto-package all 20 Stage 2 D6 clips")
    parser.add_argument("--speaker", default="m1", help="Speaker ID, e.g. m1 / m2 / m3 / m4 / m5")
    parser.add_argument(
        "--subset",
        default="all",
        choices=["all", "backchannel", "barge_in", "kws"],
        help="Which subset to record (default: all 20 clips)",
    )
    parser.add_argument("--out-dir", default=os.path.join("outputs", "d6_phase2"), help="Output root directory")
    parser.add_argument("--device", default=None, help="Input device index or name (see --list-devices)")
    parser.add_argument("--zip-only", action="store_true", help="Skip recording and only re-package existing clips")
    parser.add_argument("--overwrite", action="store_true", help="Re-record even if clip already exists")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return

    out_root = Path(args.out_dir)
    zip_path = Path("outputs") / f"d6_recordings_{args.speaker}.zip"

    if args.zip_only:
        package_d6(out_root, args.speaker, zip_path)
        return

    device = int(args.device) if (args.device is not None and args.device.isdigit()) else args.device
    subsets = ["backchannel", "barge_in", "kws"] if args.subset == "all" else [args.subset]
    total_prompts = sum(len(PROMPTS[s]) for s in subsets)

    print(f"Speaker      : {args.speaker}")
    print(f"Output root  : {out_root.resolve()}")
    print(f"Audio format : {SAMPLE_RATE} Hz, mono, 16-bit PCM WAV")
    print(f"Total clips  : {total_prompts} (Ctrl+C anytime to pause & auto-zip what you recorded)\n")

    done_counter = 0
    try:
        for subset in subsets:
            sub_dir = out_root / f"{subset}_{args.speaker}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = sub_dir / "manifest.tsv"
            existing = {} if args.overwrite else load_existing_manifest(manifest_path)

            items = PROMPTS[subset]
            print(f"\n==================== {SUBSET_TITLES[subset]} ====================")
            ordered_rows: List[Tuple[str, str, str]] = []

            for idx, (text, scene) in enumerate(items, 1):
                done_counter += 1
                fname = f"{args.speaker}_{subset}_{idx:02d}.wav"
                fpath = sub_dir / fname

                if fname in existing and fpath.is_file() and not args.overwrite:
                    print(f"[{done_counter}/{total_prompts}] Already recorded, skipping: {fname} ({text})")
                    ordered_rows.append((fname, text, scene))
                    continue

                hint = ""
                if subset == "backchannel":
                    hint = "  (Tip: say naturally & briefly, like nodding while someone talks)"
                elif scene == "kws_pos":
                    hint = "  (Tip: wake-word POSITIVE — say clearly)"
                elif scene in ("kws_hard_neg", "kws_neg"):
                    hint = "  (Tip: wake-word NEGATIVE — speak casually)"

                print(f"\n--- [{done_counter}/{total_prompts}] {fname} ({scene}) ---")
                print(f"  Read aloud:  「{text}」")
                if hint:
                    print(hint)

                while True:
                    cmd = input("  Press [Enter] to record, or 's' to skip: ").strip().lower()
                    if cmd == "s":
                        print("  Skipped.")
                        break

                    pcm = record_until_enter(device=device)
                    dur = len(pcm) / float(SAMPLE_RATE)
                    peak = int(np.max(np.abs(pcm))) if len(pcm) > 0 else 0
                    rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2))) if len(pcm) > 0 else 0.0
                    print(f"  Captured {dur:.2f}s | peak={peak}/32767 | rms={rms:.0f}")
                    if dur < 0.15:
                        print("  [!] Too short (<0.15s) — please re-record.")
                        continue
                    if peak < 1200:
                        print("  [!] Very quiet — speak a bit louder or closer to the mic.")
                    elif peak >= 32700:
                        print("  [!] Audio clipped — move slightly back from the mic.")

                    while True:
                        act = input("  [Enter]=keep, 'p'=play back, 'r'=re-record, 's'=skip: ").strip().lower()
                        if act == "p":
                            sd.play(pcm, SAMPLE_RATE)
                            sd.wait()
                        elif act == "r":
                            break
                        elif act == "s":
                            print("  Skipped.")
                            pcm = None
                            break
                        else:
                            save_pcm16_wav(fpath, pcm)
                            ordered_rows.append((fname, text, scene))
                            write_manifest(manifest_path, ordered_rows)
                            print(f"  Saved {fpath}")
                            pcm = None
                            break

                    if pcm is None:
                        break

            write_manifest(manifest_path, ordered_rows)
    except KeyboardInterrupt:
        print("\nPaused early by user — packaging clips recorded so far...")

    package_d6(out_root, args.speaker, zip_path)


if __name__ == "__main__":
    main()
