"""Sweep D6 wake-word settings by speaker and evaluate one held-out speaker."""
import argparse
import csv
import json
import tempfile
import wave
from pathlib import Path

import numpy as np

from core.interfaces import FRAME_SAMPLES, SAMPLE_RATE
from qa.kws import WakeWordSpotter

WORD = "你好小派"
PRONUNCIATIONS = [
    "n ǐ h ǎo x iǎo p ài",
    "n í h ǎo x iǎo p ài",
]
LABELS = {"kws_pos", "kws_neg", "kws_hard_neg"}


def read_pcm(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path}: expected 16 kHz mono 16-bit PCM")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")


def clips(root):
    rows = []
    for manifest in sorted(root.glob("kws_*/manifest.tsv")):
        speaker = manifest.parent.name.removeprefix("kws_")
        with manifest.open(encoding="utf-8-sig") as handle:
            for name, prompt, label in csv.reader(handle, delimiter="\t"):
                if label not in LABELS:
                    raise ValueError(f"{manifest}: unexpected label {label}")
                path = manifest.parent / name
                rows.append((speaker, name, prompt, label, read_pcm(path)))
    return rows


def detect(detector, audio):
    detector.reset()
    hits = []
    # Finish the last model chunk, as continued microphone silence would do.
    samples = np.pad(audio, (0, SAMPLE_RATE))
    for start in range(0, len(samples), FRAME_SAMPLES):
        if detector.feed(samples[start:start + FRAME_SAMPLES]) == WORD:
            hits.append(round((start + FRAME_SAMPLES) / SAMPLE_RATE, 3))
    return hits


def keyword_text(variants, foil_boost=0.0, positive_options=""):
    lines = [f"{p}{positive_options} @{WORD}" for p in PRONUNCIATIONS[:variants]]
    if foil_boost:
        lines.append(f"n ǐ h ǎo x iǎo b ái :{foil_boost:g} #0.25 @你好小白")
    return "\n".join(lines) + "\n"


def measure(model, rows, boost, threshold, variants, keyword_path, foil_boost=0.0):
    keyword_path.write_text(keyword_text(variants, foil_boost), encoding="utf-8")
    detector = WakeWordSpotter(model, keyword_path, boost=boost, threshold=threshold, threads=1,
                               accepted_words={WORD})
    details = []
    for speaker, name, prompt, label, audio in rows:
        hits = detect(detector, audio)
        details.append(dict(speaker=speaker, file=name, prompt=prompt, label=label,
                            seconds=len(audio)/SAMPLE_RATE, hit_times_s=hits))
    detector.close()
    positives = [r for r in details if r["label"] == "kws_pos"]
    negatives = [r for r in details if r["label"] != "kws_pos"]
    if not positives or not negatives:
        raise ValueError("Each split needs positive and negative clips")
    summary = dict(boost=boost, threshold=threshold, variants=variants, foil_boost=foil_boost,
                   pos_n=len(positives), pos_hit=sum(bool(r["hit_times_s"]) for r in positives),
                   neg_n=len(negatives), neg_hit=sum(bool(r["hit_times_s"]) for r in negatives),
                   neg_seconds=round(sum(r["seconds"] for r in negatives),3))
    return summary, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--holdout", required=True, help="speaker reserved before tuning")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--background", type=Path, help="directory of continuous wake-word-free 16 kHz WAVs")
    args = parser.parse_args()
    rows = clips(args.data)
    dev = [r for r in rows if r[0] != args.holdout]
    held = [r for r in rows if r[0] == args.holdout]
    if not dev or not held:
        parser.error("Both development and held-out recordings are required")
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        keywords = Path(tmp) / "keywords.txt"
        sweep = []
        for variants in (1, 2):
            for boost in (1.5, 2.0, 3.0):
                for threshold in (0.15, 0.25, 0.35, 0.5):
                    item, _ = measure(args.model, dev, boost, threshold, variants, keywords)
                    sweep.append(item)
        # Maximize balanced accuracy, then minimize false hits. Prefer the simple
        # pronunciation and the design baseline when several settings tie.
        def rank(r):
            return (r["pos_hit"]/r["pos_n"] - r["neg_hit"]/r["neg_n"], -r["neg_hit"],
                    -r["variants"], -abs(r["boost"]-1.5), -abs(r["threshold"]-0.25), -r["foil_boost"])
        best = max(sweep, key=rank)
        baseline = best
        for foil_boost in (1.5, 3.0, 5.0, 8.0):
            item, _ = measure(args.model, dev, baseline["boost"], baseline["threshold"],
                              baseline["variants"], keywords, foil_boost)
            sweep.append(item)
        best = max(sweep, key=rank)
        settings = (best["boost"], best["threshold"], best["variants"], keywords, best["foil_boost"])
        _, dev_details = measure(args.model, dev, *settings)
        test, test_details = measure(args.model, held, *settings)
        background = None
        if args.background is not None:
            detector = WakeWordSpotter(args.model, keywords, boost=best["boost"],
                                       threshold=best["threshold"], threads=1, accepted_words={WORD})
            seconds = 0
            false_alarms = 0
            for path in sorted(args.background.glob("*.wav")):
                audio = read_pcm(path)
                seconds += len(audio) / SAMPLE_RATE
                false_alarms += len(detect(detector, audio))
            detector.close()
            if seconds == 0:
                parser.error("--background contains no usable audio")
            background = dict(seconds=seconds, false_alarms=false_alarms,
                              false_alarms_per_hour=false_alarms * 3600 / seconds)
    deployed = keyword_text(best["variants"], best["foil_boost"],
                            f" :{best['boost']:g} #{best['threshold']:g}")
    (args.out / "keywords.txt").write_text(deployed, encoding="utf-8")
    with (args.out / "kws_sweep.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=sweep[0].keys())
        writer.writeheader()
        writer.writerows(sweep)
    result = dict(word=WORD, holdout=args.holdout, baseline_development=baseline,
                  development=best, held_out=test, background=background,
                  dev_clips=dev_details, held_out_clips=test_details)
    (args.out / "kws_d6.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("development:", best, "held out:", test)


if __name__ == "__main__":
    main()
