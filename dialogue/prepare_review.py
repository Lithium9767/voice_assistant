"""Create a blinded, paired coherence review from greedy and beam benchmark CSVs."""

import argparse
import csv
from pathlib import Path
import random

from .bench_dialogue import DEFAULT_CASES, load_cases


def read_run(path, cases, beam):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    by_id = {row["case_id"]: row for row in rows}
    if len(rows) != len(by_id) or set(by_id) != {case.id for case in cases}:
        raise ValueError(f"Case IDs in {path} must match the fixture exactly")
    for case in cases:
        row = by_id[case.id]
        width = int(row["beam_width"])
        if (row["prompt"] != case.prompt or row["backend"] != "seq2seq" or
                (width < 2 if beam else width != 1)):
            raise ValueError(f"Unexpected input or decoder for {case.id} in {path}")
    return by_id


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--greedy", type=Path, required=True)
    parser.add_argument("--beam", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3024)
    args = parser.parse_args()
    cases = load_cases(args.cases)
    greedy = read_run(args.greedy, cases, beam=False)
    beam = read_run(args.beam, cases, beam=True)
    if any(greedy[case.id]["model"] != beam[case.id]["model"] for case in cases):
        parser.error("Greedy and beam runs must use the same checkpoint")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    review_path = args.output_dir / "blind_review.csv"
    key_path = args.output_dir / "decoder_key.csv"
    if review_path.exists() or key_path.exists():
        parser.error("Choose a new output directory to preserve existing ratings or keys")

    beam_first = [i % 2 == 0 for i in range(len(cases))]
    random.Random(args.seed).shuffle(beam_first)
    reviews, keys = [], []
    for case, swap in zip(cases, beam_first):
        left, right = (beam, greedy) if swap else (greedy, beam)
        history = "\n".join(("用户" if turn["role"] == "user" else "助手") + "：" + turn["content"]
                            for turn in case.history)
        reviews.append({"用例": case.id, "对话历史": history, "本轮问题": case.prompt,
                        "判分参考": case.human_check, "回答A": left[case.id]["reply"],
                        "回答B": right[case.id]["reply"], "A连贯性(0-2)": "", "B连贯性(0-2)": "",
                        "评分理由": ""})
        keys.append({"用例": case.id, "A解码宽度": left[case.id]["beam_width"],
                     "B解码宽度": right[case.id]["beam_width"]})
    write_csv(key_path, keys)
    write_csv(review_path, reviews)
    print(f"{len(cases)} paired answers: {review_path}\nDecoder key: {key_path}")


if __name__ == "__main__":
    main()
