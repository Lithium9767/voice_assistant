"""Run all three D3 models sequentially on one machine and collect the results."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .phase2_bench import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--case-id", action="append", default=[])
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("phase2_models.json").read_text(encoding="utf-8"))
    server = args.server.resolve()
    if not server.is_file() or args.rounds < 1:
        parser.error("Provide an existing llama-server and positive rounds.")
    paths = []
    for model in manifest:
        path = (args.models / model["file"]).resolve()
        if not path.is_file() or file_sha256(path) != model["sha256"]:
            parser.error(f"Missing or different model file: {path}. See dialogue/phase2_models.json.")
        paths.append(path)
    args.out.mkdir(exist_ok=True, parents=True)
    logs = [args.out / (model["tag"] + ".jsonl") for model in manifest]
    report = args.out / "report.md"
    review = args.out / "review.jsonl"
    if any(p.exists() for p in [*logs, report, review]):
        parser.error("Choose a fresh output directory to keep existing runs intact.")
    for model, model_path, log in zip(manifest, paths, logs, strict=True):
        command = [
            sys.executable, "-m", "dialogue.phase2_bench", "--server", str(server), "--model", str(model_path),
            "--tag", model["tag"], "--output", str(log), "--rounds", str(args.rounds),
            "--cache", "both", "--threads", "4", "--threads-batch", "4", "--batch-size", "256",
        ]
        for case in args.case_id:
            command.extend(["--case-id", case])
        subprocess.run(command, check=True)
    with report.open("x", encoding="utf-8") as stream:
        subprocess.run([sys.executable, "-X", "utf8", "-m", "dialogue.phase2_report",
                        *map(str, logs), "--review-template", str(review)], check=True, stdout=stream)
    print(f"Saved {len(logs)} complete logs, {report} and {review}")


if __name__ == "__main__":
    main()
