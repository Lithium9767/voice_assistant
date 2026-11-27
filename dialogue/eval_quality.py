"""Run or audit the frozen spoken-dialogue holdout.

Examples from the repository root:
    python -m dialogue.eval_quality --validate-only
    python -m dialogue.eval_quality --backend qwen --model path/to/model.gguf
    python -m dialogue.eval_quality --responses prior_run.csv --output rescored.csv
    python dialogue/eval_quality.py --source-tree path/to/archived/source \
        --source-revision a0b8c63 --backend seq2seq --model checkpoint.tar --voc voc.json

Strict content: all required groups match and no forbidden group matches.
Partial content: (required matches minus forbidden hits) / required groups,
clipped at zero. Format is measured separately. These lexical rules can
miss valid paraphrases or accept misleading wording; use the raw replies
and review criteria to assess quality manually. They do not measure audio.
The case checksum uses LF line endings so a Windows Git checkout can reproduce it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

SOURCE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = Path(__file__).with_name("eval_cases_holdout.json")
DEFAULT_OUTPUT = Path("outputs/dialogue/optimization/holdout_results.csv")
FROZEN_SHA256 = "02a6a59bb5289065df92b9cb8e22af60a7625452a5bda40b42663e7fe5040068"
HISTORY_MARKER = "【被用户打断】"
LATENCIES = ("ttft_ms", "first_tts_text_ms", "total_ms")


@dataclass(frozen=True)
class Rule:
    label: str
    patterns: tuple[re.Pattern, ...]

    def matches(self, text: str) -> bool:
        return any(pattern.search(text) for pattern in self.patterns)


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    history: list[str]
    prompt: str
    required: tuple[Rule, ...]
    forbidden: tuple[Rule, ...]
    review: str


def compile_rules(items: list, case_id: str) -> tuple[Rule, ...]:
    labels = set()
    rules = []
    for item in items:
        label = item["label"]
        if not isinstance(label, str) or not label.strip() or label in labels:
            raise ValueError(f"{case_id}: rule labels must be unique nonempty strings")
        labels.add(label)
        values = item["any"]
        if not isinstance(values, list) or not values or not all(isinstance(p, str) and p for p in values):
            raise ValueError(f"{case_id} / {label}: any must be a nonempty list of regex patterns")
        rules.append(Rule(label, tuple(re.compile(p) for p in values)))
    return tuple(rules)


def load_cases(path: Path, expected_sha: str | None) -> tuple[list[Case], str]:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha and digest != expected_sha.lower():
        raise ValueError(f"Case checksum mismatch: expected {expected_sha}, got {digest}")
    data = json.loads(raw)
    if data["schema_version"] != 1 or not isinstance(data["cases"], list) or not data["cases"]:
        raise ValueError("Expected schema_version=1 with a nonempty case list")
    seen = set()
    cases = []
    for item in data["cases"]:
        case_id, group = item["id"], item["group"]
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise ValueError(f"Invalid or duplicate case ID: {case_id!r}")
        seen.add(case_id)
        if any(not isinstance(item[key], str) or not item[key].strip() for key in ("group", "prompt", "review")):
            raise ValueError(f"{case_id}: group, prompt and review must be nonempty strings")
        history = item["history"]
        if (
            not isinstance(history, list) or len(history) < 4 or len(history) % 2
            or any(not isinstance(turn, str) or not turn.strip() for turn in history)
            or not history[-1].endswith(HISTORY_MARKER)
        ):
            raise ValueError(f"{case_id}: expected alternating conversation pairs and a final interruption")
        required = compile_rules(item["required"], case_id)
        if not required:
            raise ValueError(f"{case_id}: at least one required rule is needed")
        cases.append(Case(
            case_id, group, history, item["prompt"], required,
            compile_rules(item.get("forbidden", []), case_id), item["review"],
        ))
    return cases, digest


def score_content(reply: str, case: Case) -> dict:
    normalized = re.sub(r"\s+", "", unicodedata.normalize("NFKC", reply).casefold())
    matched = [rule.label for rule in case.required if rule.matches(normalized)]
    missed = [rule.label for rule in case.required if rule.label not in matched]
    conflicts = [rule.label for rule in case.forbidden if rule.matches(normalized)]
    return {
        "strict_content_pass": bool(normalized) and not missed and not conflicts,
        "partial_content_score": round(max(0, len(matched) - len(conflicts)) / len(case.required), 6),
        "matched_rules": json.dumps(matched, ensure_ascii=False),
        "missed_rules": json.dumps(missed, ensure_ascii=False),
        "conflicting_rules": json.dumps(conflicts, ensure_ascii=False),
    }


def read_responses(path: Path, cases: list[Case]) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"case_id", "reply"}.issubset(reader.fieldnames or []):
            raise ValueError("Response CSV must contain case_id and reply")
        by_id = {}
        for row in reader:
            if row["case_id"] in by_id or row["reply"] is None:
                raise ValueError(f"Duplicate or incomplete response for {row['case_id']}")
            by_id[row["case_id"]] = row
    expected = {case.id for case in cases}
    if set(by_id) != expected:
        raise ValueError(
            f"Response IDs differ; missing={sorted(expected - by_id.keys())}; "
            f"extra={sorted(by_id.keys() - expected)}"
        )
    return [by_id[case.id] for case in cases]


def run_model(args: argparse.Namespace, cases: list[Case], bench) -> list[dict]:
    model = bench.open_model(args)
    for _ in model.stream([], "你好"):
        pass
    rows = []
    for case in cases:
        history = [
            {"role": "user" if index % 2 == 0 else "assistant",
             "content": text, "interrupted": text.endswith(HISTORY_MARKER)}
            for index, text in enumerate(case.history)
        ]
        prompt = bench.Case(case.id, history, case.prompt, case.review)
        rows.append(bench.measure_case(model, prompt))
    return rows


def summarize(rows: list[dict]) -> dict:
    stats = {
        "cases": len(rows),
        "nonempty_replies": sum(bool(row["reply"].strip()) for row in rows),
        "strict_content_passes": sum(row["strict_content_pass"] for row in rows),
        "mean_partial_content": round(mean(row["partial_content_score"] for row in rows), 4),
        "spoken_format_passes": sum(row["format_pass"] for row in rows),
        "strict_and_format_passes": sum(row["strict_and_format_pass"] for row in rows),
    }
    for key in LATENCIES:
        values = sorted(float(row[key]) for row in rows if row.get(key) not in (None, ""))
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError(f"Invalid nonnegative latency in {key}")
        stats[key] = {
            "n": len(values),
            "median": round(median(values), 3) if values else None,
            "p90": values[math.ceil(0.9 * len(values)) - 1] if values else None,
        }
    return stats


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--expected-sha", help="enforce the SHA-256 of a custom case file")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--responses", type=Path, help="audit an existing CSV without loading weights")
    parser.add_argument("--source-tree", type=Path, default=SOURCE_ROOT, help="source to import for inference")
    parser.add_argument("--source-revision", default="working-tree", help="source revision or candidate label")
    parser.add_argument("--label", default="holdout")
    parser.add_argument("--backend", choices=("qwen", "seq2seq"), default="qwen")
    parser.add_argument("--profile", choices=("quality", "light"), help="Qwen preset of the chosen model")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--voc", type=Path)
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--beam-width", type=positive_int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=positive_int, default=80)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    try:
        cases_path = args.cases.expanduser().resolve()
        expected_sha = FROZEN_SHA256 if cases_path == DEFAULT_CASES.resolve() else args.expected_sha
        cases, digest = load_cases(cases_path, expected_sha)
    except (OSError, ValueError, TypeError, KeyError, re.error) as exc:
        parser.error(str(exc))
    if args.validate_only:
        print(json.dumps({"cases": len(cases), "sha256": digest, "groups": Counter(c.group for c in cases)}))
        return

    source = args.source_tree.expanduser().resolve()
    if source != SOURCE_ROOT and __package__:
        parser.error("for an alternate --source-tree, run dialogue/eval_quality.py as a file instead of -m")
    if not (source / "dialogue/bench_dialogue.py").is_file():
        parser.error("--source-tree must contain dialogue/bench_dialogue.py")
    sys.path.insert(0, str(source))
    from dialogue import bench_dialogue as bench

    if args.responses is not None:
        try:
            rows = read_responses(args.responses.expanduser(), cases)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    else:
        if args.model is None:
            parser.error("--model is required for inference")
        args.model = args.model.expanduser().resolve()
        if not args.model.is_file():
            parser.error(f"model file does not exist: {args.model}")
        if args.voc is not None:
            args.voc = args.voc.expanduser().resolve()
            if args.backend != "seq2seq" or not args.voc.is_file():
                parser.error("--voc must be an existing Seq2Seq vocabulary")
        rows = run_model(args, cases, bench)

    provenance = {
        "label": args.label,
        "cases_sha256": digest,
        "source_revision": args.source_revision,
        "mode": "rescore" if args.responses is not None else "inference",
    }
    if args.responses is None:
        provenance.update({
            "backend": args.backend,
            "profile": args.profile or "",
            "model": args.model.name,
            "threads": args.threads,
            "beam_width": args.beam_width if args.backend == "seq2seq" else "",
            "temperature": args.temperature if args.backend == "qwen" else "",
            "max_tokens": args.max_tokens if args.backend == "qwen" else "",
        })
    for case, row in zip(cases, rows, strict=True):
        row.update(provenance, group=case.group, prompt=case.prompt, human_check=case.review)
        row.update(bench.check_format(row["reply"]), **score_content(row["reply"], case))
        row["strict_and_format_pass"] = row["strict_content_pass"] and row["format_pass"]
        row.setdefault("human_review", "")

    output = args.output.expanduser()
    summary = provenance | {
        "overall": summarize(rows),
        "by_group": {
            group: summarize([row for row in rows if row["group"] == group])
            for group in sorted({case.group for case in cases})
        },
        "scoring": "Lexical checks only. Inspect raw replies and human checks for semantic review.",
        "latency": "Host CPU text latency after one warmup, excluding TTS, ASR and playback.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({"label": args.label, **summary["overall"], "csv": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
