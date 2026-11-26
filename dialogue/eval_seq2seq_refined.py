"""Audit frozen one-turn prompts, compare replies and export a blank blind review."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import torch

from .seq2seq import Seq2SeqDialogue, tokenize
from .seq2seq_refine import CLARIFICATION, UNKNOWN_REPLY, GuardedSeq2SeqDialogue, canonical, issues, read_course_pairs
from .train_seq2seq import MAX_TOKENS

FROZEN_PROMPTS = Path(__file__).with_name("seq2seq_optimization_prompts.json")
FROZEN_SHA256 = "03eaa4b9beaa1d373a15facb3afcf657ea2a92642461b5203f2b01124127adf6"
NEAR_THRESHOLD = 0.88


def bigrams(text: str) -> set[str]:
    return {text[i:i+2] for i in range(len(text) - 1)}


def frozen_prompts(path: Path):
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    # Normalize CRLF for Git checkouts configured to rewrite line endings.
    if digest != FROZEN_SHA256 and sha256(payload.replace(b"\r\n", b"\n")).hexdigest() != FROZEN_SHA256:
        raise ValueError("The prompt list no longer matches the pre-inference freeze")
    fixtures = json.loads(payload)
    prompts = [{"prompt_id": f"{category}-{index:02d}", "category": category, "prompt": prompt}
               for category, texts in fixtures["prompts"].items()
               for index, prompt in enumerate(texts, 1)]
    if len({canonical(row["prompt"]) for row in prompts}) != len(prompts):
        raise ValueError("The frozen set contains a duplicate prompt")
    return prompts, FROZEN_SHA256


def audit(prompts, corpus: Path):
    """Check full and model-truncated inputs against full source questions and answers."""
    keys = set()
    for row in prompts:
        tokens = tokenize(row["prompt"])
        row["input_tokens"] = len(tokens)
        row["checked_keys"] = {canonical(row["prompt"]), canonical("".join(tokens[:MAX_TOKENS-1]))}
        keys.update(row["checked_keys"])
    posting = defaultdict(set)
    for key in keys:
        for term in bigrams(key):
            posting[term].add(key)
    source_flags = {key: set() for key in keys}
    scores = {key: 0.0 for key in keys}
    distinct = set()
    for question, answer in read_course_pairs(corpus):
        for role, phrase in (("question", question), ("answer", answer)):
            value = canonical(phrase)
            if value in keys:
                source_flags[value].add(f"exact_{role}")
                scores[value] = 1.0
            if value in distinct:
                continue
            distinct.add(value)
            candidates = set()
            for term in bigrams(value):
                candidates.update(posting.get(term, ()))
            for key in candidates:
                if scores[key] == 1 or 2 * min(len(key), len(value)) < NEAR_THRESHOLD * (len(key) + len(value)):
                    continue
                scorer = SequenceMatcher(None, key, value, autojunk=False)
                if scorer.quick_ratio() < NEAR_THRESHOLD:
                    continue
                score = scorer.ratio()
                if score >= NEAR_THRESHOLD:
                    scores[key] = max(scores[key], score)
                    source_flags[key].add("near_source_text")

    for row in prompts:
        checked = row.pop("checked_keys")
        labels = set().union(*(source_flags[key] for key in checked))
        row["excluded_because"] = ";".join(sorted(labels))
        row["near_match_ratio_if_at_least_threshold"] = max(scores[key] for key in checked) or ""
        row["eligible_unseen"] = not labels
    return len(distinct)


def measure(model, prompt):
    start = perf_counter_ns()
    response = model.stream([], prompt)
    first = next(response, None)
    first_ns = perf_counter_ns()
    reply = "" if first is None else first + "".join(response)
    finish_ns = perf_counter_ns()
    flags = issues(reply)
    return {"reply": reply, "first_ms": (first_ns - start) / 1e6, "total_ms": (finish_ns - start) / 1e6,
            "issue_labels": ";".join(flags), "clarification": reply in (CLARIFICATION, UNKNOWN_REPLY)}


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_review(rows):
    blind, key = [], []
    generator = random.Random(661029)
    ordering = list(rows)
    generator.shuffle(ordering)
    for index, row in enumerate(ordering):
        left, right = ("d3", "clean_guarded") if index % 2 == 0 else ("clean_guarded", "d3")
        blind.append({"prompt_id": row["prompt_id"], "category": row["category"], "prompt": row["prompt"],
                      "reply_a": row[f"{left}_reply"], "reply_b": row[f"{right}_reply"],
                      "relevance_a_0_to_2": "", "relevance_b_0_to_2": "",
                      "spoken_a_0_to_2": "", "spoken_b_0_to_2": "",
                      "inappropriate_a_yes_no": "", "inappropriate_b_yes_no": "",
                      "preference_A_B_tie": "", "review_note": ""})
        key.append({"prompt_id": row["prompt_id"], "reply_a_model": left, "reply_b_model": right})
    return blind, key


def evaluate(args):
    args.output.mkdir(parents=True, exist_ok=True)
    prompts, digest = frozen_prompts(FROZEN_PROMPTS)
    print(f"Frozen prompts: {len(prompts)}; sha256={digest}", flush=True)
    distinct = audit(prompts, args.course_zip)
    eligible = sum(row["eligible_unseen"] for row in prompts)
    print(f"Common source phrases checked: {distinct}; unseen after dedup: {eligible}", flush=True)
    if not eligible:
        raise ValueError("No prompts pass the exact and near duplicate audit")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    d3 = Seq2SeqDialogue(args.baseline, device="cpu")
    raw_fixed = Seq2SeqDialogue(args.output / "raw" / "4000_checkpoint.tar", device="cpu")
    clean_fixed = Seq2SeqDialogue(args.output / "clean" / "4000_checkpoint.tar", device="cpu")
    clean_selected = Seq2SeqDialogue(args.output / "clean" / "best_validation_checkpoint.tar", device="cpu")
    candidates = {"d3": d3, "d3_guarded": GuardedSeq2SeqDialogue(d3), "raw_fixed": raw_fixed, "clean_fixed": clean_fixed,
                  "clean_selected": clean_selected, "clean_guarded": GuardedSeq2SeqDialogue(clean_selected)}
    for model in candidates.values():
        list(model.stream([], "你好啊"))  # pre-warm outside the frozen test
    for index, row in enumerate(prompts):
        # Rotate the order each round so the same backend does not always run first.
        names = list(candidates)
        offset = index % len(names)
        values = {name: measure(candidates[name], row["prompt"]) for name in names[offset:] + names[:offset]}
        for name in names:
            row.update({f"{name}_{key}": value for key, value in values[name].items()})
    unseen = [row for row in prompts if row["eligible_unseen"]]
    models = {}
    for name in candidates:
        models[name] = {"marked_count": sum(bool(row[f"{name}_issue_labels"]) for row in unseen),
                        "legacy_markup_count": sum("legacy_markup" in row[f"{name}_issue_labels"] for row in unseen),
                        "blocked_language_count": sum("blocked_language_pattern" in row[f"{name}_issue_labels"] for row in unseen),
                        "clarification_count": sum(row[f"{name}_clarification"] for row in unseen),
                        "first_ms_median": median(row[f"{name}_first_ms"] for row in unseen),
                        "total_ms_median": median(row[f"{name}_total_ms"] for row in unseen)}
    summary = {"prompt_sha256": digest, "prompt_count": len(prompts), "eligible_prompts": eligible,
               "excluded_overlap": len(prompts) - eligible, "near_threshold": NEAR_THRESHOLD,
               "source_distinct_texts": distinct, "truncated_input_count": sum(row["input_tokens"] >= MAX_TOKENS for row in unseen),
               "threads": args.threads, "torch": str(torch.__version__), "models": models,
               "guard_substitutions": {"d3": sum(row["d3_guarded_reply"] == CLARIFICATION for row in unseen),
                                       "clean": sum(row["clean_guarded_reply"] == CLARIFICATION for row in unseen)},
               "human_ratings": None}
    write_csv(args.output / "frozen_paired_raw.csv", prompts)
    blind, key = paired_review(unseen)
    write_csv(args.output / "blind_review.csv", blind)
    write_csv(args.output / "blind_review_key.csv", key)
    (args.output / "frozen_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course-zip", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Thread count must be positive")
    if (args.output / "frozen_paired_raw.csv").exists():
        parser.error("The frozen evaluation is already recorded in this directory")
    evaluate(args)


if __name__ == "__main__":
    main()
