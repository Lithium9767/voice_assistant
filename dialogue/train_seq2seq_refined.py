"""Retrain a matched raw/clean course Seq2Seq pair with grouped heldout data."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import file_digest
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .seq2seq import DEFAULT_CONFIG, EOS, PAD, SOS, SPECIAL_TOKENS, make_model, tokenize
from .seq2seq_refine import canonical, issues, read_course_pairs, split_name
from .train_seq2seq import MAX_TOKENS, MIN_COUNT, cpu_tree, save_torch, train_batch


def prepare(corpus: Path):
    """Use one train-only vocabulary and keep raw/clean sampling pools separate."""
    before = Counter()
    removed = Counter()
    train_counts = Counter()
    pairs = {name: [] for name in ("train", "validation", "test")}
    groups = {name: set() for name in pairs}
    seen = set()
    for question, answer in read_course_pairs(corpus):
        q_key, a_key = canonical(question), canonical(answer)
        if not q_key or not a_key:
            before["nonverbal_rows"] += 1
            continue
        pair_key = (q_key, a_key)
        if pair_key in seen:
            before["duplicate_pairs"] += 1
            continue
        seen.add(pair_key)
        q_tokens, a_tokens = tokenize(question), tokenize(answer)
        if not 0 < len(q_tokens) < MAX_TOKENS or not 0 < len(a_tokens) < MAX_TOKENS:
            before["length_excluded"] += 1
            continue
        split = split_name(q_key)
        flags = {*issues(question), *issues(answer)}
        before[split] += 1
        groups[split].add(q_key)
        if split == "train":
            train_counts.update(q_tokens)
            train_counts.update(a_tokens)
        pairs[split].append((q_tokens, a_tokens, flags))
    assert not groups["train"] & (groups["validation"] | groups["test"])
    assert not groups["validation"] & groups["test"]

    tokens = [*SPECIAL_TOKENS, *(word for word, count in train_counts.items()
                                 if count >= MIN_COUNT and word not in SPECIAL_TOKENS)]
    ids = {word: index for index, word in enumerate(tokens)}
    data = {name: [] for name in ("raw", "clean", "validation", "test")}
    for split, rows in pairs.items():
        for question, answer, flags in rows:
            terms = question + answer
            if any(term not in ids for term in terms):
                removed[f"{split}_oov_pair"] += 1
                continue
            encoded = ([ids[word] for word in question] + [EOS], [ids[word] for word in answer] + [EOS])
            if split == "train":
                data["raw"].append(encoded)
                if flags:
                    removed.update(flags)
                else:
                    data["clean"].append(encoded)
            elif not flags:
                data[split].append(encoded)
            else:
                removed[f"{split}_flagged_pair"] += 1
    if any(not dataset for dataset in data.values()):
        raise ValueError("All training and evaluation pools must contain pairs")
    summary = {"before_vocabulary_filter": dict(before), "removed_after_split": dict(removed),
               "question_groups": {name: len(keys) for name, keys in groups.items()},
               "question_group_overlap": 0, "usable_pairs": {name: len(rows) for name, rows in data.items()},
               "vocab_size": len(tokens)}
    return data, {"tokenizer": "jieba", "tokens": tokens}, summary


@torch.inference_mode()
def diagnostics(encoder, decoder, data, device, batch_size=32):
    """Common clean references, teacher-forced token NLL and top-1 diagnostics."""
    encoder.eval()
    decoder.eval()
    nll = 0.0
    correct = 0
    count = 0
    for start in range(0, len(data), batch_size):
        questions, answers = zip(*sorted(data[start:start+batch_size], key=lambda pair: len(pair[0]), reverse=True))
        lengths = torch.tensor([len(item) for item in questions], device="cpu")

        def pack(sequences):
            return nn.utils.rnn.pad_sequence([torch.tensor(item) for item in sequences], padding_value=PAD).to(device)

        code, hidden = encoder(pack(questions), lengths)
        target = pack(answers)
        request = torch.cat((torch.full_like(target[:1], SOS), target[:-1]))
        logits, _ = decoder(request, hidden[:decoder.n_layers].contiguous(), code)
        nll += F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=PAD, reduction="sum").item()
        mask = target.ne(PAD)
        correct += (logits.argmax(dim=-1).eq(target) & mask).sum().item()
        count += mask.sum().item()
    encoder.train()
    decoder.train()
    return {"pairs": len(data), "tokens": count, "nll": nll / count, "top1_accuracy": correct / count}


def configure(device, seed, threads):
    torch.set_num_threads(threads)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)


def train(name, dataset, vocabulary, args, device, archive_digest):
    configure(device, args.seed, args.cpu_threads)
    encoder, decoder = make_model(len(vocabulary["tokens"]), DEFAULT_CONFIG)
    encoder.to(device).train()
    decoder.to(device).train()
    optimizers = (torch.optim.Adam(encoder.parameters(), lr=0.0001, fused=device.type == "cuda"),
                  torch.optim.Adam(decoder.parameters(), lr=0.0005, fused=device.type == "cuda"))
    sampler = random.Random(args.seed)
    validation = random.Random(args.seed + 1).sample(dataset["validation"], min(1024, len(dataset["validation"])))
    output = args.output / name
    output.mkdir()
    (output / "voc.json").write_text(json.dumps(vocabulary, ensure_ascii=False) + "\n", encoding="utf-8")
    validations = []
    best_score = math.inf
    window = []
    started = perf_counter()
    for step in range(1, args.steps + 1):
        batch = sampler.choices(dataset[name], k=args.batch_size)
        loss = train_batch(encoder, decoder, optimizers, batch, device)
        if not math.isfinite(loss):
            raise RuntimeError(f"Non-finite loss in {name} at step {step}")
        window.append(loss)
        if step % args.validate_every == 0 or step == args.steps:
            elapsed = perf_counter() - started
            val = diagnostics(encoder, decoder, validation, device)
            validations.append({"step": step, **val})
            print(f"{name} {step}/{args.steps}; train NLL={sum(window)/len(window):.4f}; "
                  f"validation NLL={val['nll']:.4f}; elapsed={elapsed:.1f}s", flush=True)
            window.clear()
            improved = val["nll"] < best_score
            if improved or step == args.steps:
                # Keep one CPU tensor shared by both state dicts for deployment size.
                en_state = cpu_tree(encoder.state_dict())
                de_state = cpu_tree(decoder.state_dict())
                de_state["embedding.weight"] = en_state["embedding.weight"]
                state = {"iteration": step, "loss": loss, "config": DEFAULT_CONFIG,
                         "vocabulary": vocabulary, "source_sha256": archive_digest,
                         "batch_size": args.batch_size, "pair_count": len(dataset[name]),
                         "max_tokens": MAX_TOKENS, "training_seconds": perf_counter() - started,
                         "arm": name, "seed": args.seed, "validation": val, "en": en_state, "de": de_state}
                if improved:
                    best_score = val["nll"]
                    save_torch(state, output / "best_validation_checkpoint.tar")
                if step == args.steps:
                    save_torch(state, output / f"{step}_checkpoint.tar")
    best_path = output / "best_validation_checkpoint.tar"
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    encoder.load_state_dict(best["en"])
    decoder.load_state_dict(best["de"])
    result = {"validation": validations, "fixed_end_test": None, "selected_step": best["iteration"],
              "selected_test": diagnostics(encoder, decoder, dataset["test"], device)}
    fixed = torch.load(output / f"{args.steps}_checkpoint.tar", map_location="cpu", weights_only=True)
    encoder.load_state_dict(fixed["en"])
    decoder.load_state_dict(fixed["de"])
    result["fixed_end_test"] = diagnostics(encoder, decoder, dataset["test"], device)
    (output / "training_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{name} selected step {best['iteration']}, test NLL={result['selected_test']['nll']:.4f}; "
          f"fixed-end test NLL={result['fixed_end_test']['nll']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=3024)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.validate_every, args.cpu_threads) < 1:
        parser.error("Steps, cadence, thread and batch counts must be positive")
    if any((args.output / arm).exists() for arm in ("raw", "clean")):
        parser.error("Output already contains an experiment; use a separate directory")
    args.output.mkdir(parents=True, exist_ok=True)
    with args.course_zip.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    print(f"Preparing source {digest}", flush=True)
    dataset, vocabulary, summary = prepare(args.course_zip)
    (args.output / "corpus_split.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)
    device = torch.device(args.device)
    for name in ("clean", "raw"):
        train(name, dataset, vocabulary, args, device, digest)


if __name__ == "__main__":
    main()
