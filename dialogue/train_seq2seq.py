"""Train the course Seq2Seq on the Qingyun raw pairs from chatbot.zip."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from io import TextIOWrapper
import json
import math
from pathlib import Path
import random
from time import perf_counter
from zipfile import ZipFile

import torch
from torch import nn
from torch.nn import functional as F

from .seq2seq import DEFAULT_CONFIG, EOS, PAD, SOS, SPECIAL_TOKENS, make_model, tokenize
from .compact_seq2seq import share_equal_embedding

QINGYUN_PATH = "chatbot/corpus/raw_data/qingyun.csv"
MAX_TOKENS = 10
MIN_COUNT = 3


def prepare(corpus: Path):
    counts = Counter()
    raw_pairs = []
    with ZipFile(corpus) as archive, TextIOWrapper(archive.open(QINGYUN_PATH), encoding="utf-8-sig") as reader:
        for line in reader:
            row = line.rstrip("\r\n").split("|")
            if len(row) != 2:
                continue
            question, answer = map(tokenize, row)
            if 0 < len(question) < MAX_TOKENS and 0 < len(answer) < MAX_TOKENS:
                counts.update(question)
                counts.update(answer)
                raw_pairs.append((question, answer))

    tokens = [*SPECIAL_TOKENS, *(word for word, count in counts.items()
                                 if count >= MIN_COUNT and word not in SPECIAL_TOKENS)]
    word_ids = {word: index for index, word in enumerate(tokens)}
    pairs = []
    for question, answer in raw_pairs:
        if all(word in word_ids for word in question + answer):
            pairs.append(([word_ids[word] for word in question] + [EOS],
                          [word_ids[word] for word in answer] + [EOS]))
    vocabulary = {"tokenizer": "jieba", "tokens": tokens}
    if not pairs:
        raise ValueError(f"No usable Qingyun pairs in {corpus}")
    return pairs, vocabulary


def train_batch(encoder, decoder, optimizers, pairs, device):
    questions, answers = zip(*sorted(pairs, key=lambda pair: len(pair[0]), reverse=True))
    lengths = torch.tensor([len(sequence) for sequence in questions], device="cpu")

    def batch(sequences):
        tensors = [torch.tensor(sequence) for sequence in sequences]
        return nn.utils.rnn.pad_sequence(tensors, padding_value=PAD).to(device)

    inputs = batch(questions)
    targets = batch(answers)
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    encoder_outputs, hidden = encoder(inputs, lengths)
    decoder_inputs = torch.cat((torch.full_like(targets[:1], SOS), targets[:-1]))
    logits, _ = decoder(decoder_inputs, hidden[:decoder.n_layers].contiguous(), encoder_outputs)
    losses = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=PAD,
                             reduction="none").view_as(targets)
    counts = targets.ne(PAD).sum(dim=1)
    # The original optimizer minimizes the sum of the masked step means.
    loss = (losses.sum(dim=1) / counts).sum()
    loss.backward()
    nn.utils.clip_grad_norm_(encoder.parameters(), 50.0)
    nn.utils.clip_grad_norm_(decoder.parameters(), 50.0)
    for optimizer in optimizers:
        optimizer.step()
    return (losses.sum() / counts.sum()).detach().item()


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(item) for item in value)
    return value


def save_torch(value, path: Path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=3024)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    for name in ("steps", "batch_size", "save_every", "log_every", "cpu_threads"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was selected but is unavailable")
    torch.set_num_threads(args.cpu_threads)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    sampler = random.Random(args.seed)
    config = DEFAULT_CONFIG.copy()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output / f"{args.steps}_checkpoint.tar"
    resume_path = args.output / "resume_checkpoint.tar"
    if checkpoint_path.exists():
        parser.error(f"Deployment checkpoint already exists: {checkpoint_path}")
    if resume_path.exists() and args.resume is None:
        parser.error(f"Resume state already exists: {resume_path}; pass --resume or use a new output directory")

    with args.course_zip.open("rb") as file:
        source_hash = sha256(file.read()).hexdigest()
    started = perf_counter()
    print(f"Preparing Qingyun with jieba; device={device}; source_sha256={source_hash}", flush=True)
    pairs, vocabulary = prepare(args.course_zip)
    vocab_path = args.output / "voc.json"
    print(f"Usable pairs={len(pairs)}; vocabulary={len(vocabulary['tokens'])}; "
          f"preparation={perf_counter() - started:.1f}s", flush=True)

    encoder, decoder = make_model(len(vocabulary["tokens"]), config)
    encoder.to(device).train()
    decoder.to(device).train()
    optimizers = (torch.optim.Adam(encoder.parameters(), lr=0.0001, fused=device.type == "cuda"),
                  torch.optim.Adam(decoder.parameters(), lr=0.0005, fused=device.type == "cuda"))
    iteration = 0
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (resume["source_sha256"], resume["config"], resume["vocabulary"], resume["batch_size"]) != (
                source_hash, config, vocabulary, args.batch_size):
            parser.error("Resume checkpoint does not match this corpus, vocabulary, configuration or batch size")
        iteration = resume["iteration"]
        if iteration >= args.steps:
            parser.error("Requested steps must exceed the resume checkpoint iteration")
        encoder.load_state_dict(resume["en"])
        decoder.load_state_dict(resume["de"])
        for optimizer, key in zip(optimizers, ("en_opt", "de_opt")):
            optimizer.load_state_dict(resume[key])
        sampler.setstate(resume["sampler_state"])
        torch.set_rng_state(resume["torch_rng"])
        if device.type == "cuda" and resume["cuda_rng"] is not None:
            torch.cuda.set_rng_state(resume["cuda_rng"], device=device)
        print(f"Resuming after step {iteration} from {args.resume}", flush=True)

    temporary_vocab_path = vocab_path.with_suffix(".json.tmp")
    temporary_vocab_path.write_text(json.dumps(vocabulary, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary_vocab_path.replace(vocab_path)

    first_step = iteration + 1
    training_started = perf_counter()
    window = []
    for step in range(first_step, args.steps + 1):
        sample = sampler.choices(pairs, k=args.batch_size)
        loss = train_batch(encoder, decoder, optimizers, sample, device)
        if not math.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss}")
        window.append(loss)
        if step == first_step or step % args.log_every == 0 or step == args.steps:
            elapsed = perf_counter() - training_started
            rate = (step - first_step + 1) / max(elapsed, 1e-6)
            print(f"Step {step}/{args.steps}; token NLL={sum(window) / len(window):.4f}; "
                  f"{rate:.2f} steps/s; elapsed={elapsed:.1f}s; ETA={(args.steps - step) / rate:.1f}s", flush=True)
            window.clear()
        if step % args.save_every == 0 or step == args.steps:
            checkpoint = {"iteration": step, "loss": loss, "config": config,
                          "vocabulary": vocabulary, "source_sha256": source_hash,
                          "batch_size": args.batch_size, "pair_count": len(pairs),
                          "max_tokens": MAX_TOKENS, "training_seconds": perf_counter() - training_started,
                          "en": cpu_tree(encoder.state_dict()), "de": cpu_tree(decoder.state_dict())}
            share_equal_embedding(checkpoint)
            if step == args.steps:
                save_torch(checkpoint, checkpoint_path)
            checkpoint.update({"en_opt": cpu_tree(optimizers[0].state_dict()),
                               "de_opt": cpu_tree(optimizers[1].state_dict()),
                               "sampler_state": sampler.getstate(), "torch_rng": torch.get_rng_state(),
                               "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None})
            save_torch(checkpoint, resume_path)

    print(f"Deployment files: {checkpoint_path}; {vocab_path}", flush=True)


if __name__ == "__main__":
    main()
