"""Benchmark a single native CPU model on recorded interruption prompts.

Example: python -m dialogue.phase2_bench --server ./llama-server --model model.gguf
         --tag qwen3-0.6b-q4 --output results/phase2-06.jsonl --rounds 2 --cache both

Both arms replay the previous user prompt with one generated token outside the timer.
The measured turn uses identical messages with cache_prompt disabled/enabled. Cold
refers to the prompt KV only. Model loading, ASR, TTS audio and playback are excluded.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

from core.interfaces import TurnMessage
from core.sentence_splitter import StreamingSentenceSplitter
from .bench_dialogue import DEFAULT_CASES, check_format, load_cases
from .native_dialogue import _messages, open_native_dialogue
from .spoken_output import _spoken_chunks


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def server_memory(pid, *, proc=Path("/proc")):
    """Kernel measurements for the server PID only. VmHWM is process-lifetime peak RSS."""
    result = {"vmrss_kib": None, "vmhwm_kib": None}
    if pid is None:
        return result
    try:
        lines = (proc / str(pid) / "status").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return result
    for line in lines:
        parts = line.split()
        if len(parts) == 3 and parts[0] in ("VmRSS:", "VmHWM:") and parts[2] == "kB" and parts[1].isdecimal():
            result[parts[0][:-1].lower() + "_kib"] = int(parts[1])
    return result


def schedule(cases, rounds, cache):
    for repeat in range(rounds):
        indices = range(len(cases)) if repeat % 2 == 0 else reversed(range(len(cases)))
        for index in indices:
            arms = ("cold", "warm") if (index + repeat) % 2 == 0 else ("warm", "cold")
            for arm in arms if cache == "both" else (cache,):
                yield repeat + 1, cases[index], arm


def measure(service, case, cache, *, prompt_budget, seed):
    turns = [TurnMessage(**entry) for entry in case.history]
    messages = _messages(turns, case.prompt, prompt_budget=prompt_budget)
    if len(messages) < 4 or messages[-3]["role"] != "user" or messages[-2]["role"] != "assistant":
        raise ValueError(f"{case.id}: the retained history has no complete prior exchange.")
    # Never prime with the scripted last assistant answer or with the measured question.
    with closing(service.raw_completion(messages[:-2], cache_prompt=False, seed=seed, max_tokens=1)) as prior:
        for _ in prior:
            pass
    before = server_memory(service.server_pid)
    splitter = StreamingSentenceSplitter()
    raw, spoken = [], []
    first_text = first_tts_ms = first_chunk = None
    stats = {}
    start = perf_counter()

    def elapsed():
        return round((perf_counter() - start) * 1000, 3)

    def observe(stream):
        nonlocal first_text
        for chunk in stream:
            if first_text is None and chunk.strip():
                first_text = elapsed()
            raw.append(chunk)
            yield chunk

    with closing(service.raw_completion(messages, cache_prompt=cache == "warm", seed=seed, stats=stats)) as stream:
        observed = observe(stream)
        for chunk in _spoken_chunks(observed):
            spoken.append(chunk)
            ready = splitter.feed(chunk)
            if ready and first_chunk is None:
                first_tts_ms, first_chunk = elapsed(), ready[0]
        tail = splitter.flush()
        if tail and first_chunk is None:
            first_tts_ms, first_chunk = elapsed(), tail[0]
        # The speech formatter caps output to two sentences. Drain the actual
        # model response so token accounting and cache setup are not truncated.
        for _ in observed:
            pass
    total = elapsed()
    usage, timings = stats.get("usage", {}), stats.get("timings", {})
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = timings.get("cache_n")
    if cache == "cold" and cached is not None and cached != 0:
        raise RuntimeError(f"{case.id}: server reports {cached} cached tokens with cache_prompt=false.")
    answer = "".join(spoken).strip()
    wire = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "case_id": case.id, "cache": cache, "cached_prompt_tokens": cached,
        "cache_hit_observed": None if cached is None else cached > 0,
        "messages_sha256": sha256(wire).hexdigest(), "prompt": case.prompt,
        "ttft_ms": first_text, "first_tts_text_ms": first_tts_ms, "first_tts_text": first_chunk,
        "total_ms": total, "reply": answer, "raw_model_text": "".join(raw),
        **check_format(answer), "human_check": case.human_check, "human_review": None,
        "server_memory_before": before, "server_memory_after": server_memory(service.server_pid),
        "server_response": stats,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tag", required=True, help="Human-readable model and quantization label.")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file. Existing files are preserved.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--case-id", action="append", help="Optional case ID, repeatable for a smoke test.")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--cache", choices=("both", "cold", "warm"), default="both")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--threads-batch", type=int)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=4453)
    parser.add_argument("--startup-timeout", type=float, default=180)
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    cases = load_cases(args.cases)
    if args.case_id:
        if missing := set(args.case_id) - {case.id for case in cases}:
            parser.error(f"Unknown --case-id: {sorted(missing)}")
        cases = [case for case in cases if case.id in args.case_id]
    model, server = args.model.resolve(strict=True), args.server.resolve(strict=True)
    settings = {
        "tag": args.tag, "model": model.name, "model_bytes": model.stat().st_size, "model_sha256": file_sha256(model),
        "server": server.name, "server_sha256": file_sha256(server), "case_file_sha256": file_sha256(args.cases),
        "seed": args.seed, "temperature": 0, "thinking": False, "gpu_layers": 0, "parallel_slots": 1,
        "ctx": args.ctx, "max_tokens": args.max_tokens, "threads": args.threads, "batch_size": args.batch_size,
        "threads_batch": args.threads if args.threads_batch is None else args.threads_batch,
        "rounds": args.rounds, "cache": args.cache, "cases": [case.id for case in cases],
        "platform": platform.platform(), "machine": platform.machine(), "python": sys.version.split()[0],
        "mode": "raw native chat completion; speech formatting only; one-token previous-turn prime in both arms",
        "rss_scope": "server PID /proc/status in KiB; VmHWM is cumulative since server launch",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        def record(data):
            output.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()

        record({"type": "settings", **settings})
        count = 0
        with open_native_dialogue(model, executable=server, n_threads=args.threads,
                                  n_threads_batch=args.threads_batch, n_ctx=args.ctx,
                                  max_tokens=args.max_tokens, startup_timeout=args.startup_timeout,
                                  batch_size=args.batch_size) as service:
            for repeat, case, cache in schedule(cases, args.rounds, args.cache):
                row = measure(service, case, cache, prompt_budget=args.ctx - args.max_tokens, seed=args.seed)
                record({"type": "result", "tag": args.tag, "round": repeat, **row})
                count += 1
                print(f"{repeat} {case.id} {cache}: {row['ttft_ms']} ms, {row['cached_prompt_tokens']} cached tokens",
                      flush=True)
        record({"type": "complete", "rows": count})


if __name__ == "__main__":
    main()
