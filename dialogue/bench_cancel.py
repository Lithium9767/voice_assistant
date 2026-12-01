"""Measure dialogue cancellation separately from audio playback or synthesis."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import threading
from time import perf_counter_ns, sleep

from .local_llm import LocalLlamaDialogue
from core.interfaces import TurnMessage


def probe(model: LocalLlamaDialogue, scenario: str) -> dict:
    old_text = "用两句话介绍春天的公园和大家喜欢做的事情。"
    old = model.stream([], old_text)
    initial = next((chunk for chunk in old if chunk.strip()), "")
    if not initial:
        raise RuntimeError("Old turn did not emit text before the interruption")
    started = threading.Event()
    pending = {}

    def pull_one():
        started.set()
        try:
            pending["chunk"] = next(old, "")
        except Exception as exc:
            pending["error"] = exc
        finally:
            pending["end"] = perf_counter_ns()

    worker = None
    if scenario == "concurrent_next":
        worker = threading.Thread(target=pull_one, daemon=True)
        worker.start()
        if not started.wait(timeout=5):
            raise RuntimeError("Old reader did not start")
        sleep(0.001)

    begin = perf_counter_ns()
    model.cancel()
    cancel_done = perf_counter_ns()
    history = [TurnMessage("user", old_text), TurnMessage("assistant", initial, interrupted=True)]
    new = model.stream(history, "换个话题，给我一句温暖的问候。")
    try:
        first_new = next((chunk for chunk in new if chunk.strip()), "")
        first_time = perf_counter_ns()
        if worker is not None:
            worker.join(timeout=10)
            if worker.is_alive():
                raise RuntimeError("Old reader blocked a new turn")
            if "error" in pending:
                raise pending["error"]
        stale = list(old)
    finally:
        new.close()
        if worker is None or not worker.is_alive():
            old.close()
    return {
        "scenario": scenario,
        "cancel_call_ms": round((cancel_done - begin) / 1e6, 4),
        "new_first_text_ms": round((first_time - cancel_done) / 1e6, 2),
        # A next() already in flight when cancel() is called is recorded
        # separately from attempts made only after cancellation returned.
        "pending_text_after_cancel": bool(pending.get("chunk") and pending["end"] > cancel_done),
        "stale_nonempty_chunks": sum(bool(chunk.strip()) for chunk in stale),
        "new_turn_nonempty": bool(first_new),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=10, help="Trials per scenario")
    args = parser.parse_args()
    if not args.model.is_file() or min(args.threads, args.repeats) < 1:
        parser.error("An existing GGUF, positive thread count and repeats are required")
    model = LocalLlamaDialogue(str(args.model), n_threads=args.threads, temperature=0.0)
    rows = []
    for index in range(args.repeats):
        for scenario in ("suspended", "concurrent_next"):
            rows.append({"model": args.model.name, "trial": index + 1, **probe(model, scenario)})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    failures = sum(bool(row["stale_nonempty_chunks"] or row["pending_text_after_cancel"] or
                        not row["new_turn_nonempty"]) for row in rows)
    print(f"Cancellation checks: {len(rows)-failures}/{len(rows)} passed. CSV: {args.output}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
