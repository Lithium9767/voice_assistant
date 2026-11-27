"""Benchmark interrupted Chinese conversations without an audio device.

From the repository root:
    python -m dialogue.bench_dialogue --validate-only
    python -m dialogue.bench_dialogue --backend qwen --model ~/models/llm/model.gguf
    python -m dialogue.bench_dialogue --backend seq2seq --model checkpoint.tar --voc voc.json
    python -m dialogue.bench_dialogue --backend seq2seq --model checkpoint.tar --beam-width 4

TTFT means time until the first non-whitespace text arrives at the dialogue
interface. Beam decoding can finish searching before emitting its first chunk.
The TTS timing ends at text handoff and excludes synthesis and playback.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.interfaces import Dialogue

DEFAULT_CASES = Path(__file__).with_name("interruption_cases.json")
DEFAULT_OUTPUT = Path("outputs/dialogue/interruptions.csv")
INTERRUPTION_MARKERS = ("【被用户打断】", "【尚未出声即被用户打断】")
SENTENCE_END = re.compile(r"[。！？!?]+|(?<!\d)\.|\.(?!\d)")
MARKDOWN = re.compile(
    r"`|\*\*|__|~~|(?<!\*)\*[^*\n]+\*(?!\*)|\[[^\]\n]+\]\([^)]+\)"
    r"|^[ \t]*(?:#{1,6}|[>+*-]|\d+[.)])(?=\s)",
    re.MULTILINE,
)


@dataclass(frozen=True)
class Case:
    id: str
    history: list[dict]
    prompt: str
    human_check: str


def require_text(obj: dict, key: str, context: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: {key} must be nonempty text")
    return value


def load_cases(path: Path) -> list[Case]:
    with path.open(encoding="utf-8") as source:
        raw_cases = json.load(source)
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("The case file must contain a nonempty array")

    cases = []
    ids = set()
    for index, raw in enumerate(raw_cases, 1):
        if not isinstance(raw, dict):
            raise ValueError(f"Case {index} must be an object")
        case_id = require_text(raw, "id", f"Case {index}")
        if case_id in ids:
            raise ValueError(f"Duplicate case ID: {case_id}")
        ids.add(case_id)

        history = raw.get("history")
        if not isinstance(history, list) or len(history) < 4 or len(history) % 2:
            raise ValueError(f"{case_id}: history needs at least two user/assistant pairs")
        turns = []
        for turn_index, item in enumerate(history):
            context = f"{case_id}, history turn {turn_index + 1}"
            role = "user" if turn_index % 2 == 0 else "assistant"
            if not isinstance(item, dict) or item.get("role") != role:
                raise ValueError(f"{context}: expected role {role}")
            content = require_text(item, "content", context)
            interrupted = item.get("interrupted", False)
            if not isinstance(interrupted, bool) or (interrupted and role != "assistant"):
                raise ValueError(f"{context}: only an assistant turn can be interrupted")
            if interrupted != any(content.endswith(marker) for marker in INTERRUPTION_MARKERS):
                raise ValueError(f"{context}: interruption marker and flag disagree")
            turns.append({"role": role, "content": content, "interrupted": interrupted})
        if not turns[-1]["interrupted"]:
            raise ValueError(f"{case_id}: final history turn must be interrupted")

        cases.append(Case(
            id=case_id,
            history=turns,
            prompt=require_text(raw, "prompt", case_id),
            human_check=require_text(raw, "human_check", case_id),
        ))
    return cases


def check_format(reply: str) -> dict:
    sentence_count = sum(
        bool(part.strip(' \t\r\n\"\'“”‘’()（）[]【】'))
        for part in SENTENCE_END.split(reply)
    )
    has_markdown = bool(MARKDOWN.search(reply))
    has_marker = any(marker in reply for marker in INTERRUPTION_MARKERS)
    return {
        "sentence_count": sentence_count,
        "has_markdown": has_markdown,
        "has_interruption_marker": has_marker,
        "format_pass": 1 <= sentence_count <= 2 and not has_markdown and not has_marker,
    }


def measure_case(model: Dialogue, case: Case) -> dict:
    from core.interfaces import TurnMessage
    from core.sentence_splitter import StreamingSentenceSplitter

    history = [TurnMessage(**turn) for turn in case.history]
    splitter = StreamingSentenceSplitter()
    chunks = []
    ttft_ms = None
    first_tts_text_ms = None

    start = perf_counter()
    for delta in model.stream(history, case.prompt):
        now_ms = (perf_counter() - start) * 1000
        if ttft_ms is None and delta.strip():
            ttft_ms = now_ms
        if first_tts_text_ms is None and splitter.feed(delta):
            first_tts_text_ms = now_ms
        chunks.append(delta)
    total_ms = (perf_counter() - start) * 1000
    if first_tts_text_ms is None and splitter.flush():
        first_tts_text_ms = total_ms

    reply = "".join(chunks).strip()
    return {
        "case_id": case.id,
        "prompt": case.prompt,
        "reply": reply,
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "first_tts_text_ms": round(first_tts_text_ms, 2) if first_tts_text_ms is not None else None,
        "total_ms": round(total_ms, 2),
        **check_format(reply),
        "human_check": case.human_check,
        "human_review": "",
    }


def open_model(args: argparse.Namespace) -> Dialogue:
    if args.backend == "seq2seq":
        import torch

        from dialogue.seq2seq import Seq2SeqDialogue

        torch.set_num_threads(args.threads)
        return Seq2SeqDialogue(
            checkpoint_path=args.model,
            vocab_path=args.voc,
            device="cpu",
            beam_width=args.beam_width,
        )

    from dialogue.profiles import open_profile

    return open_profile(
        str(args.model), getattr(args, "profile", None) or "quality", n_threads=args.threads, temperature=args.temperature,
        max_tokens=args.max_tokens, warmup=False,
    )


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES, help="interruption case JSON")
    parser.add_argument("--validate-only", action="store_true", help="validate cases without loading a model")
    parser.add_argument("--backend", choices=("qwen", "seq2seq"), default="qwen")
    parser.add_argument("--profile", choices=("quality", "light"), help="Qwen prompt and decoding preset")
    parser.add_argument("--model", type=Path, help="GGUF for Qwen, checkpoint archive for Seq2Seq")
    parser.add_argument("--voc", type=Path, help="optional external Seq2Seq vocabulary JSON")
    parser.add_argument("--threads", type=positive_int, default=4, help="CPU threads")
    parser.add_argument("--beam-width", type=positive_int, default=1, help="Seq2Seq beam width (1 = greedy)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Qwen generation temperature")
    parser.add_argument("--max-tokens", type=positive_int, default=80, help="Qwen generation limit")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="benchmark CSV to write")
    args = parser.parse_args()

    try:
        cases = load_cases(args.cases.expanduser())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.validate_only:
        print(f"Validated {len(cases)} interruption cases: {args.cases}")
        return

    if args.model is None:
        parser.error("--model is required for inference")
    args.model = args.model.expanduser()
    if not args.model.is_file():
        parser.error(f"model file does not exist: {args.model}")
    if args.voc is not None:
        args.voc = args.voc.expanduser()
        if args.backend != "seq2seq" or not args.voc.is_file():
            parser.error("--voc must be an existing vocabulary file for the seq2seq backend")

    model = open_model(args)
    # Run one untimed turn for both backends, then measure responses separately.
    for _ in model.stream([], "你好"):
        pass
    rows = []
    for case in cases:
        row = measure_case(model, case)
        rows.append({
            "backend": args.backend,
            "profile": args.profile or "",
            "model": args.model.name,
            "threads": args.threads,
            "beam_width": args.beam_width if args.backend == "seq2seq" else "",
            "temperature": args.temperature if args.backend == "qwen" else "",
            "max_tokens": args.max_tokens if args.backend == "qwen" else "",
            **row,
        })
        print(
            f"{case.id}: TTFT={row['ttft_ms']} ms, "
            f"total={row['total_ms']} ms, format={row['format_pass']}",
            flush=True,
        )

    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    first_text_times = [row["ttft_ms"] for row in rows if row["ttft_ms"] is not None]
    if first_text_times:
        print(f"Median TTFT: {median(first_text_times):.2f} ms ({len(first_text_times)}/{len(rows)} replies)")
    print(f"Wrote {len(rows)} cases to {output}. Topic and context quality require human review.")


if __name__ == "__main__":
    main()
