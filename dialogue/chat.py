"""Try the member-3 text dialogue locally, without a microphone or other modules."""

from __future__ import annotations

import argparse
from pathlib import Path

from core.interfaces import TurnMessage
from .local_llm import LocalLlamaDialogue

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "llm"
PROFILES = {"quality": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            "light": "qwen2.5-0.5b-instruct-q4_k_m.gguf"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="quality", help="Local quality or low-memory model")
    parser.add_argument("--model", type=Path, help="Override the profile's GGUF path")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--question", help="Answer just this question and exit")
    parser.add_argument("--reference", help="Verbalize this supplied answer for --question")
    args = parser.parse_args()
    path = args.model if args.model else MODEL_DIR / PROFILES[args.profile]
    if not path.is_file() or args.threads < 1:
        parser.error(f"Provide at least one CPU thread and an existing model (looked for {path})")
    if args.reference and not args.question:
        parser.error("--reference requires --question")
    model = LocalLlamaDialogue(str(path), n_threads=args.threads, temperature=0.0)
    history = []
    if args.question is None:
        print("输入中文开始对话。回复时按 Ctrl+C 可打断，输入 /new 清空历史，/quit 退出。")
    while True:
        try:
            text = args.question if args.question is not None else input("你 > ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if args.question is None and text == "/quit":
            break
        if args.question is None and text == "/new":
            history.clear()
            continue
        if not text:
            if args.question is not None:
                parser.error("--question must contain some text")
            continue
        stream = model.stream_grounded(history, text, args.reference) if args.reference else model.stream(history, text)
        printed = []
        interrupted = False
        print("助手 > ", end="", flush=True)
        try:
            for chunk in stream:
                print(chunk, end="", flush=True)
                printed.append(chunk)
        except KeyboardInterrupt:
            model.cancel()
            interrupted = True
        finally:
            stream.close()
        print()
        history.append(TurnMessage("user", text))
        history.append(TurnMessage("assistant", "".join(printed), interrupted=interrupted))
        if args.question is not None:
            break


if __name__ == "__main__":
    main()
