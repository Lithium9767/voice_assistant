"""Try the member-3 text dialogue locally, without a microphone or other modules."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

from core.interfaces import TurnMessage
from .profiles import MODELS, open_profile

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "llm"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=MODELS, default="quality", help="Local quality or low-memory model")
    parser.add_argument("--model", type=Path, help="Override the profile's GGUF path")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--native-server", type=Path, help="Path to a local llama-server executable for CPU inference")
    parser.add_argument("--context-size", type=int, help="Native server context size in tokens (default 2048)")
    parser.add_argument("--question", help="Answer just this question and exit")
    parser.add_argument("--reference", help="Verbalize this supplied answer for --question")
    args = parser.parse_args()
    path = args.model if args.model else MODEL_DIR / MODELS[args.profile]
    if not path.is_file() or args.threads < 1:
        parser.error(f"Provide at least one CPU thread and an existing model (looked for {path})")
    if args.question is not None and not args.question.strip():
        parser.error("--question must contain some text")
    if args.reference and not args.question:
        parser.error("--reference requires --question")
    if args.native_server:
        if not args.native_server.is_file():
            parser.error(f"llama-server executable not found: {args.native_server}")
        if args.context_size is not None and args.context_size <= 160:
            parser.error("--context-size must leave room for the 96 generated tokens and the prompt")
        if args.model is None:
            parser.error("--native-server requires an explicit --model GGUF")
        from .native_dialogue import open_native_dialogue

        service = open_native_dialogue(path, executable=args.native_server, n_threads=args.threads,
                                       n_ctx=args.context_size if args.context_size is not None else 2048)
    else:
        if args.context_size is not None:
            parser.error("--context-size requires --native-server")
        service = nullcontext(open_profile(str(path), args.profile, n_threads=args.threads, temperature=0.0))
    with service as model:
        _chat_loop(model, args.question, args.reference)


def _chat_loop(model, question, reference):
    history = []
    if question is None:
        print("输入中文开始对话。回复时按 Ctrl+C 可打断，输入 /new 清空历史，/quit 退出。")
    while True:
        try:
            text = question if question is not None else input("你 > ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if question is None and text == "/quit":
            break
        if question is None and text == "/new":
            history.clear()
            continue
        if not text:
            continue
        stream = model.stream_grounded(history, text, reference) if reference else model.stream(history, text)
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
        if question is not None:
            break


if __name__ == "__main__":
    main()
