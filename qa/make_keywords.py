"""成员 4：把自定义中文唤醒词转成 sherpa-onnx 的 keywords.txt（`qa/make_keywords.py`）。

sherpa-onnx 的 keywords 文件格式（官方文档 kws/index.html）每行一个关键词：

    你 好 小 派 :2 #0.35 @你好小派          ← tokens-type = cjkchar
    n ǐ h ǎo x iǎo p ài @你好小派           ← tokens-type = ppinyin（声母+带调韵母）

- 前面是用空格分隔的**建模单元**，必须逐一出现在模型 `tokens.txt` 里；
- `:数字` 是 boosting score（越大越容易被触发）；
- `#数字` 是 trigger threshold（越小越容易被触发）；
- `@原词` 是原词注释，**拼音类 tokens-type 必须有**（原词不能含空格，用下划线代替）。

支持的 tokens-type：
- `cjkchar`：中文按单字成 token（部分中文 KWS 模型）；
- `ppinyin`：声母 + 带调韵母。本组用的
  `sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01` 就是这种（词表仅 227 个建模单元）；
- `auto`：读 tokens.txt 自动嗅探（默认）。

为什么不能直接把汉字写进 keywords.txt：该模型的建模单元是拼音，汉字根本不在词表里，
上游会把整行判为非法而静默不唤醒——这是最容易被误判成"模型没效果"的坑。

用法：
    python qa/make_keywords.py --tokens ~/models/kws/tokens.txt --words 你好小派 小派小派 \\
        --out ~/models/kws/keywords.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence

# 声母按“两字母优先”排序，保证 zh/ch/sh 先于 z/c/s 匹配
_PINYIN_INITIALS = (
    "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w",
)
_TONE_MARKS = set("āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜü")


def load_tokens(tokens_path: str | Path) -> Dict[str, int]:
    """读取 sherpa-onnx 的 tokens.txt（每行 `token id` 或 `token score`）。"""
    tokens: Dict[str, int] = {}
    path = Path(tokens_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 tokens.txt：{path}")
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        parts = line.split()
        tok = parts[0]
        try:
            tid = int(parts[1]) if len(parts) > 1 else idx
        except ValueError:
            tid = idx
        tokens[tok] = tid
    return tokens


def sniff_tokens_type(tokens: Dict[str, int]) -> str:
    """词表里有带声调的韵母 → ppinyin；否则按 cjkchar 处理。"""
    for tok in tokens:
        if tok and len(tok) <= 4 and all(ch in _TONE_MARKS for ch in tok):
            return "ppinyin"
    return "cjkchar"


def to_cjkchars(word: str) -> List[str]:
    """中文按单字切（`cjkchar`）。"""
    return [ch for ch in word.strip() if not ch.isspace()]


def to_ppinyin(word: str) -> List[str]:
    """中文 → 声母 + 带调韵母（`ppinyin`），零声母音节整体作为一个 token。

    例：你好小派 → n ǐ h ǎo x iǎo p ài
    """
    try:
        from pypinyin import Style, pinyin
    except ImportError as exc:  # pragma: no cover - 环境依赖
        raise ImportError("ppinyin 需要 pypinyin：pip install pypinyin") from exc

    syllables = [
        item[0]
        for item in pinyin(
            word.strip(),
            style=Style.TONE,
            heteronym=False,
            errors=lambda chars: list(chars),  # 非汉字原样保留
        )
    ]
    pieces: List[str] = []
    for syl in syllables:
        if not syl:
            continue
        initial = ""
        for cand in _PINYIN_INITIALS:
            if syl.startswith(cand):
                initial = cand
                break
        final = syl[len(initial):]
        if initial:
            pieces.append(initial)
        if final:
            pieces.append(final)
    return pieces


def build_keyword_line(
    word: str,
    tokens: Dict[str, int],
    tokens_type: str = "cjkchar",
    boost: float | None = 2.0,
    threshold: float | None = 0.35,
) -> str:
    """生成一行 keywords.txt 内容；任何建模单元不在词表里就抛 ValueError。"""
    if tokens_type == "auto":
        tokens_type = sniff_tokens_type(tokens)
    if tokens_type == "cjkchar":
        pieces = to_cjkchars(word)
    elif tokens_type in {"ppinyin", "fpinyin"}:
        pieces = to_ppinyin(word)
    else:
        raise ValueError(
            f"tokens_type={tokens_type} 不支持；本脚本支持 cjkchar / ppinyin，"
            f"bpe 类模型请用官方 sherpa-onnx-cli text2token"
        )
    if not pieces:
        raise ValueError("唤醒词为空")
    missing = [p for p in pieces if p not in tokens]
    if missing:
        raise ValueError(
            f"唤醒词「{word}」的建模单元 {missing} 不在模型 tokens.txt 里；"
            f"请换词，或确认 tokens.txt 与该模型匹配"
            f"（当前词表 {len(tokens)} 个 token，嗅探类型 {sniff_tokens_type(tokens)}）"
        )
    line = " ".join(pieces)
    if boost is not None and boost > 0:
        line += f" :{boost:g}"
    if threshold is not None and threshold > 0:
        line += f" #{threshold:g}"
    if tokens_type in {"ppinyin", "fpinyin"}:
        line += f" @{word.replace(' ', '_')}"   # 拼音类必须有原词注释
    return line


def build_keywords_file(
    words: Sequence[str],
    tokens: Dict[str, int],
    out_path: str | Path,
    tokens_type: str = "auto",
    boost: float | None = 2.0,
    threshold: float | None = 0.35,
) -> List[str]:
    ttype = sniff_tokens_type(tokens) if tokens_type == "auto" else tokens_type
    lines = [build_keyword_line(w, tokens, ttype, boost, threshold) for w in words]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="生成 sherpa-onnx KWS 的 keywords.txt")
    parser.add_argument("--tokens", required=True, help="KWS 模型的 tokens.txt")
    parser.add_argument("--words", nargs="+", required=True, help="唤醒词，如 你好小派")
    parser.add_argument("--tokens-type", default="auto",
                        choices=["auto", "cjkchar", "ppinyin"])
    parser.add_argument("--boost", type=float, default=2.0, help="boosting score，设 0 关闭")
    parser.add_argument("--threshold", type=float, default=0.35, help="触发阈值，越小越灵敏")
    parser.add_argument("--out", default="keywords.txt")
    args = parser.parse_args(argv)

    try:
        tokens = load_tokens(args.tokens)
        lines = build_keywords_file(
            args.words, tokens, args.out,
            tokens_type=args.tokens_type, boost=args.boost, threshold=args.threshold,
        )
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    ttype = sniff_tokens_type(tokens) if args.tokens_type == "auto" else args.tokens_type
    print(f"已写出 {args.out}（{len(lines)} 个唤醒词，token 类型 {ttype}，词表 {len(tokens)} 个）")
    for line in lines:
        print("  " + line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
