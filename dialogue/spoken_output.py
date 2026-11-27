"""Format local model text for incremental speech synthesis."""

from __future__ import annotations

import re
from typing import Iterator

INTERRUPTED_MARKERS = ("【尚未出声即被用户打断】", "【被用户打断】")
_EMOJI = re.compile(r"[\U0001f1e6-\U0001f1ff\U0001f300-\U0001faff\u2600-\u27bf\ufe0e\ufe0f\u200d]")


def _visible_chunks(deltas: Iterator[str]) -> Iterator[str]:
    """Hide a model reasoning block even when the tag spans native token deltas."""
    tag = "<think>"
    pending = ""
    for delta in deltas:
        pending += delta
        while pending:
            if "<" not in pending:
                if tag == "<think>":
                    yield pending
                pending = ""
                break
            index = pending.find(tag)
            if index >= 0:
                if tag == "<think>" and index:
                    yield pending[:index]
                pending = pending[index + len(tag):]
                tag = "</think>" if tag == "<think>" else "<think>"
                continue
            # Retain only a suffix that might still grow into a tag.
            keep = next((n for n in range(min(len(tag) - 1, len(pending)), 0, -1)
                         if tag.startswith(pending[-n:])), 0)
            cut = len(pending) - keep
            if tag == "<think>" and cut:
                yield pending[:cut]
            pending = pending[cut:]
            break
    if tag == "<think>" and pending:
        yield pending


def _inline_chunks(deltas: Iterator[str]) -> Iterator[str]:
    """Remove inline Markdown without dropping symbols in literal values and code spans."""
    marks = left = ""
    code_ticks = 0

    def finish(right: str) -> str:
        nonlocal code_ticks
        if marks.startswith("`"):
            if not code_ticks:
                code_ticks = len(marks)
            elif len(marks) == code_ticks:
                code_ticks = 0
            else:
                return marks  # Backticks of a different width inside a code span.
            return ""
        if code_ticks or marks == "~":
            return marks
        if marks.startswith("_") and left.isascii() and left.isalnum() and right.isascii() and right.isalnum():
            return marks
        if marks == "*" and left.isdecimal() and right.isdecimal():
            return marks
        return ""

    for delta in deltas:
        output = []
        for char in delta:
            if marks and char != marks[0]:
                output.append(finish(char))
                left, marks = marks[-1], ""
            if char in "`*_~":
                marks += char
            else:
                output.append(char)
                left = char
        if output:
            yield "".join(output)
    if marks:
        tail = finish("")
        if tail:
            yield tail


def _plain_chunks(deltas: Iterator[str]) -> Iterator[str]:
    """保留链接标题和普通数字，移除 Markdown 排版与链接地址。"""
    at_line_start = True
    prefix = ""
    in_label = after_label = False
    url_depth = 0
    for delta in _inline_chunks(_visible_chunks(deltas)):
        output = []
        for char in _EMOJI.sub("", delta):
            if url_depth:
                url_depth += (char == "(") - (char == ")")
                continue
            if after_label:
                after_label = False
                if char == "(":
                    url_depth = 1
                    continue
            if char == "[":
                in_label = True
                continue
            if char == "]" and in_label:
                in_label = False
                after_label = True
                continue
            if char in "\r\n":
                output.append(prefix + " ")
                prefix = ""
                at_line_start = True
                continue
            if at_line_start:
                if prefix.startswith(">"):
                    if char.isspace():
                        prefix = "> "
                        continue
                    if char.isdecimal() or char in "=+-−":
                        output.append(prefix + char)
                        prefix = ""
                        at_line_start = False
                        continue
                    prefix = ""
                if char.isspace():
                    if prefix.isdigit():
                        output.append(prefix + " ")
                    prefix = ""
                    continue
                if not prefix and char == ">":
                    prefix = char
                    continue
                if not prefix and char in "#•":
                    continue
                if prefix.isdigit() and char in "、)）":
                    prefix = ""
                    continue
                if re.fullmatch(r"[-+]|[0-9]{1,3}\.?", prefix + char):
                    prefix += char
                    continue
                at_line_start = False
                output.append(prefix)
                prefix = ""
            output.append(char)
        if output:
            yield "".join(output)
    if prefix:
        yield prefix


def _spoken_chunks(deltas: Iterator[str]) -> Iterator[str]:
    """第二句结束即停止取词，跨块识别中文、英文句末和小数点。"""
    sentences = 0
    at_end = after_digit = pending_period = False
    for chunk in _plain_chunks(deltas):
        for index, char in enumerate(chunk):
            if pending_period:
                pending_period = False
                if not char.isdigit() and not at_end:
                    sentences += 1
                    at_end = True
                    if sentences == 2:
                        if index:
                            yield chunk[:index]
                        return
            if char == "." and after_digit:
                pending_period = True
            elif char in "。？！?!.":
                if not at_end:
                    sentences += 1
                    at_end = True
                    if sentences == 2:
                        yield chunk[:index + 1]
                        return
            elif not char.isspace():
                at_end = False
            after_digit = char.isdigit()
        yield chunk
