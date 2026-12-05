"""Summarize the D3 native-model runs and prepare semantic review."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import median

_MATCH = ("server_sha256", "case_file_sha256", "seed", "temperature", "thinking", "gpu_layers", "parallel_slots",
          "ctx", "max_tokens", "threads", "threads_batch", "batch_size", "rounds", "cache", "cases", "platform", "machine")


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def load_run(path):
    items = jsonl(path)
    if len(items) < 3 or items[0].get("type") != "settings" or items[-1].get("type") != "complete":
        raise ValueError(f"{path}: missing settings or completion record")
    settings, results = items[0], items[1:-1]
    cache = settings["cache"]
    arms = ("cold", "warm") if cache == "both" else (cache,)
    expected = set(product(range(1, settings["rounds"] + 1), settings["cases"], arms))
    actual = {(r["round"], r["case_id"], r["cache"]) for r in results}
    if (len(results) != len(actual) or actual != expected or items[-1]["rows"] != len(results)
            or any(r["type"] != "result" or r["tag"] != settings["tag"] for r in results)):
        raise ValueError(f"{path}: incomplete or duplicated paired results")
    prompts = defaultdict(set)
    for row in results:
        prompts[row["case_id"]].add(row["messages_sha256"])
    if any(len(values) != 1 for values in prompts.values()):
        raise ValueError(f"{path}: a case used different prompts across repeats or cache settings")
    return settings, results


def review_items(runs):
    variants = {}
    for settings, rows in runs:
        for row in rows:
            key = settings["tag"], row["case_id"], row["reply"]
            variants.setdefault(key, dict(tag=key[0], case_id=key[1], prompt=row["prompt"],
                                          human_check=row["human_check"], reply=key[2],
                                          semantic_pass=None, note=""))
    return variants


def read_review(path, allowed):
    labels = {}
    for row in jsonl(path) if path else ():
        key = row["tag"], row["case_id"], row["reply"]
        value = row["semantic_pass"]
        if key not in allowed or key in labels or value is not None and type(value) is not bool:
            raise ValueError("Each review must match a single observed answer and use true, false or null.")
        labels[key] = value
    return labels


def _median(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return f"{median(values):.1f}" if values else "—"


def report(runs, reviews):
    yield "# D3 阶段二模型对照"
    yield ""
    yield f"采集平台 {runs[0][0]['platform']}。"
    yield ""
    yield "| 模型 | 前缀缓存 | 输出轮数 | 首字中位数 ms | 首段可播文字中位数 ms | 缓存命中轮数 | 服务峰值 RSS MiB | 内容答全用例 |"
    yield "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for settings, rows in runs:
        tag = settings["tag"]
        peaks = [r["server_memory_after"]["vmhwm_kib"] for r in rows
                 if r["server_memory_after"]["vmhwm_kib"] is not None]
        peak = f"{max(peaks) / 1024:.1f}" if peaks else "—"
        for arm in ("cold", "warm"):
            selected = [r for r in rows if r["cache"] == arm]
            if not selected:
                continue
            by_case = defaultdict(list)
            for row in selected:
                by_case[row["case_id"]].append(reviews.get((tag, row["case_id"], row["reply"])))
            reviewed = sum(all(value is not None for value in results) for results in by_case.values())
            passed = sum(all(results) for results in by_case.values())
            semantic = f"{passed}/{len(by_case)}" if reviewed == len(by_case) else f"已评 {reviewed}/{len(by_case)}，待补"
            cache = [r["cache_hit_observed"] for r in selected if r["cache_hit_observed"] is not None]
            hits = f"{sum(cache)}/{len(cache)}" if cache else "—"
            yield (f"| {tag} | {arm} | {sum(r['ttft_ms'] is not None for r in selected)}/{len(selected)} | "
                   f"{_median(selected, 'ttft_ms')} | {_median(selected, 'first_tts_text_ms')} | {hits} | {peak} | {semantic} |")
    yield ""
    yield ("首段可播文字在送入 TTS 前计时。RSS 为整个服务运行期峰值，涵盖该模型所有缓存设置。"
           "一题的所有实测答复都通过人工内容评分后，该题才计为答全。")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--review-template", type=Path, help="Write a new JSONL answer sheet for manual grading.")
    parser.add_argument("--review", type=Path, help="Read completed semantic labels.")
    args = parser.parse_args(argv)
    try:
        runs = [load_run(path) for path in args.logs]
        if len({s["tag"] for s, _ in runs}) != len(runs):
            raise ValueError("Each model tag must occur exactly once.")
        if any(any(settings.get(key) != runs[0][0].get(key) for key in _MATCH) for settings, _ in runs[1:]):
            raise ValueError("Server, platform, prompts and benchmark settings must match across models.")
        first = {r["case_id"]: r["messages_sha256"] for r in runs[0][1]}
        if any(any(r["messages_sha256"] != first[r["case_id"]] for r in rows) for _, rows in runs[1:]):
            raise ValueError("Models received different prompts.")
        items = review_items(runs)
        reviews = read_review(args.review, items)
        if args.review_template:
            with args.review_template.open("x", encoding="utf-8") as stream:
                for row in items.values():
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("\n".join(report(runs, reviews)))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
