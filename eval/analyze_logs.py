"""解析 EventLogger 生成的 JSONL 日志，输出每轮首次出声延迟分解与打断响应时间。"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from typing import Dict, List


def analyze_jsonl(path: str) -> dict:
    turns: Dict[int, Dict[str, float]] = defaultdict(dict)
    barge_ins: List[float] = []
    committed: List[dict] = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            name = ev["event"]
            t = ev["t_mono_ms"]
            tid = ev.get("turn_id")
            if tid is not None and name not in turns[tid]:
                turns[tid][name] = t
            if name == "turn_committed":
                committed.append(ev)

    print(f"\n=== 延迟分解报告: {path} ===")
    ttfa_list = []
    for tid in sorted(turns.keys()):
        d = turns[tid]
        if "asr_endpoint" in d and "player_first_audio" in d:
            ep = d["asr_endpoint"]
            asr_fin = d.get("asr_final", ep)
            llm_s1 = d.get("llm_first_sentence", asr_fin)
            tts_c1 = d.get("tts_first_chunk", llm_s1)
            play1 = d["player_first_audio"]
            ttfa = play1 - ep
            ttfa_list.append(ttfa)
            print(
                f"  Turn {tid}: TTFA(判停→首块入队)={ttfa:6.1f} ms | "
                f"ASR终结={asr_fin - ep:5.1f} ms, "
                f"首句生成={llm_s1 - asr_fin:6.1f} ms, "
                f"首块合成={tts_c1 - llm_s1:6.1f} ms, "
                f"送播入队={play1 - tts_c1:4.1f} ms"
            )
        if "barge_in_triggered" in d and "barge_in_stopped" in d:
            bi = d["barge_in_stopped"] - d["barge_in_triggered"]
            barge_ins.append(bi)
            print(f"  Turn {tid}: 打断响应时间(VAD触发→软件清队列并请求取消) = {bi:.2f} ms")

    if committed:
        print("  --- 对话历史提交记录 ---")
        for c in committed:
            flag = " [被打断截断]" if c.get("interrupted") else " [完整播完]"
            print(
                f"  Turn {c['turn_id']}{flag} "
                f"({c['spoken_sentences']}/{c['planned_sentences']} 句): {c['committed_text']}"
            )

    return {"ttfa_ms": ttfa_list, "barge_in_ms": barge_ins}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python eval/analyze_logs.py <log.jsonl> [<log2.jsonl> ...]")
        sys.exit(1)
    for p in sys.argv[1:]:
        analyze_jsonl(p)
