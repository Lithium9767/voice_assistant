"""实测 Qwen2.5-0.5B-Instruct (GGUF Q4_K_M) 在树莓派 4B (pi64) 上的纯离线流式性能：
1. 模型加载耗时与真实常驻内存 (VmRSS)
2. Turn 1：首字延迟 (TTFT)、首逗号分句到达延迟、吞吐速度 (tokens/s & 字/s)
3. Turn 2：带【被用户打断】截断历史的多轮话题切换能力与速度
"""

import os
import time
from llama_cpp import Llama

MODEL_PATH = os.path.expanduser("~/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf")
FIRST_PUNCT = set("，,。！？!?.；;：:")


def get_rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def run_stream_turn(llm: Llama, label: str, messages: list, max_tokens: int = 96) -> str:
    print(f"\n--- [{label}] ---", flush=True)
    t0 = time.perf_counter()
    ttft = None
    t_first_clause = None
    buf = []
    n_tokens = 0

    stream = llm.create_chat_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.6,
        top_p=0.9,
        stream=True,
    )
    for chunk in stream:
        delta = chunk["choices"][0]["delta"].get("content", "")
        if not delta:
            continue
        now = time.perf_counter()
        if ttft is None:
            ttft = now - t0
        n_tokens += 1
        buf.append(delta)
        text_so_far = "".join(buf)
        if t_first_clause is None and len(text_so_far.strip()) >= 4 and any(p in delta for p in FIRST_PUNCT):
            t_first_clause = now - t0

    t_total = time.perf_counter() - t0
    full_text = "".join(buf).strip()
    gen_time = max(1e-6, t_total - (ttft or 0.0))
    tok_s = max(0, n_tokens - 1) / gen_time if n_tokens > 1 else n_tokens / max(1e-6, t_total)
    char_s = len(full_text) / gen_time

    print(f"  回复: {full_text}")
    print(
        f"  TTFT(首字)={ttft*1000:.0f} ms | "
        f"首块到达(遇标点)={(t_first_clause or t_total)*1000:.0f} ms | "
        f"总耗时={t_total:.2f} s | "
        f"tokens={n_tokens} ({tok_s:.2f} tok/s, {char_s:.1f} 字/s) | "
        f"VmRSS={get_rss_mb():.1f} MB",
        flush=True,
    )
    return full_text


def main():
    print(f"Before load VmRSS: {get_rss_mb():.1f} MB", flush=True)
    t0 = time.perf_counter()
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=1024,
        n_threads=4,
        n_batch=128,
        verbose=False,
    )
    t_load = time.perf_counter() - t0
    print(f"Loaded Qwen2.5-0.5B-Instruct Q4_K_M in {t_load:.2f} s | VmRSS={get_rss_mb():.1f} MB", flush=True)

    sys_prompt = (
        "你是一个运行在树莓派上的中文语音助手。请用简洁、口语化的中文回答，每次回复控制在2到3句话。"
        "如果对话历史里出现【被用户打断】，说明你上一轮没说完就被插话了，请自然回应用户的新问题，不要重复被打断的内容。"
    )

    # Turn 1: 普通知识/介绍问题
    m1 = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "简单介绍一下树莓派是什么？"},
    ]
    run_stream_turn(llm, "Turn 1: 首轮流式回答", m1, max_tokens=96)

    # Turn 2: 模拟用户在中途插话打断，并切换新话题
    m2 = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "简单介绍一下树莓派是什么？"},
        {"role": "assistant", "content": "树莓派是一款信用卡大小的单板计算机，【被用户打断】"},
        {"role": "user", "content": "先不聊这个了，推荐两个天津好玩的地方吧。"},
    ]
    run_stream_turn(llm, "Turn 2: 打断后历史截断 + 话题切换", m2, max_tokens=96)


if __name__ == "__main__":
    main()
