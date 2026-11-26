"""树莓派 4B 100% 离线全双工流式可打断语音交互统一入口。

支持两种运行模式：
1. --mode demo_bargein（无麦克风/音箱离线全真实模型实测）：
   用真实中文语音驱动 Silero VAD + Zipformer 流式 ASR + BM25 QA + 本地 Qwen2.5-0.5B 流式对话 + VITS aishell3 合成，
   并在第 1 轮回答播放中途注入真实中文插话，实测全链路延迟分解与打断截断历史。
2. --mode live（插上 USB 麦克风/ReSpeaker 与音箱后直接现场语音对话）：
   通过 PipeWire 实时采集与低延迟播放。
"""

from __future__ import annotations

import argparse
import os
import time

import soundfile as sf

from asr.sherpa_asr import SherpaStreamingASR, SileroVAD, SoundDeviceMic, TimelineWavMic
from core.engine import VoiceAssistantEngine
from core.logger import EventLogger
from dialogue.local_llm import LocalLlamaDialogue
from eval.analyze_logs import analyze_jsonl
from qa.local_qa import BM25QA, KeywordRouter
from tts.sherpa_tts import OfflineRecordingPlayer, SherpaVitsTTS, SoundDevicePlayer


def build_models():
    sherpa_root = os.path.expanduser("~/models/sherpa")
    llm_path = os.path.expanduser("~/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    qa_csv = os.path.expanduser("~/baselines/qa_base/data/qa_.csv")

    t0 = time.perf_counter()
    print("[Init] Loading Silero VAD...", flush=True)
    vad = SileroVAD(os.path.join(sherpa_root, "silero_vad.onnx"), threshold=0.5, num_threads=1)

    print("[Init] Loading sherpa-onnx Streaming Zipformer-zh-14M (2 threads)...", flush=True)
    asr = SherpaStreamingASR(
        os.path.join(sherpa_root, "sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23"),
        num_threads=2,
    )

    print("[Init] Loading BM25 QA & KeywordRouter...", flush=True)
    qa = BM25QA(csv_path=qa_csv, include_builtin=True)
    router = KeywordRouter()

    print("[Init] Loading local Qwen2.5-0.5B-Instruct (4 threads, repeat_penalty=1.18 + warmup)...", flush=True)
    dialogue = LocalLlamaDialogue(
        model_path=llm_path,
        n_ctx=1024,
        n_threads=4,
        max_tokens=72,
        repeat_penalty=1.18,
        warmup=True,
    )

    print("[Init] Loading sherpa-onnx VITS aishell3 (4 threads)...", flush=True)
    tts = SherpaVitsTTS(
        os.path.join(sherpa_root, "vits-icefall-zh-aishell3"),
        num_threads=4,
        default_sid=21,
    )
    print(f"[Init] All 5 offline models ready in {time.perf_counter() - t0:.2f} s!", flush=True)
    return vad, asr, router, qa, dialogue, tts


def run_demo_bargein() -> None:
    os.makedirs("logs", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    vad, asr, router, qa, dialogue, tts = build_models()

    # 准备两段真实中文测试语音：
    # 1) Turn 1：用 VITS 预先生成一条清晰的人声提问（或可换任何真实录音 WAV）
    # 2) Turn 2：在第 1 轮助手播放到一半时注入插话（换话题问天津好玩的地方）
    q1_wav = "outputs/user_turn1.wav"
    q2_wav = "outputs/user_turn2_bargein.wav"
    print("[Prep] Generating 2 test user utterances as 16kHz-compatible WAVs...", flush=True)
    a1 = tts._tts.generate("简单介绍一下树莓派是什么。", sid=60, speed=1.0)
    sf.write(q1_wav, a1.samples, a1.sample_rate)
    a2 = tts._tts.generate("天津有什么好玩的地方。", sid=60, speed=1.0)
    sf.write(q2_wav, a2.samples, a2.sample_rate)
    dur1 = len(a1.samples) / float(a1.sample_rate)
    dur2 = len(a2.samples) / float(a2.sample_rate)
    print(f"  Turn 1 wav ({dur1:.2f}s) & Turn 2 barge-in wav ({dur2:.2f}s) ready.", flush=True)

    # 时间轴：0.3s 说 Turn 1 -> 约 3.4s 判停 -> ~5.7s 助手开始流式播放 -> 7.8s 播完首句后用户中途插话打断！
    barge_in_at = round(0.3 + dur1 + 5.3, 2)
    total_sec = round(barge_in_at + dur2 + 10.0, 2)
    mic = TimelineWavMic.from_wav_paths(
        [(0.3, q1_wav), (barge_in_at, q2_wav)],
        total_sec=total_sec,
        realtime=True,
    )
    player = OfflineRecordingPlayer(
        sample_rate=tts.sample_rate,
        save_wav_path="outputs/pi_offline_reply.wav",
    )
    log_path = "logs/pi_offline_real_bargein.jsonl"
    if os.path.exists(log_path):
        os.remove(log_path)
    logger = EventLogger(log_path=log_path, echo=True)

    engine = VoiceAssistantEngine(
        mic=mic,
        vad=vad,
        asr=asr,
        router=router,
        qa=qa,
        dialogue=dialogue,
        tts=tts,
        player=player,
        logger=logger,
        streaming=True,
        barge_in=True,
        vad_threshold=0.5,
        trigger_frames=6,
        preroll_sec=0.8,
        qa_score_threshold=0.55,
    )
    print(f"\n>>> Starting 100% OFFLINE Pi full-duplex demo (barge-in scheduled at t={barge_in_at}s)...", flush=True)
    engine.run()
    logger.close()

    print(f"\n>>> 最终对话历史（共 {len(engine.history)} 条）:")
    for msg in engine.history:
        tag = " [INTERRUPTED]" if msg.interrupted else ""
        print(f"    {msg.role:9s}{tag}: {msg.content}")

    analyze_jsonl(log_path)
    print("\nSaved assistant playback audio to: outputs/pi_offline_reply.wav")


def run_live() -> None:
    os.makedirs("logs", exist_ok=True)
    vad, asr, router, qa, dialogue, tts = build_models()
    mic = SoundDeviceMic()
    player = SoundDevicePlayer(sample_rate=tts.sample_rate)
    log_path = f"logs/pi_live_{int(time.time())}.jsonl"
    logger = EventLogger(log_path=log_path, echo=True)

    engine = VoiceAssistantEngine(
        mic=mic,
        vad=vad,
        asr=asr,
        router=router,
        qa=qa,
        dialogue=dialogue,
        tts=tts,
        player=player,
        logger=logger,
        streaming=True,
        barge_in=True,
        vad_threshold=0.5,
        trigger_frames=6,
        preroll_sec=0.8,
        qa_score_threshold=0.55,
    )
    print("\n>>> [LIVE MODE] 请对着麦克风说话（播放时直接开口即可打断，Ctrl+C 退出）...", flush=True)
    try:
        engine.run()
    except KeyboardInterrupt:
        print("\n>>> Exiting live mode...")
    finally:
        logger.close()
        analyze_jsonl(log_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Raspberry Pi 4 100% Offline Full-Duplex Voice Assistant")
    parser.add_argument("--mode", choices=["demo_bargein", "live"], default="demo_bargein")
    args = parser.parse_args()
    if args.mode == "live":
        run_live()
    else:
        run_demo_bargein()
