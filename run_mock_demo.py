"""第 0 天离线模拟演示：零硬件在任意电脑上对比运行 B0（串行基线）与 B4（流式可打断）。

运行方式：
    cd voice_assistant
    python run_mock_demo.py
"""

from __future__ import annotations

import os

from core.engine import VoiceAssistantEngine
from core.logger import EventLogger
from eval.analyze_logs import analyze_jsonl
from mocks.mock_modules import (
    EnergyMockVAD,
    MockASR,
    MockDialogue,
    MockPlayer,
    MockQA,
    MockRouter,
    MockTTS,
    ScriptedEvent,
    ScriptedMockMic,
)


def run_scenario(name: str, *, streaming: bool, barge_in: bool, tts_rtf: float, log_path: str) -> None:
    if os.path.exists(log_path):
        os.remove(log_path)

    # 模拟两轮对话：第 0.2s 问一个长问题；第 3.2s 在助手回答到一半时直接插话换话题！
    events = [
        ScriptedEvent(start_sec=0.2, duration_sec=0.6, text="介绍一下树莓派语音助手"),
        ScriptedEvent(start_sec=3.2, duration_sec=0.6, text="先别说了，换个话题聊聊今天天气"),
    ]
    total_sec = 9.5 if not barge_in else 7.5

    logger = EventLogger(log_path=log_path, echo=False)
    engine = VoiceAssistantEngine(
        mic=ScriptedMockMic(events, total_sec=total_sec, realtime=True),
        vad=EnergyMockVAD(),
        asr=MockASR(events, endpoint_silence_frames=8, final_delay_sec=0.05),
        router=MockRouter(),
        qa=MockQA(),
        dialogue=MockDialogue(first_token_delay=0.15, chunk_delay=0.05),
        tts=MockTTS(rtf=tts_rtf, sec_per_char=0.12),
        player=MockPlayer(speed_scale=1.0),
        logger=logger,
        streaming=streaming,
        barge_in=barge_in,
        trigger_frames=5,
        preroll_sec=0.8,
    )
    print(f"\n>>> 运行配置 [{name}] (streaming={streaming}, barge_in={barge_in}, mock_tts_rtf={tts_rtf}) ...")
    engine.run()
    logger.close()

    print(f">>> [{name}] 最终对话历史（共 {len(engine.history)} 条）:")
    for msg in engine.history:
        tag = " [INTERRUPTED]" if msg.interrupted else ""
        print(f"    {msg.role:9s}{tag}: {msg.content}")


def main() -> None:
    os.makedirs("logs", exist_ok=True)
    b0_log = "logs/mock_B0_serial.jsonl"
    b4_log = "logs/mock_B4_streaming_bargein.jsonl"

    # B0：整句串行、不可打断、模拟较慢合成（RTF=0.6 加速模拟）
    run_scenario("B0_串行基线", streaming=False, barge_in=False, tts_rtf=0.40, log_path=b0_log)
    # B4：首句逗号切分流式 + 轻量 TTS + 播放中 VAD 打断 + 历史截断
    run_scenario("B4_流式可打断", streaming=True, barge_in=True, tts_rtf=0.16, log_path=b4_log)

    r0 = analyze_jsonl(b0_log)
    r4 = analyze_jsonl(b4_log)
    if r0["ttfa_ms"] and r4["ttfa_ms"]:
        drop = (1.0 - r4["ttfa_ms"][0] / r0["ttfa_ms"][0]) * 100.0
        print(f"\n[对比结论] 第 1 轮首次出声延迟(TTFA): B0={r0['ttfa_ms'][0]:.1f} ms -> B4={r4['ttfa_ms'][0]:.1f} ms (降低 {drop:.1f}%)")


if __name__ == "__main__":
    main()
