"""第 0 天离线模拟演示：零硬件在任意电脑上对比运行 B0（串行基线）与 B4（流式可打断）。

运行方式：
    cd voice_assistant
    python run_mock_demo.py
"""

from __future__ import annotations

import argparse
import os
import time

from core.demo_dashboard import DemoDashboardServer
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


def run_dashboard_preview(port: int = 8765) -> None:
    """零硬件在本机预览实时大屏与 single ↔ multi 一键热切效果。"""
    os.makedirs("logs", exist_ok=True)
    log_path = "logs/mock_dashboard_preview.jsonl"
    if os.path.exists(log_path):
        os.remove(log_path)
    logger = EventLogger(log_path=log_path, echo=False)
    current_mode = {"mode": "single"}

    def fake_set_mode(new_mode: str) -> bool:
        current_mode["mode"] = new_mode
        new_state = "IDLE" if new_mode == "multi" else "LISTENING"
        logger.event("mode_changed", mode=new_mode, state=new_state, idle_wakeup=(new_mode == "multi"))
        return True

    dashboard = DemoDashboardServer(
        logger,
        set_mode=fake_set_mode,
        initial_mode="single",
        initial_state="LISTENING",
        can_switch_mode=True,
        host="127.0.0.1",
        port=port,
    )
    url = dashboard.start()
    print(f"\n>>> [大屏预览] 请在浏览器打开：{url}（点击右上角或按 M 键测试秒切单人/多人模式，Ctrl+C 退出）", flush=True)
    try:
        time.sleep(1.5)
        logger.event("engine_start", mode="single", state="LISTENING", can_switch_mode=True)
        # 模拟一轮单人模式：附和续播 + 真打断
        logger.event("asr_partial", turn_id=1, text="请简单介绍一下")
        time.sleep(0.5)
        logger.event("asr_endpoint", turn_id=1)
        logger.event("asr_final", turn_id=1, text="请简单介绍一下树莓派")
        logger.event("state_change", turn_id=1, state="THINKING")
        time.sleep(0.3)
        logger.event("route_done", turn_id=1, route="qa", text="请简单介绍一下树莓派")
        logger.event("qa_result", turn_id=1, score=0.92, margin=0.28)
        logger.event("llm_first_sentence", turn_id=1, sentence="树莓派是一款信用卡大小的低功耗单板计算机，")
        logger.event("state_change", turn_id=1, state="SPEAKING")
        logger.event("tts_sentence_start", turn_id=1, sentence_id=1, text="树莓派是一款信用卡大小的低功耗单板计算机，")
        logger.event("player_first_audio", turn_id=1, sentence_id=1)
        time.sleep(1.8)
        logger.event("ducking_start", turn_id=1, gain=0.3)
        logger.event("asr_partial", turn_id=1, text="嗯好的", ducking=True)
        time.sleep(1.0)
        logger.event("backchannel_ignored", turn_id=1, text="嗯好的", speech_ms=620)
        time.sleep(1.5)
        logger.event("tts_sentence_start", turn_id=1, sentence_id=2, text="常用于嵌入式开发、物联网和边缘端语音交互实验。")
        time.sleep(1.2)
        logger.event("barge_in_triggered", turn_id=1, reason="semantic_barge_in", partial_text="停一下介绍一下天津大学")
        time.sleep(0.01)
        logger.event("barge_in_stopped", turn_id=1)
        logger.event("turn_committed", turn_id=1, interrupted=True, committed_text="树莓派是一款信用卡大小的低功耗单板计算机，常用于嵌入式【被用户打断】")
        logger.event("state_change", turn_id=1, state="LISTENING")
        print(">>> 模拟事件播放完毕，大屏保持运行，可继续按 M 键或点击按钮体验热切（Ctrl+C 退出）...", flush=True)
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n>>> 退出大屏预览。")
    finally:
        dashboard.close()
        logger.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline mock demo & dashboard preview")
    parser.add_argument("--dashboard", action="store_true", help="Launch live web dashboard preview on localhost")
    parser.add_argument("--port", type=int, default=8765, help="Dashboard port (default: 8765)")
    args = parser.parse_args()
    if args.dashboard:
        run_dashboard_preview(port=args.port)
        return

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
