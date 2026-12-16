"""答辩现场实时大屏可视化看板与单人/多人模式一键热切服务（零第三方依赖）。

用法：
    dashboard = DemoDashboardServer(logger, set_mode=engine.set_mode, initial_mode=engine.mode,
                                    can_switch_mode=engine.kws is not None, port=8765)
    dashboard.start()
    # 浏览器打开 http://<树莓派IP>:8765/ 即可投屏；点击按钮或按 M 键秒切 single ↔ multi。
"""

from __future__ import annotations

import json
import queue
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from core.logger import EventLogger


_FEED_EVENTS = frozenset({
    "engine_start",
    "mode_changed",
    "history_cleared",
    "aec_warmup_done",
    "kws_wakeup",
    "kws_barge_in",
    "asr_final",
    "route_done",
    "qa_result",
    "ducking_start",
    "backchannel_ignored",
    "ducking_no_transcript",
    "barge_in_triggered",
    "barge_in_stopped",
    "turn_committed",
})


class DashboardState:
    """将 EventLogger 的底层事件实时聚合为大屏可直接渲染的状态快照。"""

    def __init__(
        self,
        *,
        initial_mode: str = "single",
        initial_state: str = "LISTENING",
        can_switch_mode: bool = False,
    ):
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue[str | None]] = []
        self._mode = initial_mode
        self._state = initial_state
        self._can_switch_mode = bool(can_switch_mode)
        self._visual_status = initial_state
        self._status_detail = self._default_detail(initial_mode, initial_state)
        self._gain = 1.0
        self._partial_text = ""
        self._partial_ducking = False
        self._current_route = ""
        self._messages: list[dict[str, Any]] = []
        self._events: deque[dict[str, Any]] = deque(maxlen=30)

        # 实时指标追踪
        self._turn_t_end: dict[int, float] = {}
        self._turn_barge_t0: dict[int, float] = {}
        self._turn_route: dict[int, str] = {}
        self._active_assistant_turn: int | None = None
        self._metrics: dict[str, Any] = {
            "last_ttft_ms": None,
            "last_ttfa_ms": None,
            "last_barge_in_ms": None,
            "backchannel_count": 0,
            "barge_in_count": 0,
            "wakeup_count": 0,
            "turns": 0,
        }

    @staticmethod
    def _default_detail(mode: str, state: str) -> str:
        if state == "IDLE":
            return "多人待机 · 等待「你好小派 / 小派小派」唤醒"
        if state == "LISTENING":
            return "单人免唤醒聆听中 · 随时说话" if mode == "single" else "唤醒已激活 · 请说出指令"
        if state == "THINKING":
            return "意图路由 / 端侧模型推理中…"
        if state == "SPEAKING":
            return "22.05 kHz Matcha-Baker 播报中"
        return state

    def subscribe(self) -> queue.Queue[str | None]:
        q: queue.Queue[str | None] = queue.Queue(maxsize=64)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str | None]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def close_subscribers(self) -> None:
        with self._lock:
            subs = list(self._subscribers)
            self._subscribers.clear()
        for q in subs:
            try:
                q.put_nowait(None)
            except queue.Full:
                pass

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> dict[str, Any]:
        return {
            "mode": self._mode,
            "can_switch_mode": self._can_switch_mode,
            "state": self._state,
            "visual_status": self._visual_status,
            "status_detail": self._status_detail,
            "gain": round(self._gain, 2),
            "partial_text": self._partial_text,
            "partial_ducking": self._partial_ducking,
            "current_route": self._current_route,
            "messages": list(self._messages[-16:]),
            "metrics": dict(self._metrics),
            "events": list(self._events),
        }

    def _broadcast_unlocked(self) -> None:
        if not self._subscribers:
            return
        payload = json.dumps(self._snapshot_unlocked(), ensure_ascii=False)
        for q in list(self._subscribers):
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    pass

    def _upsert_assistant_msg(self, turn_id: int, *, append_text: str | None = None,
                              final_text: str | None = None, interrupted: bool | None = None) -> None:
        target = None
        for msg in reversed(self._messages):
            if msg.get("role") == "assistant" and msg.get("turn_id") == turn_id:
                target = msg
                break
        if target is None:
            target = {
                "turn_id": turn_id,
                "role": "assistant",
                "text": "",
                "route": self._turn_route.get(turn_id, self._current_route),
                "interrupted": False,
                "streaming": True,
            }
            self._messages.append(target)
        if append_text:
            target["text"] = (target["text"] + append_text).strip()
        if final_text is not None:
            target["text"] = final_text
            target["streaming"] = False
        if interrupted is not None:
            target["interrupted"] = interrupted
        if turn_id in self._turn_route:
            target["route"] = self._turn_route[turn_id]

    def handle_event(self, rec: dict[str, Any]) -> None:
        ev = rec.get("event", "")
        t_ms = float(rec.get("t_mono_ms", 0.0))
        turn_id = int(rec.get("turn_id", 0)) if rec.get("turn_id") is not None else 0

        with self._lock:
            if ev == "engine_start":
                self._mode = str(rec.get("mode", self._mode))
                self._state = str(rec.get("state", self._state))
                if "can_switch_mode" in rec:
                    self._can_switch_mode = bool(rec["can_switch_mode"])
                self._visual_status = self._state
                self._status_detail = self._default_detail(self._mode, self._state)
            elif ev == "mode_changed":
                self._mode = str(rec.get("mode", self._mode))
                self._state = str(rec.get("state", self._state))
                self._gain = 1.0
                self._partial_text = ""
                self._partial_ducking = False
                self._visual_status = self._state
                self._status_detail = (
                    "已热切至「单人模式」· 支持附和续播与毫秒打断"
                    if self._mode == "single"
                    else "已热切至「多人模式」· 唤醒词门控防误触发"
                )
            elif ev == "history_cleared":
                self._mode = str(rec.get("mode", self._mode))
                self._state = str(rec.get("state", self._state))
                self._visual_status = self._state
                self._gain = 1.0
                self._partial_text = ""
                self._partial_ducking = False
                self._current_route = ""
                self._messages.clear()
                self._events.clear()
                self._metrics.update({
                    "last_ttft_ms": None,
                    "last_ttfa_ms": None,
                    "last_barge_in_ms": None,
                    "backchannel_count": 0,
                    "barge_in_count": 0,
                    "wakeup_count": 0,
                    "turns": 0,
                })
                self._status_detail = "对话记录已清空 · 上下文已重置"
            elif ev == "state_change":
                new_state = str(rec.get("state", self._state))
                self._state = new_state
                if new_state in ("IDLE", "LISTENING", "THINKING", "SPEAKING"):
                    # 若刚发生打断/唤醒，让高亮状态保持直到下一轮新事件覆盖，但播报/思考立即刷新
                    if new_state in ("THINKING", "SPEAKING", "IDLE") or self._visual_status not in (
                        "BARGE_IN",
                        "WAKEUP",
                    ):
                        self._visual_status = new_state
                        self._status_detail = self._default_detail(self._mode, new_state)
                if new_state != "SPEAKING":
                    self._gain = 1.0
                    self._partial_ducking = False
            elif ev == "asr_partial":
                self._partial_text = str(rec.get("text", ""))
                self._partial_ducking = bool(rec.get("ducking", False))
            elif ev == "asr_endpoint":
                self._turn_t_end[turn_id] = t_ms
            elif ev == "asr_final":
                text = str(rec.get("text", "")).strip()
                self._partial_text = ""
                self._partial_ducking = False
                if text:
                    self._metrics["turns"] += 1
                    self._messages.append({
                        "turn_id": turn_id,
                        "role": "user",
                        "text": text,
                        "route": "",
                        "interrupted": False,
                        "streaming": False,
                    })
                    if len(self._messages) > 40:
                        self._messages = self._messages[-40:]
            elif ev == "route_done":
                route = str(rec.get("route", ""))
                self._current_route = route
                self._turn_route[turn_id] = route
                route_label = "FAQ 知识库检索" if route == "qa" else "Qwen3-0.6B 开放对话"
                self._status_detail = f"路由命中：{route_label}"
            elif ev == "llm_first_sentence":
                if turn_id in self._turn_t_end:
                    self._metrics["last_ttft_ms"] = round(max(0.0, t_ms - self._turn_t_end[turn_id]), 1)
            elif ev == "tts_sentence_start":
                sentence = str(rec.get("text", ""))
                self._active_assistant_turn = turn_id
                self._upsert_assistant_msg(turn_id, append_text=sentence)
            elif ev == "player_first_audio":
                if turn_id in self._turn_t_end:
                    self._metrics["last_ttfa_ms"] = round(max(0.0, t_ms - self._turn_t_end[turn_id]), 1)
            elif ev == "ducking_start":
                self._gain = float(rec.get("gain", 0.3))
                self._visual_status = "DUCKING"
                self._partial_ducking = True
                self._status_detail = f"音量平滑压低至 {int(round(self._gain * 100))}% · 附和语并行试听中"
            elif ev == "backchannel_ignored":
                self._gain = 1.0
                self._partial_text = ""
                self._partial_ducking = False
                self._metrics["backchannel_count"] += 1
                bc_text = str(rec.get("text", "")) or "附和"
                bc_ms = int(rec.get("speech_ms", 0))
                self._visual_status = "BACKCHANNEL"
                self._status_detail = f"附和语「{bc_text}」({bc_ms} ms) 已忽略 · 自动恢复 100% 续播"
            elif ev == "ducking_no_transcript":
                self._gain = 1.0
                self._partial_text = ""
                self._partial_ducking = False
                self._visual_status = "SPEAKING"
                self._status_detail = "短噪音忽略 · 恢复 100% 续播"
            elif ev == "kws_wakeup":
                kw = str(rec.get("keyword", ""))
                self._metrics["wakeup_count"] += 1
                self._visual_status = "WAKEUP"
                self._status_detail = f"唤醒词命中「{kw}」· 请说出指令"
            elif ev == "kws_barge_in":
                kw = str(rec.get("keyword", ""))
                self._metrics["wakeup_count"] += 1
                self._visual_status = "BARGE_IN"
                self._status_detail = f"播报期唤醒打断「{kw}」· 立即接管"
            elif ev == "barge_in_triggered":
                self._turn_barge_t0[turn_id] = t_ms
                self._metrics["barge_in_count"] += 1
                self._gain = 1.0
                self._partial_ducking = False
                reason = str(rec.get("reason", "vad"))
                partial = str(rec.get("partial_text", "")).strip()
                self._visual_status = "BARGE_IN"
                if reason == "kws":
                    self._status_detail = "多人模式唤醒打断 · 正在清空播报队列"
                elif partial:
                    self._status_detail = f"实质插话「{partial}」· 立即停播并截断历史"
                else:
                    self._status_detail = "检测到插话 · 立即停播并截断历史"
            elif ev == "barge_in_stopped":
                if turn_id in self._turn_barge_t0:
                    stop_ms = round(max(0.0, t_ms - self._turn_barge_t0[turn_id]), 2)
                    self._metrics["last_barge_in_ms"] = stop_ms
                    self._status_detail = f"打断停播完成（软件停播 {stop_ms:.2f} ms）· 切入聆听"
            elif ev == "turn_committed":
                committed_text = str(rec.get("committed_text", "")).strip()
                interrupted = bool(rec.get("interrupted", False))
                if committed_text:
                    self._upsert_assistant_msg(turn_id, final_text=committed_text, interrupted=interrupted)

            if ev in _FEED_EVENTS:
                self._events.appendleft({
                    "event": ev,
                    "t_mono_ms": round(t_ms, 1),
                    "summary": self._summarize_event(ev, rec),
                })

            self._broadcast_unlocked()

    @staticmethod
    def _summarize_event(ev: str, rec: dict[str, Any]) -> str:
        if ev == "mode_changed":
            return f"热切模式 → {'单人模式' if rec.get('mode') == 'single' else '多人模式'}"
        if ev == "history_cleared":
            return "已清空对话历史与上下文"
        if ev == "kws_wakeup":
            return f"唤醒词命中：{rec.get('keyword', '')}"
        if ev == "kws_barge_in":
            return f"播报期唤醒打断：{rec.get('keyword', '')}"
        if ev == "asr_final":
            return f"用户：{rec.get('text', '')}"
        if ev == "route_done":
            return f"意图路由：{'FAQ 知识库' if rec.get('route') == 'qa' else 'Qwen3 开放对话'}"
        if ev == "qa_result":
            return f"FAQ 检索得分：{rec.get('score', 0):.2f} (margin {rec.get('margin', 0):.2f})"
        if ev == "ducking_start":
            return f"软打断触发：音量压低至 {int(round(float(rec.get('gain', 0.3)) * 100))}%"
        if ev == "backchannel_ignored":
            return f"附和语忽略：「{rec.get('text', '')}」({rec.get('speech_ms', 0)} ms) → 续播"
        if ev == "barge_in_triggered":
            pt = rec.get("partial_text")
            return f"触发真打断（{rec.get('reason', 'vad')}{f' · {pt}' if pt else ''}）"
        if ev == "barge_in_stopped":
            return "播报队列清空停播完成"
        if ev == "turn_committed":
            return "历史已字级截断写回" if rec.get("interrupted") else "本轮播报完成"
        if ev == "aec_warmup_done":
            return "PipeWire 回声消除预热完成"
        return ev


def _guess_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>树莓派 4B 纯离线全双工语音交互系统 · 实时演示</title>
<style>
  :root {
    --bg-a: #f6f7fb;
    --bg-b: #eef2fa;
    --glass: rgba(255, 255, 255, 0.78);
    --glass-strong: rgba(255, 255, 255, 0.92);
    --surface-sub: rgba(15, 23, 42, 0.035);
    --ink: #0c1222;
    --ink-2: #475569;
    --muted: #8b98ad;
    --hairline: rgba(15, 23, 42, 0.075);
    --shadow-lg: 0 24px 60px rgba(15, 32, 68, 0.08), 0 2px 8px rgba(15, 32, 68, 0.04);
    --shadow-sm: 0 4px 16px rgba(15, 32, 68, 0.05);
    --accent: #0f3d91;
    --accent-rgb: 15, 61, 145;
  }
  body.dark {
    --bg-a: #070b14;
    --bg-b: #0e1628;
    --glass: rgba(18, 26, 44, 0.72);
    --glass-strong: rgba(22, 32, 54, 0.88);
    --surface-sub: rgba(255, 255, 255, 0.045);
    --ink: #f8fafc;
    --ink-2: #cbd5e1;
    --muted: #64748b;
    --hairline: rgba(255, 255, 255, 0.08);
    --shadow-lg: 0 28px 70px rgba(0, 0, 0, 0.45);
    --shadow-sm: 0 4px 16px rgba(0, 0, 0, 0.25);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "PingFang SC", "Microsoft YaHei UI", sans-serif;
    background:
      radial-gradient(60% 60% at 12% 8%, rgba(var(--accent-rgb), 0.10), transparent 65%),
      radial-gradient(50% 50% at 88% 92%, rgba(99, 102, 241, 0.08), transparent 65%),
      linear-gradient(160deg, var(--bg-a), var(--bg-b));
    color: var(--ink);
    height: 100vh;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    padding: 22px 32px 24px;
    gap: 20px;
    transition: background 0.5s ease, color 0.3s ease;
    -webkit-font-smoothing: antialiased;
  }

  /* Top Navigation Bar */
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    flex-shrink: 0;
  }
  .brand { display: flex; align-items: center; gap: 14px; }
  .emblem {
    width: 40px; height: 40px; border-radius: 13px;
    background: linear-gradient(145deg, #0b2452, #2563eb);
    color: #fff; font-size: 14px; font-weight: 800; letter-spacing: 0.5px;
    display: grid; place-items: center;
    box-shadow: 0 8px 20px rgba(37, 99, 235, 0.28);
  }
  .brand-title { font-size: 18px; font-weight: 700; letter-spacing: -0.3px; }
  .brand-sub { font-size: 12px; color: var(--muted); margin-top: 2px; letter-spacing: 0.2px; }

  .nav-right { display: flex; align-items: center; gap: 10px; }

  /* Sliding Segmented Control */
  .seg-wrap {
    position: relative;
    display: grid;
    grid-template-columns: 1fr 1fr;
    padding: 4px;
    border-radius: 999px;
    background: var(--glass-strong);
    border: 1px solid var(--hairline);
    box-shadow: var(--shadow-sm);
    backdrop-filter: blur(16px);
    min-width: 288px;
  }
  .seg-thumb {
    position: absolute;
    top: 4px; left: 4px; bottom: 4px;
    width: calc(50% - 4px);
    border-radius: 999px;
    background: linear-gradient(135deg, #0b2452, #1d4ed8);
    box-shadow: 0 6px 16px rgba(29, 78, 216, 0.28);
    transition: transform 0.32s cubic-bezier(0.22, 1, 0.36, 1), background 0.3s ease;
    pointer-events: none;
  }
  .seg-wrap.multi .seg-thumb {
    transform: translateX(100%);
    background: linear-gradient(135deg, #5b21b6, #7c3aed);
    box-shadow: 0 6px 16px rgba(124, 58, 237, 0.32);
  }
  .seg-btn {
    position: relative; z-index: 1;
    border: none; background: transparent;
    padding: 9px 16px; border-radius: 999px;
    font-size: 13.5px; font-weight: 600;
    color: var(--ink-2); cursor: pointer;
    transition: color 0.25s ease;
    white-space: nowrap;
  }
  .seg-btn.active { color: #fff; }
  .seg-btn:disabled { opacity: 0.35; cursor: not-allowed; }

  .pill-btn {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 9px 14px; border-radius: 999px;
    background: var(--glass-strong); border: 1px solid var(--hairline);
    box-shadow: var(--shadow-sm); backdrop-filter: blur(16px);
    color: var(--ink-2); font-size: 12.5px; font-weight: 600;
    cursor: pointer; transition: transform 0.15s ease, color 0.2s ease;
  }
  .pill-btn:hover { color: var(--ink); transform: translateY(-1px); }
  .kbd {
    font-size: 11px; font-weight: 700; padding: 1px 6px; border-radius: 5px;
    background: var(--surface-sub); border: 1px solid var(--hairline); color: var(--ink);
  }
  .status-dot {
    width: 7px; height: 7px; border-radius: 50%; background: #10b981;
    box-shadow: 0 0 0 4px rgba(16, 185, 129, 0.18);
  }
  .status-dot.offline { background: #ef4444; box-shadow: 0 0 0 4px rgba(239, 68, 68, 0.2); }

  /* Main 2-Zone Stage */
  .stage {
    flex: 1; min-height: 0;
    display: grid;
    grid-template-columns: 420px 1fr;
    gap: 22px;
  }
  .glass-card {
    background: var(--glass);
    backdrop-filter: blur(24px) saturate(140%);
    -webkit-backdrop-filter: blur(24px) saturate(140%);
    border: 1px solid var(--hairline);
    border-radius: 28px;
    box-shadow: var(--shadow-lg);
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
  }

  /* Left Acoustic Core */
  .core-panel {
    padding: 26px 24px 22px;
    justify-content: space-between;
    position: relative;
  }
  .orb-stage {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    padding: 6px 0 10px;
  }
  .orb-wrap {
    position: relative;
    width: 230px;
    height: 230px;
    display: grid;
    place-items: center;
  }
  #orb-canvas { width: 230px; height: 230px; display: block; }
  .orb-center-badge {
    position: absolute;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1px;
    padding: 5px 12px;
    border-radius: 999px;
    background: var(--glass-strong);
    border: 1px solid var(--hairline);
    color: var(--ink);
    box-shadow: var(--shadow-sm);
    backdrop-filter: blur(10px);
    transition: all 0.25s ease;
  }
  .state-kicker {
    margin-top: 8px;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    color: var(--accent);
  }
  .state-headline {
    margin-top: 6px;
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -0.4px;
    color: var(--ink);
  }
  .state-desc {
    margin-top: 6px;
    font-size: 13.5px;
    color: var(--ink-2);
    min-height: 20px;
    line-height: 1.5;
  }

  /* Gain Slim Bar */
  .gain-strip {
    margin-top: 14px;
    padding: 12px 16px;
    border-radius: 16px;
    background: var(--surface-sub);
    border: 1px solid var(--hairline);
  }
  .gain-top {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 12px; color: var(--ink-2); margin-bottom: 8px;
  }
  .gain-top strong { font-size: 13px; color: var(--ink); font-variant-numeric: tabular-nums; }
  .gain-rail { height: 6px; border-radius: 99px; background: rgba(148,163,184,0.22); overflow: hidden; }
  .gain-bar {
    height: 100%; width: 100%; border-radius: 99px;
    background: var(--accent);
    transition: width 0.22s cubic-bezier(0.22, 1, 0.36, 1), background 0.25s ease;
  }

  /* 5-Stage Pipeline Stepper */
  .stepper {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 6px;
    margin-top: 14px;
  }
  .step {
    padding: 8px 4px;
    border-radius: 12px;
    text-align: center;
    font-size: 11px;
    font-weight: 600;
    color: var(--muted);
    background: var(--surface-sub);
    border: 1px solid transparent;
    transition: all 0.25s ease;
  }
  .step.on {
    color: var(--accent);
    background: rgba(var(--accent-rgb), 0.10);
    border-color: rgba(var(--accent-rgb), 0.28);
    transform: translateY(-1px);
  }

  /* Editorial Telemetry Strip */
  .metrics-grid {
    margin-top: 14px;
    padding-top: 16px;
    border-top: 1px solid var(--hairline);
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 14px 18px;
  }
  .metric-k { font-size: 11.5px; color: var(--muted); font-weight: 600; }
  .metric-v {
    margin-top: 4px;
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -0.6px;
    font-variant-numeric: tabular-nums;
    color: var(--ink);
  }
  .metric-v.accent { color: var(--accent); }

  /* Right Transcript Stage */
  .chat-panel { position: relative; }
  .chat-hd {
    padding: 18px 26px;
    border-bottom: 1px solid var(--hairline);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .chat-hd-title { font-size: 15px; font-weight: 700; letter-spacing: -0.2px; }
  .chat-hd-meta { display: flex; align-items: center; gap: 10px; font-size: 12.5px; color: var(--muted); }
  .route-chip {
    padding: 4px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 700;
    background: var(--surface-sub); color: var(--ink-2);
  }
  .route-chip.qa { background: rgba(16,185,129,0.12); color: #059669; }
  .route-chip.chat { background: rgba(37,99,235,0.12); color: #2563eb; }

  .chat-scroll {
    flex: 1;
    overflow-y: auto;
    padding: 26px 28px;
    display: flex;
    flex-direction: column;
    gap: 20px;
  }
  .empty-state {
    margin: auto;
    text-align: center;
    max-width: 440px;
    color: var(--muted);
  }
  .empty-state h2 { font-size: 22px; font-weight: 700; color: var(--ink); margin-bottom: 10px; letter-spacing: -0.3px; }
  .empty-state p { font-size: 14.5px; line-height: 1.75; }

  .msg {
    display: flex; flex-direction: column; max-width: 82%;
    animation: msgIn 0.28s cubic-bezier(0.22, 1, 0.36, 1);
  }
  @keyframes msgIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
  .msg.user { align-self: flex-end; align-items: flex-end; }
  .msg.assistant { align-self: flex-start; align-items: flex-start; }
  .msg-label {
    display: flex; align-items: center; gap: 8px;
    font-size: 12px; font-weight: 600; color: var(--muted);
    margin-bottom: 7px; padding: 0 4px;
  }
  .badge { font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px; }
  .badge.qa   { background: rgba(16,185,129,0.12); color: #059669; }
  .badge.chat { background: rgba(37,99,235,0.12); color: #2563eb; }
  .badge.cut  { background: rgba(239,68,68,0.12); color: #dc2626; }

  .bubble {
    padding: 15px 21px;
    border-radius: 22px;
    font-size: 20px;
    line-height: 1.6;
    letter-spacing: -0.1px;
    word-break: break-word;
  }
  .msg.user .bubble {
    background: linear-gradient(135deg, #0b2452, #1d4ed8);
    color: #fff;
    border-bottom-right-radius: 6px;
    box-shadow: 0 10px 24px rgba(29, 78, 216, 0.22);
  }
  .msg.assistant .bubble {
    background: var(--glass-strong);
    color: var(--ink);
    border: 1px solid var(--hairline);
    border-bottom-left-radius: 6px;
    box-shadow: var(--shadow-sm);
  }
  .msg.interrupted .bubble {
    border-color: rgba(239, 68, 68, 0.32);
    background: rgba(239, 68, 68, 0.045);
  }

  /* Bottom Floating ASR + Micro Event Ticker */
  .chat-footer {
    border-top: 1px solid var(--hairline);
    background: var(--glass-strong);
    padding: 14px 24px 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .asr-line {
    display: flex; align-items: center; gap: 12px; min-height: 30px;
  }
  .asr-pill {
    font-size: 11.5px; font-weight: 700; padding: 4px 11px; border-radius: 999px;
    background: rgba(16, 185, 129, 0.12); color: #059669; white-space: nowrap;
  }
  .asr-pill.duck { background: rgba(234, 88, 12, 0.15); color: #ea580c; }
  .asr-val { font-size: 17px; font-weight: 600; color: var(--ink); }
  .asr-val.idle { font-weight: 400; color: var(--muted); }

  .ticker {
    display: flex; align-items: center; gap: 8px;
    overflow: hidden; white-space: nowrap;
    padding-top: 8px; border-top: 1px solid var(--hairline);
  }
  .ticker-item {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 12px; color: var(--ink-2);
    padding: 4px 10px; border-radius: 999px;
    background: var(--surface-sub);
    flex-shrink: 0;
  }
  .ticker-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); }
  .ticker-ts { color: var(--muted); font-variant-numeric: tabular-nums; font-size: 11px; }
</style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <div class="emblem">21</div>
      <div>
        <div class="brand-title">树莓派 4B 纯离线全双工语音交互系统</div>
        <div class="brand-sub">Zipformer-14M · BGE-ONNX · Qwen3-0.6B · Matcha-Baker 22.05 kHz · PipeWire AEC</div>
      </div>
    </div>
    <div class="nav-right">
      <div id="seg-wrap" class="seg-wrap single">
        <div class="seg-thumb"></div>
        <button id="btn-single" class="seg-btn active" onclick="switchMode('single')">单人免唤醒</button>
        <button id="btn-multi" class="seg-btn" onclick="switchMode('multi')">多人唤醒</button>
      </div>
      <div class="pill-btn" onclick="toggleShortcut()" title="按键盘 M 键热切模式">
        <span class="kbd">M</span><span>热切</span>
      </div>
      <div class="pill-btn" onclick="clearHistory()" title="按键盘 C 键一键清空对话历史与上下文">
        <span class="kbd">C</span><span>清空</span>
      </div>
      <button id="theme-btn" class="pill-btn" onclick="toggleTheme()">暗夜</button>
      <div class="pill-btn" style="cursor:default">
        <span id="conn-dot" class="status-dot"></span><span id="conn-text">在线</span>
      </div>
    </div>
  </header>

  <main class="stage">
    <section class="glass-card core-panel">
      <div class="orb-stage">
        <div class="orb-wrap">
          <canvas id="orb-canvas" width="460" height="460"></canvas>
          <div id="orb-badge" class="orb-center-badge">100%</div>
        </div>
        <div id="state-kicker" class="state-kicker">SINGLE · LISTENING</div>
        <div id="state-headline" class="state-headline">单人免唤醒聆听中</div>
        <div id="state-desc" class="state-desc">随时开口说话，播报中支持附和续播与毫秒打断</div>
      </div>

      <div>
        <div class="gain-strip">
          <div class="gain-top">
            <span>外放音量动态增益（40 ms 平滑淡变）</span>
            <strong id="gain-text">100%</strong>
          </div>
          <div class="gain-rail"><div id="gain-bar" class="gain-bar"></div></div>
        </div>

        <div class="stepper" aria-label="实时流水线阶段">
          <div id="st-aec" class="step on">回消采集</div>
          <div id="st-asr" class="step on">流式识别</div>
          <div id="st-route" class="step">意图路由</div>
          <div id="st-gen" class="step">问答/生成</div>
          <div id="st-tts" class="step">流式播报</div>
        </div>

        <div class="metrics-grid">
          <div>
            <div class="metric-k">最近首句文本</div>
            <div id="kpi-ttft" class="metric-v">--</div>
          </div>
          <div>
            <div class="metric-k">最近首段出声</div>
            <div id="kpi-ttfa" class="metric-v accent">--</div>
          </div>
          <div>
            <div class="metric-k">最近打断停播</div>
            <div id="kpi-stop" class="metric-v">--</div>
          </div>
          <div>
            <div class="metric-k">附和 / 打断 / 唤醒</div>
            <div id="kpi-counts" class="metric-v">0 / 0 / 0</div>
          </div>
        </div>
      </div>
    </section>

    <section class="glass-card chat-panel">
      <div class="chat-hd">
        <span class="chat-hd-title">实时对话与字级截断字幕</span>
        <div class="chat-hd-meta">
          <span id="route-chip" class="route-chip">等待路由</span>
          <span id="turn-counter">0 轮对话</span>
        </div>
      </div>

      <div id="chat-body" class="chat-scroll">
        <div class="empty-state">
          <h2>你好，我是小派</h2>
          <p>当前运行在树莓派 4B 100% 离线全双工链路。<br/>单人模式可直接开口并测试附和续播；按 <strong>M</strong> 键可 0 延迟切换至多人唤醒门控模式。</p>
        </div>
      </div>

      <div class="chat-footer">
        <div class="asr-line">
          <span id="partial-tag" class="asr-pill">流式识别</span>
          <span id="partial-text" class="asr-val idle">等待说话…</span>
        </div>
        <div id="ticker" class="ticker">
          <span class="ticker-item"><span class="ticker-dot"></span><span>系统就绪，等待语音事件</span></span>
        </div>
      </div>
    </section>
  </main>

<script>
const THEMES = {
  IDLE:        { rgb: "100, 116, 139", hex: "#64748b", title: "多人待机中", amp: 0.18, speed: 0.9, scale: 0.88, badge: "IDLE" },
  LISTENING:   { rgb: "5, 150, 105",   hex: "#059669", title: "正在聆听", amp: 0.58, speed: 2.0, scale: 1.00, badge: "MIC" },
  THINKING:    { rgb: "217, 119, 6",   hex: "#d97706", title: "路由与推理中", amp: 0.42, speed: 3.1, scale: 0.96, badge: "AI" },
  SPEAKING:    { rgb: "2, 132, 199",   hex: "#0284c7", title: "流式播报中", amp: 0.88, speed: 2.4, scale: 1.04, badge: "100%" },
  DUCKING:     { rgb: "234, 88, 12",   hex: "#ea580c", title: "压低音量 · 附和试听", amp: 0.35, speed: 2.8, scale: 0.72, badge: "30%" },
  BACKCHANNEL: { rgb: "13, 148, 136",  hex: "#0d9488", title: "附和忽略 · 恢复续播", amp: 0.78, speed: 2.2, scale: 1.04, badge: "续播" },
  BARGE_IN:    { rgb: "220, 38, 38",   hex: "#dc2626", title: "真打断 · 毫秒停播", amp: 0.14, speed: 1.2, scale: 0.84, badge: "STOP" },
  WAKEUP:      { rgb: "124, 58, 237",  hex: "#7c3aed", title: "唤醒词命中", amp: 0.92, speed: 3.0, scale: 1.08, badge: "唤醒" },
};

let latestState = null;
let curTheme = THEMES.LISTENING;
let smoothScale = 1.0;
let smoothAmp = 0.5;

// 60fps Organic Acoustic Orb Canvas
const canvas = document.getElementById("orb-canvas");
const ctx = canvas.getContext("2d");
let tAnim = 0;

function drawOrb() {
  tAnim += 0.018 * curTheme.speed;
  smoothScale += (curTheme.scale - smoothScale) * 0.08;
  smoothAmp += (curTheme.amp - smoothAmp) * 0.08;

  const w = canvas.width, h = canvas.height;
  const cx = w / 2, cy = h / 2;
  ctx.clearRect(0, 0, w, h);

  // Soft outer ambient halo
  const baseR = 112 * smoothScale;
  const grad = ctx.createRadialGradient(cx, cy, baseR * 0.2, cx, cy, baseR * 1.65);
  grad.addColorStop(0, `rgba(${curTheme.rgb}, 0.24)`);
  grad.addColorStop(0.55, `rgba(${curTheme.rgb}, 0.09)`);
  grad.addColorStop(1, `rgba(${curTheme.rgb}, 0)`);
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(cx, cy, baseR * 1.65, 0, Math.PI * 2);
  ctx.fill();

  // 3 organic harmonic rings
  for (let layer = 0; layer < 3; layer++) {
    const r0 = baseR * (0.78 + layer * 0.15);
    const alpha = 0.52 - layer * 0.14;
    ctx.beginPath();
    const pts = 72;
    for (let i = 0; i <= pts; i++) {
      const ang = (i / pts) * Math.PI * 2;
      const n1 = Math.sin(ang * 3 + tAnim + layer * 1.3);
      const n2 = Math.cos(ang * 5 - tAnim * 1.4 + layer * 2.1);
      const r = r0 + (n1 * 8 + n2 * 5) * smoothAmp;
      const x = cx + Math.cos(ang) * r;
      const y = cy + Math.sin(ang) * r;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fillStyle = `rgba(${curTheme.rgb}, ${alpha * 0.22})`;
    ctx.fill();
    ctx.lineWidth = layer === 0 ? 3 : 2;
    ctx.strokeStyle = `rgba(${curTheme.rgb}, ${alpha})`;
    ctx.stroke();
  }

  // Inner frosted core
  const coreGrad = ctx.createLinearGradient(cx - baseR * 0.6, cy - baseR * 0.6, cx + baseR * 0.6, cy + baseR * 0.6);
  coreGrad.addColorStop(0, `rgba(${curTheme.rgb}, 0.34)`);
  coreGrad.addColorStop(1, `rgba(${curTheme.rgb}, 0.10)`);
  ctx.beginPath();
  ctx.arc(cx, cy, baseR * 0.58, 0, Math.PI * 2);
  ctx.fillStyle = coreGrad;
  ctx.fill();

  requestAnimationFrame(drawOrb);
}
requestAnimationFrame(drawOrb);

function fmtMs(v) {
  if (v === null || v === undefined) return "--";
  return v >= 1000 ? (v / 1000).toFixed(2) + " s" : v.toFixed(1) + " ms";
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function toggleTheme() {
  const dark = document.body.classList.toggle("dark");
  document.getElementById("theme-btn").textContent = dark ? "浅色" : "暗夜";
}

function toggleShortcut() {
  if (!latestState) return;
  const next = latestState.mode === "single" ? "multi" : "single";
  if (next === "single" || latestState.can_switch_mode) switchMode(next);
}

function updateStepper(vs) {
  const map = {
    IDLE:        ["st-aec"],
    LISTENING:   ["st-aec", "st-asr"],
    WAKEUP:      ["st-aec", "st-asr"],
    THINKING:    ["st-route", "st-gen"],
    SPEAKING:    ["st-tts"],
    DUCKING:     ["st-aec", "st-asr", "st-tts"],
    BACKCHANNEL: ["st-tts"],
    BARGE_IN:    ["st-aec", "st-asr"],
  };
  const on = new Set(map[vs] || ["st-aec"]);
  for (const id of ["st-aec", "st-asr", "st-route", "st-gen", "st-tts"]) {
    document.getElementById(id).classList.toggle("on", on.has(id));
  }
}

function render(st) {
  latestState = st;
  const seg = document.getElementById("seg-wrap");
  seg.className = "seg-wrap " + (st.mode === "multi" ? "multi" : "single");
  const btnS = document.getElementById("btn-single");
  const btnM = document.getElementById("btn-multi");
  btnS.classList.toggle("active", st.mode === "single");
  btnM.classList.toggle("active", st.mode === "multi");
  btnM.disabled = !st.can_switch_mode && st.mode !== "multi";

  const vs = st.visual_status || st.state || "LISTENING";
  curTheme = THEMES[vs] || THEMES.LISTENING;
  document.documentElement.style.setProperty("--accent", curTheme.hex);
  document.documentElement.style.setProperty("--accent-rgb", curTheme.rgb);

  const pct = Math.round((st.gain ?? 1.0) * 100);
  document.getElementById("orb-badge").textContent = vs === "SPEAKING" || vs === "DUCKING" ? pct + "%" : curTheme.badge;
  document.getElementById("state-kicker").textContent = `${st.mode === "single" ? "SINGLE MODE" : "MULTI MODE"} · ${vs}`;
  document.getElementById("state-headline").textContent = curTheme.title;
  document.getElementById("state-desc").textContent = st.status_detail || "";

  document.getElementById("gain-text").textContent = pct + "%";
  document.getElementById("gain-bar").style.width = pct + "%";
  updateStepper(vs);

  const routeChip = document.getElementById("route-chip");
  if (st.current_route === "qa") {
    routeChip.className = "route-chip qa";
    routeChip.textContent = "FAQ 知识库";
  } else if (st.current_route === "chat") {
    routeChip.className = "route-chip chat";
    routeChip.textContent = "Qwen3-0.6B 对话";
  } else {
    routeChip.className = "route-chip";
    routeChip.textContent = "等待路由";
  }

  const chat = document.getElementById("chat-body");
  if (!st.messages || st.messages.length === 0) {
    chat.innerHTML = `<div class="empty-state"><h2>你好，我是小派</h2><p>当前运行在树莓派 4B 100% 离线全双工链路。<br/>单人模式可直接开口并测试附和续播；按 <strong>M</strong> 键可 0 延迟切换至多人唤醒门控模式。</p></div>`;
  } else {
    chat.innerHTML = st.messages.map(m => {
      const isUser = m.role === "user";
      const routeTag = !isUser && m.route
        ? `<span class="badge ${m.route === 'qa' ? 'qa' : 'chat'}">${m.route === 'qa' ? 'FAQ 知识库' : 'Qwen3-0.6B'}</span>`
        : "";
      const cutTag = m.interrupted ? `<span class="badge cut">字级截断</span>` : "";
      return `<div class="msg ${isUser ? 'user' : 'assistant'} ${m.interrupted ? 'interrupted' : ''}">
        <div class="msg-label"><span>${isUser ? '用户' : '小派助手'}</span>${routeTag}${cutTag}</div>
        <div class="bubble">${escapeHtml(m.text)}</div>
      </div>`;
    }).join("");
    chat.scrollTop = chat.scrollHeight;
  }

  const pTag = document.getElementById("partial-tag");
  const pTxt = document.getElementById("partial-text");
  pTag.classList.toggle("duck", !!st.partial_ducking);
  pTag.textContent = st.partial_ducking ? "附和试听" : "流式识别";
  const ph = st.state === "IDLE" ? "等待唤醒词（你好小派 / 小派小派）…" : "等待说话…";
  pTxt.textContent = st.partial_text || ph;
  pTxt.classList.toggle("idle", !st.partial_text);

  const m = st.metrics || {};
  document.getElementById("turn-counter").textContent = `${m.turns || 0} 轮对话`;
  document.getElementById("kpi-ttft").textContent = fmtMs(m.last_ttft_ms);
  document.getElementById("kpi-ttfa").textContent = fmtMs(m.last_ttfa_ms);
  document.getElementById("kpi-stop").textContent = fmtMs(m.last_barge_in_ms);
  document.getElementById("kpi-counts").textContent = `${m.backchannel_count || 0} / ${m.barge_in_count || 0} / ${m.wakeup_count || 0}`;

  const ticker = document.getElementById("ticker");
  const evs = (st.events || []).slice(0, 4);
  if (evs.length) {
    ticker.innerHTML = evs.map(e =>
      `<span class="ticker-item"><span class="ticker-dot"></span><span>${escapeHtml(e.summary)}</span><span class="ticker-ts">${(e.t_mono_ms / 1000).toFixed(1)}s</span></span>`
    ).join("");
  }
}

async function switchMode(mode) {
  try {
    const res = await fetch("/api/mode", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({mode}),
    });
    if (res.ok) render(await res.json());
  } catch (err) {
    console.error("switchMode failed:", err);
  }
}

async function clearHistory() {
  try {
    const res = await fetch("/api/clear", {method: "POST"});
    if (res.ok) render(await res.json());
  } catch (err) {
    console.error("clearHistory failed:", err);
  }
}

document.addEventListener("keydown", (e) => {
  if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "m") toggleShortcut();
  if (k === "c") clearHistory();
});

function connectSSE() {
  const dot = document.getElementById("conn-dot");
  const txt = document.getElementById("conn-text");
  const es = new EventSource("/api/events");
  es.onopen = () => { dot.classList.remove("offline"); txt.textContent = "在线"; };
  es.onmessage = (ev) => { try { render(JSON.parse(ev.data)); } catch (_) {} };
  es.onerror = () => { dot.classList.add("offline"); txt.textContent = "重连中"; };
}

fetch("/api/state").then(r => r.json()).then(render).catch(() => {});
connectSSE();
</script>
</body>
</html>
"""


class DemoDashboardServer:
    """基于标准库 ThreadingHTTPServer + SSE 的轻量级实时大屏服务。"""

    def __init__(
        self,
        logger: EventLogger,
        *,
        set_mode: Callable[[str], bool] | None = None,
        clear_history: Callable[[], None] | None = None,
        initial_mode: str = "single",
        initial_state: str = "LISTENING",
        can_switch_mode: bool = False,
        host: str = "0.0.0.0",
        port: int = 8765,
    ):
        self.logger = logger
        self._set_mode = set_mode
        self._clear_history = clear_history
        self.host = host
        self.port = int(port)
        self.state = DashboardState(
            initial_mode=initial_mode,
            initial_state=initial_state,
            can_switch_mode=can_switch_mode,
        )
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._closed = threading.Event()

    @property
    def actual_port(self) -> int:
        if self._server is not None:
            return int(self._server.server_address[1])
        return self.port

    @property
    def url(self) -> str:
        ip = "127.0.0.1" if self.host in ("127.0.0.1", "localhost") else _guess_lan_ip()
        return f"http://{ip}:{self.actual_port}/"

    def start(self) -> str:
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    body = _DASHBOARD_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if path == "/api/state":
                    self._send_json(HTTPStatus.OK, dashboard.state.snapshot())
                    return

                if path == "/api/events":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    q = dashboard.state.subscribe()
                    try:
                        init_payload = json.dumps(dashboard.state.snapshot(), ensure_ascii=False)
                        self.wfile.write(f"data: {init_payload}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        while not dashboard._closed.is_set():
                            try:
                                msg = q.get(timeout=10.0)
                            except queue.Empty:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                                continue
                            if msg is None:
                                break
                            self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        dashboard.state.unsubscribe(q)
                    return

                self.send_error(HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/api/clear":
                    if dashboard._clear_history is not None:
                        dashboard._clear_history()
                    else:
                        logger_rec = {"event": "history_cleared", "t_mono_ms": 0.0}
                        dashboard.state.handle_event(logger_rec)
                    self._send_json(HTTPStatus.OK, dashboard.state.snapshot())
                    return
                if path != "/api/mode":
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(max(0, min(length, 4096)))
                try:
                    body = json.loads(raw.decode("utf-8") or "{}")
                except json.JSONDecodeError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid json"})
                    return
                mode = body.get("mode")
                if mode not in ("single", "multi"):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "mode must be 'single' or 'multi'"})
                    return
                if dashboard._set_mode is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "mode switching not enabled"})
                    return
                ok = dashboard._set_mode(mode)
                if not ok:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "cannot switch to multi without KWS"})
                    return
                self._send_json(HTTPStatus.OK, dashboard.state.snapshot())

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._server.daemon_threads = True
        self.logger.add_listener(self.state.handle_event)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def close(self) -> None:
        self._closed.set()
        self.logger.remove_listener(self.state.handle_event)
        self.state.close_subscribers()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
