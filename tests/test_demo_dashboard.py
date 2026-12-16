"""单元测试：单人/多人模式无重启热切 + 实时大屏 HTTP/SSE 看板。"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from core.demo_dashboard import DemoDashboardServer
from core.engine import State, VoiceAssistantEngine
from core.logger import EventLogger
from mocks.mock_modules import (
    EnergyMockVAD,
    MockASR,
    MockDialogue,
    MockPlayer,
    MockQA,
    MockRouter,
    MockTTS,
    ScriptedMockMic,
)


class _DummyKWS:
    def __init__(self) -> None:
        self.resets = 0

    def feed(self, frame):
        return None

    def reset(self) -> None:
        self.resets += 1

    def close(self) -> None:
        pass


def _make_engine(*, with_kws: bool = True, mode: str = "single"):
    logger = EventLogger(log_path=None, echo=False)
    kws = _DummyKWS() if with_kws else None
    engine = VoiceAssistantEngine(
        mic=ScriptedMockMic([], total_sec=0.1, realtime=False),
        vad=EnergyMockVAD(),
        asr=MockASR([]),
        router=MockRouter(),
        qa=MockQA(),
        dialogue=MockDialogue(),
        tts=MockTTS(),
        player=MockPlayer(),
        logger=logger,
        mode=mode,
        kws=kws,
        idle_wakeup=(mode == "multi" and with_kws),
    )
    return engine, logger, kws


def test_engine_hot_mode_switch_single_and_multi():
    engine, logger, kws = _make_engine(with_kws=True, mode="single")
    recorded: list[dict] = []
    logger.add_listener(recorded.append)

    assert engine.mode == "single"
    assert engine.state == State.LISTENING

    assert engine.set_mode("multi") is True
    assert engine.mode == "multi"
    assert engine.idle_wakeup is True
    assert engine.state == State.IDLE
    assert kws.resets >= 1

    assert engine.set_mode("single") is True
    assert engine.mode == "single"
    assert engine.idle_wakeup is False
    assert engine.state == State.LISTENING

    mode_events = [e for e in recorded if e["event"] == "mode_changed"]
    assert [e["mode"] for e in mode_events] == ["multi", "single"]


def test_engine_hot_mode_switch_rejects_multi_without_kws():
    engine, _, _ = _make_engine(with_kws=False, mode="single")
    assert engine.set_mode("multi") is False
    assert engine.mode == "single"
    assert engine.state == State.LISTENING


def test_dashboard_http_state_and_mode_api():
    engine, logger, _ = _make_engine(with_kws=True, mode="single")
    server = DemoDashboardServer(
        logger,
        set_mode=engine.set_mode,
        initial_mode=engine.mode,
        initial_state=engine.state.value,
        can_switch_mode=True,
        host="127.0.0.1",
        port=0,
    )
    url = server.start()
    try:
        # 1. HTML 首页可访问
        with urllib.request.urlopen(url, timeout=3) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "树莓派 4B 纯离线全双工语音交互系统" in html

        # 2. 注入模拟事件，校验大屏聚合状态
        logger.event("asr_endpoint", turn_id=1)
        logger.event("asr_final", turn_id=1, text="树莓派是什么")
        logger.event("route_done", turn_id=1, route="qa", text="树莓派是什么")
        logger.event("ducking_start", turn_id=1, gain=0.3)
        logger.event("backchannel_ignored", turn_id=1, text="好的", speech_ms=520)

        with urllib.request.urlopen(f"{url}api/state", timeout=3) as resp:
            st = json.loads(resp.read().decode("utf-8"))
            assert st["mode"] == "single"
            assert st["visual_status"] == "BACKCHANNEL"
            assert st["metrics"]["backchannel_count"] == 1
            assert st["messages"][-1]["text"] == "树莓派是什么"

        # 3. POST /api/mode 一键热切至多人模式
        req = urllib.request.Request(
            f"{url}api/mode",
            data=json.dumps({"mode": "multi"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            st2 = json.loads(resp.read().decode("utf-8"))
            assert st2["mode"] == "multi"
            assert st2["state"] == "IDLE"
            assert engine.mode == "multi"

        # 4. 非法模式返回 400
        bad_req = urllib.request.Request(
            f"{url}api/mode",
            data=json.dumps({"mode": "invalid"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req, timeout=3)
            assert False, "expected HTTP 400"
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        server.close()
