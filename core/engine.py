"""全双工流式可打断语音交互核心状态机（对应实践方案第 2 节与附录 A）。

状态机：
    LISTENING ──(判停)──► THINKING ──(首句文本到达)──► SPEAKING
        ▲                                                 │
        └── 打断：停播、取消生成、截断历史、预滚补帧 ◄──────┘

通过配置项 streaming / barge_in，同一套引擎可直接运行：
- B0：streaming=False, barge_in=False（整句串行保底版）
- B2：streaming=True,  barge_in=False（流式分句 + 预合成）
- B3/B4：streaming=True, barge_in=True（流式 + VAD 低成本打断 + 历史截断）
"""

from __future__ import annotations

import queue
import threading
import time
from enum import Enum
from typing import List, Optional

from core.audio_ring import AudioRingBuffer
from core.interfaces import (
    ASR,
    AudioSource,
    Dialogue,
    FRAME_MS,
    Player,
    QA,
    Router,
    TTS,
    TurnMessage,
    VAD,
)
from core.logger import EventLogger
from core.sentence_splitter import StreamingSentenceSplitter


class State(str, Enum):
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"


class VoiceAssistantEngine:
    def __init__(
        self,
        mic: AudioSource,
        vad: VAD,
        asr: ASR,
        router: Router,
        qa: QA,
        dialogue: Dialogue,
        tts: TTS,
        player: Player,
        logger: EventLogger,
        *,
        streaming: bool = True,
        barge_in: bool = True,
        vad_threshold: float = 0.5,
        trigger_frames: int = 6,
        preroll_sec: float = 0.8,
        qa_score_threshold: float = 0.65,
        first_chunk_split_comma: bool = True,
        min_first_chunk_chars: int = 4,
    ):
        self.mic = mic
        self.vad = vad
        self.asr = asr
        self.router = router
        self.qa = qa
        self.dialogue = dialogue
        self.tts = tts
        self.player = player
        self.logger = logger

        self.streaming = streaming
        self.barge_in = barge_in
        self.vad_threshold = vad_threshold
        self.trigger_frames = trigger_frames
        self.preroll_sec = preroll_sec
        self.qa_score_threshold = qa_score_threshold
        self.first_chunk_split_comma = first_chunk_split_comma
        self.min_first_chunk_chars = min_first_chunk_chars

        self.state = State.LISTENING
        self.history: List[TurnMessage] = []
        self.ring = AudioRingBuffer(max_seconds=max(1.5, preroll_sec + 0.5), frame_ms=FRAME_MS)

        self._lock = threading.Lock()
        self._turn_id = 0
        self._spoken_sentences: List[str] = []
        self._all_planned_sentences: List[str] = []
        self._turn_cancel = threading.Event()
        self._turn_worker: Optional[threading.Thread] = None
        self._tts_worker: Optional[threading.Thread] = None
        self._sentence_queue: queue.Queue = queue.Queue()
        self._history_committed = True

        self.player.on_sentence_done(self._on_sentence_done)

    def _on_sentence_done(self, sentence_id: int, sentence_text: str) -> None:
        with self._lock:
            if self._turn_cancel.is_set():
                return
            self._spoken_sentences.append(sentence_text)
            self.logger.event(
                "player_sentence_done",
                turn_id=self._turn_id,
                sentence_id=sentence_id,
                text=sentence_text,
            )

    def _commit_assistant_history(self, interrupted: bool) -> None:
        with self._lock:
            if self._history_committed:
                return
            spoken_text = "".join(self._spoken_sentences).strip()
            if interrupted:
                content = f"{spoken_text}【被用户打断】" if spoken_text else "【尚未出声即被用户打断】"
            else:
                content = spoken_text or "".join(self._all_planned_sentences).strip()
            if content:
                self.history.append(
                    TurnMessage(role="assistant", content=content, interrupted=interrupted)
                )
            self._history_committed = True
            self.logger.event(
                "turn_committed",
                turn_id=self._turn_id,
                interrupted=interrupted,
                spoken_sentences=len(self._spoken_sentences),
                planned_sentences=len(self._all_planned_sentences),
                committed_text=content,
            )

    def _start_turn(self, user_text: str) -> None:
        with self._lock:
            self._turn_id += 1
            turn_id = self._turn_id
            self._spoken_sentences = []
            self._all_planned_sentences = []
            self._history_committed = False
            self._turn_cancel.clear()
            self.history.append(TurnMessage(role="user", content=user_text))
            self.state = State.THINKING
            history_snapshot = list(self.history[:-1])

        self._sentence_queue = queue.Queue()
        self.logger.event("state_change", turn_id=turn_id, state=State.THINKING.value)

        # TTS 消费线程：从句队列取句并合成送入播放队列（实现边播边预合成）
        self._tts_worker = threading.Thread(
            target=self._tts_loop, args=(turn_id,), daemon=True
        )
        self._tts_worker.start()

        # 路由 + 问答/对话生成线程
        self._turn_worker = threading.Thread(
            target=self._dialogue_loop, args=(turn_id, history_snapshot, user_text), daemon=True
        )
        self._turn_worker.start()

    def _dialogue_loop(self, turn_id: int, history_snapshot: List[TurnMessage], user_text: str) -> None:
        route = self.router.route(user_text)
        self.logger.event("route_done", turn_id=turn_id, route=route, text=user_text)

        splitter = StreamingSentenceSplitter(
            first_chunk_split_comma=self.first_chunk_split_comma,
            min_first_chars=self.min_first_chunk_chars,
        )
        first_sentence_logged = False
        sentence_idx = 0

        def emit_sentence(sent: str) -> None:
            nonlocal first_sentence_logged, sentence_idx
            if not sent or self._turn_cancel.is_set():
                return
            sentence_idx += 1
            with self._lock:
                self._all_planned_sentences.append(sent)
            if not first_sentence_logged:
                first_sentence_logged = True
                self.logger.event("llm_first_sentence", turn_id=turn_id, sentence=sent)
            self._sentence_queue.put((sentence_idx, sent))

        try:
            if route == "qa":
                ans, score, margin = self.qa.answer(user_text)
                self.logger.event("qa_result", turn_id=turn_id, score=score, margin=margin)
                if score >= self.qa_score_threshold and ans:
                    if self.streaming:
                        for s in splitter.feed(ans):
                            emit_sentence(s)
                        for s in splitter.flush():
                            emit_sentence(s)
                    else:
                        emit_sentence(ans)
                    self._sentence_queue.put(None)
                    return

            # 多轮对话（或 QA 未命中回退）
            if self.streaming:
                for delta in self.dialogue.stream(history_snapshot, user_text):
                    if self._turn_cancel.is_set():
                        break
                    for s in splitter.feed(delta):
                        emit_sentence(s)
                if not self._turn_cancel.is_set():
                    for s in splitter.flush():
                        emit_sentence(s)
            else:
                # B0 整句串行：等待完整对话回复生成完毕再一次性送入合成
                chunks: List[str] = []
                for delta in self.dialogue.stream(history_snapshot, user_text):
                    if self._turn_cancel.is_set():
                        break
                    chunks.append(delta)
                if not self._turn_cancel.is_set():
                    emit_sentence("".join(chunks).strip())
        finally:
            self._sentence_queue.put(None)

    def _tts_loop(self, turn_id: int) -> None:
        first_chunk_logged = False
        first_audio_logged = False

        while True:
            item = self._sentence_queue.get()
            if item is None or self._turn_cancel.is_set():
                break
            sent_id, sent_text = item

            with self._lock:
                if self.state == State.THINKING and not self._turn_cancel.is_set():
                    self.vad.reset()
                    self.state = State.SPEAKING
                    self.logger.event("state_change", turn_id=turn_id, state=State.SPEAKING.value)

            for chunk in self.tts.synth(sent_text):
                if self._turn_cancel.is_set():
                    break
                if not first_chunk_logged:
                    first_chunk_logged = True
                    self.logger.event("tts_first_chunk", turn_id=turn_id, sentence_id=sent_id)
                self.player.play(chunk, sentence_id=sent_id, sentence_text=sent_text)
                if not first_audio_logged:
                    first_audio_logged = True
                    self.logger.event("player_first_audio", turn_id=turn_id, sentence_id=sent_id)

            if not self._turn_cancel.is_set():
                self.player.mark_sentence_end(sent_id, sent_text)

        # 如果未被用户打断，等播放队列播完后正常提交完整历史并回到 LISTENING
        if not self._turn_cancel.is_set():
            self.player.wait_idle(timeout=30.0)
            if not self._turn_cancel.is_set():
                self._commit_assistant_history(interrupted=False)
                with self._lock:
                    if self._turn_id == turn_id and not self._turn_cancel.is_set():
                        self.asr.reset()
                        self.state = State.LISTENING
                        self.logger.event("state_change", turn_id=turn_id, state=State.LISTENING.value)

    def _trigger_barge_in(self) -> None:
        turn_id = self._turn_id
        self.logger.event("barge_in_triggered", turn_id=turn_id)
        self._turn_cancel.set()

        # 1. 立即停播并清空播放队列
        self.player.flush()
        # 2. 取消合成与对话生成
        self.tts.cancel()
        self.dialogue.cancel()
        self.logger.event("barge_in_stopped", turn_id=turn_id)

        # 3. 把已实际播出的句子截断写入对话历史，并标记【被用户打断】
        self._commit_assistant_history(interrupted=True)

        # 4. 重置识别器并把预滚缓冲里最近约 0.8s 音频补喂给识别器，保住用户开头的字
        self.asr.reset()
        preroll_frames = self.ring.preroll(self.preroll_sec)
        for pf in preroll_frames:
            self.asr.feed(pf)
        self.logger.event(
            "preroll_replayed",
            turn_id=turn_id,
            frames=len(preroll_frames),
            preroll_ms=len(preroll_frames) * FRAME_MS,
        )

        with self._lock:
            self.state = State.LISTENING
            self.logger.event("state_change", turn_id=turn_id, state=State.LISTENING.value)

    def run(self) -> None:
        """主采集与状态机循环（音频采集常开，驱动 LISTENING / SPEAKING 状态）。"""
        vad_hits = 0
        self.logger.event(
            "engine_start",
            streaming=self.streaming,
            barge_in=self.barge_in,
            trigger_frames=self.trigger_frames,
            preroll_sec=self.preroll_sec,
        )

        try:
            while True:
                frame = self.mic.read()
                if frame is None:
                    break
                self.ring.push(frame)

                cur_state = self.state
                if cur_state == State.LISTENING:
                    vad_hits = 0
                    self.asr.feed(frame)
                    if self.asr.endpoint():
                        self.logger.event("asr_endpoint", turn_id=self._turn_id + 1)
                        text = self.asr.final().strip()
                        self.logger.event("asr_final", turn_id=self._turn_id + 1, text=text)
                        self.asr.reset()
                        if text:
                            self._start_turn(text)

                elif cur_state == State.SPEAKING:
                    if not self.barge_in:
                        continue
                    # 播放期间仅运行轻量 VAD，不跑完整 ASR
                    prob = self.vad.is_speech(frame)
                    if prob >= self.vad_threshold:
                        vad_hits += 1
                    else:
                        vad_hits = 0

                    if vad_hits >= self.trigger_frames:
                        vad_hits = 0
                        self._trigger_barge_in()

            # 输入流结束后等待最后一轮自然播完
            if self._turn_worker is not None:
                self._turn_worker.join(timeout=15.0)
            if self._tts_worker is not None:
                self._tts_worker.join(timeout=15.0)
            self.player.wait_idle(timeout=15.0)
            if not self._history_committed:
                self._commit_assistant_history(interrupted=False)
        finally:
            self.logger.event("engine_stop", total_turns=self._turn_id)
            self.player.close()
            self.mic.close()
