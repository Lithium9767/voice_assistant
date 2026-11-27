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
from dataclasses import dataclass, field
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


@dataclass
class _Turn:
    number: int
    cancelled: threading.Event = field(default_factory=threading.Event)
    sentences: queue.Queue[tuple[int, str] | None] = field(default_factory=queue.Queue)
    spoken: list[str] = field(default_factory=list)
    awaiting_playback: set[int] = field(default_factory=set)
    planned: int = 0
    audio_enqueued: bool = False
    committed: bool = False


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
        qa_margin_threshold: float = 0.0,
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
        self.qa_margin_threshold = qa_margin_threshold
        self.first_chunk_split_comma = first_chunk_split_comma
        self.min_first_chunk_chars = min_first_chunk_chars

        self.state = State.LISTENING
        self.history: List[TurnMessage] = []
        self.ring = AudioRingBuffer(max_seconds=max(1.5, preroll_sec + 0.5), frame_ms=FRAME_MS)

        self._lock = threading.RLock()
        # Backend instances can keep cancellation state and native model handles.
        self._dialogue_lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self._turn_id = 0
        self._next_sentence_id = 0
        self._turn: _Turn | None = None
        self._turn_worker: Optional[threading.Thread] = None
        self._tts_worker: Optional[threading.Thread] = None

        self.player.on_sentence_done(self._on_sentence_done)

    def _is_active(self, turn: _Turn) -> bool:
        return self._turn is turn and not turn.cancelled.is_set() and not turn.committed

    def _on_sentence_done(self, sentence_id: int, sentence_text: str) -> None:
        with self._lock:
            turn = self._turn
            if turn is None or not self._is_active(turn) or sentence_id not in turn.awaiting_playback:
                return
            turn.awaiting_playback.remove(sentence_id)
            turn.spoken.append(sentence_text)
            self.logger.event(
                "player_sentence_done", turn_id=turn.number, sentence_id=sentence_id, text=sentence_text
            )

    def _commit_assistant_history(self, turn: _Turn, *, interrupted: bool) -> None:
        with self._lock:
            if self._turn is not turn or turn.committed or (turn.cancelled.is_set() and not interrupted):
                return
            content = "".join(turn.spoken).strip()
            if interrupted:
                # A fragment can already be audible even if no full clause has completed.
                marker = "【被用户打断】" if turn.audio_enqueued else "【尚未出声即被用户打断】"
                content += marker
            if content:
                self.history.append(TurnMessage(role="assistant", content=content, interrupted=interrupted))
            turn.committed = True
            self.logger.event(
                "turn_committed",
                turn_id=turn.number,
                interrupted=interrupted,
                spoken_sentences=len(turn.spoken),
                planned_sentences=turn.planned,
                committed_text=content,
            )

    def _start_turn(self, user_text: str) -> None:
        with self._lock:
            self._turn_id += 1
            turn = _Turn(self._turn_id)
            self._turn = turn
            self.history.append(TurnMessage(role="user", content=user_text))
            self.state = State.THINKING
            history_snapshot = list(self.history[:-1])

        self.logger.event("state_change", turn_id=turn.number, state=State.THINKING.value)
        self._tts_worker = threading.Thread(target=self._tts_loop, args=(turn,), daemon=True)
        self._turn_worker = threading.Thread(
            target=self._dialogue_loop, args=(turn, history_snapshot, user_text), daemon=True
        )
        self._tts_worker.start()
        self._turn_worker.start()

    def _dialogue_loop(self, turn: _Turn, history_snapshot: List[TurnMessage], user_text: str) -> None:
        splitter = StreamingSentenceSplitter(
            first_chunk_split_comma=self.first_chunk_split_comma,
            min_first_chars=self.min_first_chunk_chars,
        )

        def emit_sentence(sentence: str) -> None:
            with self._lock:
                if not sentence or not self._is_active(turn):
                    return
                # Playback completion can arrive after a flush. IDs never repeat within a run.
                self._next_sentence_id += 1
                turn.planned += 1
                if turn.planned == 1:
                    self.logger.event("llm_first_sentence", turn_id=turn.number, sentence=sentence)
                turn.sentences.put((self._next_sentence_id, sentence))

        try:
            route = self.router.route(user_text)
            self.logger.event("route_done", turn_id=turn.number, route=route, text=user_text)
            if route == "qa" and not turn.cancelled.is_set():
                answer, score, margin = self.qa.answer(user_text)
                self.logger.event("qa_result", turn_id=turn.number, score=score, margin=margin)
                if answer and score >= self.qa_score_threshold and margin >= self.qa_margin_threshold:
                    if self.streaming:
                        for sentence in splitter.feed(answer) + splitter.flush():
                            emit_sentence(sentence)
                    else:
                        emit_sentence(answer)
                    return

            chunks: list[str] = []
            with self._dialogue_lock:
                if turn.cancelled.is_set():
                    return
                stream = self.dialogue.stream(history_snapshot, user_text)
                try:
                    for delta in stream:
                        if turn.cancelled.is_set():
                            return
                        if self.streaming:
                            for sentence in splitter.feed(delta):
                                emit_sentence(sentence)
                        else:
                            chunks.append(delta)
                finally:
                    close_stream = getattr(stream, "close", None)
                    if close_stream is not None:
                        close_stream()

            sentences = splitter.flush() if self.streaming else ["".join(chunks).strip()]
            for sentence in sentences:
                emit_sentence(sentence)
        finally:
            turn.sentences.put(None)

    def _tts_loop(self, turn: _Turn) -> None:
        first_audio = True
        while not turn.cancelled.is_set():
            item = turn.sentences.get()
            if item is None or turn.cancelled.is_set():
                break
            sentence_id, sentence = item
            produced_audio = False
            with self._synth_lock:
                with self._lock:
                    if not self._is_active(turn):
                        return
                    if self.state == State.THINKING:
                        self.vad.reset()
                        self.state = State.SPEAKING
                        self.logger.event("state_change", turn_id=turn.number, state=State.SPEAKING.value)

                for chunk in self.tts.synth(sentence):
                    with self._lock:
                        if not self._is_active(turn):
                            return
                        if first_audio:
                            self.logger.event("tts_first_chunk", turn_id=turn.number, sentence_id=sentence_id)
                        self.player.play(chunk, sentence_id=sentence_id, sentence_text=sentence)
                        produced_audio = True
                        turn.audio_enqueued = True
                        if first_audio:
                            self.logger.event("player_first_audio", turn_id=turn.number, sentence_id=sentence_id)
                            first_audio = False

                with self._lock:
                    if produced_audio and self._is_active(turn):
                        turn.awaiting_playback.add(sentence_id)
                        self.player.mark_sentence_end(sentence_id, sentence)

        if turn.cancelled.is_set():
            return
        self.player.wait_idle(timeout=30.0)
        with self._lock:
            if not self._is_active(turn):
                return
            if turn.awaiting_playback:
                self.player.flush()
                self.logger.event(
                    "player_unconfirmed", turn_id=turn.number, sentences=len(turn.awaiting_playback)
                )
            self._commit_assistant_history(turn, interrupted=False)
            self.asr.reset()
            self.state = State.LISTENING
            self.logger.event("state_change", turn_id=turn.number, state=State.LISTENING.value)

    def _trigger_barge_in(self) -> None:
        with self._lock:
            turn = self._turn
            if turn is None or not self._is_active(turn) or self.state != State.SPEAKING:
                return
            self.logger.event("barge_in_triggered", turn_id=turn.number)
            turn.cancelled.set()
            turn.sentences.put(None)

        self.player.flush()
        self.tts.cancel()
        self.dialogue.cancel()
        self.logger.event("barge_in_stopped", turn_id=turn.number)
        self._commit_assistant_history(turn, interrupted=True)

        self.asr.reset()
        preroll_frames = self.ring.preroll(self.preroll_sec)
        for frame in preroll_frames:
            self.asr.feed(frame)
        self.logger.event(
            "preroll_replayed",
            turn_id=turn.number,
            frames=len(preroll_frames),
            preroll_ms=len(preroll_frames) * FRAME_MS,
        )

        with self._lock:
            self.state = State.LISTENING
            self.logger.event("state_change", turn_id=turn.number, state=State.LISTENING.value)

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
            with self._lock:
                if self._turn is not None:
                    self._commit_assistant_history(self._turn, interrupted=False)
        finally:
            with self._lock:
                if self._turn is not None and self._is_active(self._turn):
                    self._turn.cancelled.set()
                    self._turn.sentences.put(None)
                    self.tts.cancel()
                    self.dialogue.cancel()
            self.logger.event("engine_stop", total_turns=self._turn_id)
            self.player.close()
            self.mic.close()
