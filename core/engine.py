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
import re
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from core import DEFAULT_BACKCHANNEL_MAX_MS
from core.audio_ring import AudioRingBuffer
from core.interfaces import (
    ASR,
    AudioSource,
    BackchannelFilter,
    Dialogue,
    DuplexMode,
    FRAME_MS,
    Player,
    QA,
    Router,
    TTS,
    TurnMessage,
    VAD,
    WakeWordDetector,
)
from core.logger import EventLogger
from core.sentence_splitter import StreamingSentenceSplitter


# An undecoded sound needs only the existing 700 ms of trailing silence for ASR.
MAX_EMPTY_TRANSCRIPT_SILENCE_MS = 700

# Ambiguous strings such as “书没派” are corrected only when used as a topic.
_ASR_NAMES = {
    "书没派": "树莓派",
    "难开大学": "南开大学",
    "很难开大学": "和南开大学",
    "卫星路": "卫津路",
    "未经路校区": "卫津路校区",
    "北洋圆": "北洋园",
}
_SINGLE_CHAR_NOISE_RE = re.compile(r"[\s，。！？、；：“”‘’（）()《》【】\[\],.!?;:'\"\-—_~～]+")
_ASR_NAME_PATTERN = re.compile("|".join(map(re.escape, _ASR_NAMES)))
_TOPIC_BEFORE = re.compile(r"(?:介绍一下|介绍|了解一下|说说|关于|对比一下|去参观)$")
_TOPIC_AFTER = re.compile(r"(?:是什么|是哪|是不是|有什么|有哪些|在哪|怎么样|怎么用|如何|能做什么|的(?:用途|功能|校区|历史|地址))")


def _correct_asr_names(text: str) -> str:
    def correct(match: re.Match[str]) -> str:
        before = text[:match.start()].rstrip()
        after = text[match.end():].lstrip()
        bare_name = not before and not after.strip("。！？.!?")
        if bare_name or _TOPIC_BEFORE.search(before) or _TOPIC_AFTER.match(after):
            return _ASR_NAMES[match.group()]
        return match.group()

    corrected = _ASR_NAME_PATTERN.sub(correct, text)
    # 同音字只在校区和餐厅同时出现时纠正，保留其他语境下的原词。
    return re.sub(r"(卫津路校区的?)求室去?(?=餐厅)", r"\1求是", corrected)


class State(str, Enum):
    IDLE = "IDLE"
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
    thinking_prompt_played: bool = False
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
        qa_margin_bypass_score: float = 0.85,
        mode: DuplexMode = "single",
        backchannel_filter: BackchannelFilter | None = None,
        kws: WakeWordDetector | None = None,
        ducking_gain: float = 0.3,
        backchannel_max_ms: int = DEFAULT_BACKCHANNEL_MAX_MS,
        idle_wakeup: bool = False,
        qa_reply_stream: Callable[[str, float, float, Sequence[TurnMessage]], Iterator[str]] | None = None,
        on_wakeup: Callable[[str], None] | None = None,
        on_chat_thinking: Callable[[], None] | None = None,
    ):
        self.mic = mic
        self.vad = vad
        self.asr = asr
        self.router = router
        self.qa = qa
        self.qa_reply_stream = qa_reply_stream
        self.on_wakeup = on_wakeup
        self.on_chat_thinking = on_chat_thinking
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
        self.qa_margin_bypass_score = qa_margin_bypass_score
        self.first_chunk_split_comma = first_chunk_split_comma
        self.min_first_chunk_chars = min_first_chunk_chars

        self.mode: DuplexMode = mode
        self.backchannel_filter = backchannel_filter
        self.kws = kws
        self.ducking_gain = float(ducking_gain)
        self.backchannel_max_ms = int(backchannel_max_ms)
        self.idle_wakeup = bool(idle_wakeup and kws is not None)

        self.state = State.IDLE if self.idle_wakeup else State.LISTENING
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
        self._asr_reset_pending = threading.Event()
        self._in_ducking = False
        self._capture_running = False

        self.player.on_sentence_done(self._on_sentence_done)

    def _request_input_reset(self) -> None:
        """调用者持有 _lock。原生识别流只能由采集线程在帧边界重建。"""
        self._asr_reset_pending.set()
        if self._in_ducking:
            self._in_ducking = False
            self._set_player_gain(1.0)
        if not self._capture_running and self.kws is not None:
            self.kws.reset()

    def set_mode(self, mode: DuplexMode) -> bool:
        """运行期无重启热切单人（single）与多人（multi）模式。"""
        if mode not in ("single", "multi"):
            raise ValueError(f"Unsupported duplex mode: {mode!r}")
        with self._lock:
            if mode == "multi" and self.kws is None:
                return False
            self.mode = mode
            self.idle_wakeup = mode == "multi" and self.kws is not None
            self._request_input_reset()
            if mode == "single" and self.state == State.IDLE:
                self.state = State.LISTENING
                self.logger.event("state_change", turn_id=self._turn_id, state=State.LISTENING.value)
            elif mode == "multi" and self.idle_wakeup and self.state == State.LISTENING:
                self.state = State.IDLE
                self.logger.event("state_change", turn_id=self._turn_id, state=State.IDLE.value)
            self.logger.event(
                "mode_changed",
                mode=self.mode,
                state=self.state.value,
                idle_wakeup=self.idle_wakeup,
            )
            return True

    def clear_history(self) -> None:
        """运行期一键清空对话历史与残余播报，供现场演示随时重置干净上下文。"""
        with self._lock:
            turn = self._turn
            if turn is not None and self._is_active(turn):
                turn.cancelled.set()
                turn.sentences.put(None)
                turn.committed = True
            self._turn = None
            self.history.clear()
            self._request_input_reset()
            self.player.flush()
            self.tts.cancel()
            self.dialogue.cancel()
            self.state = State.IDLE if self.mode == "multi" and self.idle_wakeup else State.LISTENING
        self.logger.event("history_cleared", mode=self.mode, state=self.state.value)
        self.logger.event("state_change", turn_id=self._turn_id, state=self.state.value)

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

    def _commit_assistant_history(
        self,
        turn: _Turn,
        *,
        interrupted: bool,
        progress: tuple[int | None, str, float] | None = None,
    ) -> None:
        with self._lock:
            if self._turn is not turn or turn.committed or (turn.cancelled.is_set() and not interrupted):
                return
            content = "".join(turn.spoken).strip()
            if interrupted:
                # 阶段二：若播放器实现了半句播放进度查询，则按字数比例截取正在播的那半句
                if progress is None:
                    prog_fn = getattr(self.player, "current_sentence_progress", None)
                    if prog_fn is not None:
                        progress = prog_fn()
                if progress is not None:
                    cur_sid, cur_text, cur_ratio = progress
                    if cur_sid is not None and cur_sid in turn.awaiting_playback and cur_text and 0.0 < cur_ratio < 1.0:
                        cut = max(1, min(len(cur_text), int(round(len(cur_text) * cur_ratio))))
                        content = (content + cur_text[:cut]).strip()
                # A fragment can already be audible even if no full clause has completed.
                if turn.audio_enqueued or content:
                    content += "【被用户打断】"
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
        user_text = _correct_asr_names(user_text)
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
        thinking_timer = None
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

        def play_if_still_thinking() -> None:
            with self._lock:
                if (self._is_active(turn) and self.state == State.THINKING
                        and not turn.planned and self.on_chat_thinking is not None):
                    self.on_chat_thinking()
                    turn.thinking_prompt_played = True

        try:
            accepted_answer = None
            route = self.router.route(user_text)
            self.logger.event("route_done", turn_id=turn.number, route=route, text=user_text)
            if route == "qa" and not turn.cancelled.is_set():
                answer, score, margin = self.qa.answer(user_text)
                self.logger.event("qa_result", turn_id=turn.number, score=score, margin=margin)
                if answer and score >= self.qa_score_threshold and (
                    score >= self.qa_margin_bypass_score or margin >= self.qa_margin_threshold
                ):
                    if self.qa_reply_stream is not None:
                        accepted_answer = answer
                    elif self.streaming:
                        for sentence in splitter.feed(answer) + splitter.flush():
                            emit_sentence(sentence)
                        return
                    else:
                        emit_sentence(answer)
                        return

            chunks: list[str] = []
            # 若上一轮被打断的 TTS 仍在后台收尾释放 C++ 线程，先等其释放锁，避免 4 核 CPU 抢核拖慢首字。
            with self._synth_lock:
                if turn.cancelled.is_set():
                    return
            with self._dialogue_lock:
                if turn.cancelled.is_set():
                    return
                if accepted_answer is not None:
                    stream = self.qa_reply_stream(accepted_answer, score, margin, history_snapshot)
                else:
                    if self.on_chat_thinking is not None:
                        thinking_timer = threading.Timer(0.8, play_if_still_thinking)
                        thinking_timer.daemon = True
                        thinking_timer.start()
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
        except Exception as exc:
            # 主动取消会关闭流式连接，不应把旧轮的异常当成新回复。
            with self._lock:
                if self._is_active(turn):
                    self.logger.event("dialogue_error", turn_id=turn.number, error=str(exc))
                    emit_sentence("抱歉，刚才没处理过来，请再说一遍。")
        finally:
            if thinking_timer is not None:
                thinking_timer.cancel()
            turn.sentences.put(None)

    def _tts_loop(self, turn: _Turn) -> None:
        first_audio = True
        while not turn.cancelled.is_set():
            item = turn.sentences.get()
            if item is None or turn.cancelled.is_set():
                break
            sentence_id, sentence = item
            produced_audio = False
            sentence_announced = False
            with self._synth_lock:
                with self._lock:
                    if not self._is_active(turn):
                        return

                for chunk in self.tts.synth(sentence):
                    with self._lock:
                        if not self._is_active(turn):
                            return
                        if self.state == State.THINKING:
                            if turn.thinking_prompt_played:
                                self.player.flush()
                            self.state = State.SPEAKING
                            self.logger.event("state_change", turn_id=turn.number, state=State.SPEAKING.value)
                        if not sentence_announced:
                            sentence_announced = True
                            self.logger.event(
                                "tts_sentence_start", turn_id=turn.number, sentence_id=sentence_id, text=sentence
                            )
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
            self._request_input_reset()
            self.state = State.IDLE if self.mode == "multi" and self.idle_wakeup else State.LISTENING
            self.logger.event("state_change", turn_id=turn.number, state=self.state.value)

    def _set_player_gain(self, gain: float) -> None:
        fn = getattr(self.player, "set_gain", None)
        if fn is not None:
            fn(gain)

    def _trigger_barge_in(
        self,
        *,
        replay_preroll: bool = True,
        reason: str = "vad",
        sub_reason: str | None = None,
        partial_text: str | None = None,
        speech_ms: int | None = None,
    ) -> bool:
        with self._lock:
            turn = self._turn
            if (turn is None or not self._is_active(turn) or self.state != State.SPEAKING
                    or self._asr_reset_pending.is_set()):
                return False
            self._in_ducking = False
            diagnostics = {"sub_reason": sub_reason, "partial_text": partial_text, "speech_ms": speech_ms}
            self.logger.event(
                "barge_in_triggered", turn_id=turn.number, reason=reason, mode=self.mode,
                **{key: value for key, value in diagnostics.items() if value is not None},
            )
            turn.cancelled.set()
            turn.sentences.put(None)

        prog_fn = getattr(self.player, "current_sentence_progress", None)
        progress = prog_fn() if prog_fn is not None else None
        self._set_player_gain(1.0)
        self.player.flush()
        self.tts.cancel()
        self.dialogue.cancel()
        self.logger.event("barge_in_stopped", turn_id=turn.number)
        self._commit_assistant_history(turn, interrupted=True, progress=progress)

        if replay_preroll:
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
            if self._turn is not turn:
                return False
            self.state = State.LISTENING
            self.logger.event("state_change", turn_id=turn.number, state=State.LISTENING.value)
            return True

    def run(self) -> None:
        """主采集与状态机循环（支持 single 两级软打断拒附和 与 multi 唤醒词门控）。"""
        vad_hits = 0
        vad_turn = None
        ducking_speech_ms = 0
        ducking_silence_frames = 0
        last_partial = ""
        empty_transcript_silence_ms = min(self.backchannel_max_ms, MAX_EMPTY_TRANSCRIPT_SILENCE_MS)
        self.logger.event(
            "engine_start",
            streaming=self.streaming,
            barge_in=self.barge_in,
            mode=self.mode,
            state=self.state.value,
            can_switch_mode=bool(self.kws is not None),
            trigger_frames=self.trigger_frames,
            preroll_sec=self.preroll_sec,
        )

        with self._lock:
            self._capture_running = True
        try:
            while True:
                frame = self.mic.read()
                if frame is None:
                    break
                with self._lock:
                    reset = self._asr_reset_pending.is_set()
                    self._asr_reset_pending.clear()
                    cur_state, mode, ducking = self.state, self.mode, self._in_ducking
                if reset:
                    self.asr.reset()
                    if self.kws is not None:
                        self.kws.reset()
                    self.ring.clear()
                    vad_turn = None
                    vad_hits = 0
                    ducking_speech_ms = ducking_silence_frames = 0
                    last_partial = ""
                self.ring.push(frame)

                if cur_state == State.IDLE:
                    vad_hits = 0
                    last_partial = ""
                    if self.kws is not None:
                        kw = self.kws.feed(frame)
                        if kw:
                            with self._lock:
                                if self._asr_reset_pending.is_set():
                                    continue
                                self.logger.event("kws_wakeup", keyword=kw)
                                self.kws.reset()
                                self.asr.reset()
                                self.state = State.LISTENING
                                self.logger.event("state_change", turn_id=self._turn_id, state=State.LISTENING.value)
                                if self.on_wakeup is not None:
                                    self.on_wakeup(kw)

                elif cur_state == State.LISTENING:
                    vad_hits = 0
                    self.asr.feed(frame)
                    partial_text = self.asr.partial().strip()
                    if partial_text and partial_text != last_partial:
                        last_partial = partial_text
                        self.logger.event("asr_partial", turn_id=self._turn_id + 1, text=partial_text)
                    if self.asr.endpoint():
                        self.logger.event("asr_endpoint", turn_id=self._turn_id + 1)
                        text = self.asr.final().strip()
                        self.asr.reset()
                        last_partial = ""
                        core_chars = _SINGLE_CHAR_NOISE_RE.sub("", text)
                        if len(core_chars) <= 1:
                            if core_chars:
                                self.logger.event("asr_noise_ignored", text=text)
                            continue
                        with self._lock:
                            if self._asr_reset_pending.is_set():
                                continue
                            self.logger.event("asr_final", turn_id=self._turn_id + 1, text=text)
                            self._start_turn(text)

                elif cur_state == State.SPEAKING:
                    if not self.barge_in:
                        continue

                    # multi 模式：播报期仅监听唤醒词，忽略旁人闲聊与背景人声
                    if mode == "multi" and self.kws is not None:
                        kw = self.kws.feed(frame)
                        if kw:
                            with self._lock:
                                if self._asr_reset_pending.is_set():
                                    continue
                                self.logger.event("kws_barge_in", turn_id=self._turn_id, keyword=kw)
                                self.kws.reset()
                                stopped = self._trigger_barge_in(replay_preroll=False, reason="kws")
                                if stopped and self.on_wakeup is not None:
                                    self.on_wakeup(kw)
                        continue

                    # single 模式：支持两级软打断（Audio Ducking + 附和语拒绝）或经典即时 VAD 打断
                    if vad_turn != self._turn_id:
                        self.vad.reset()
                        vad_turn = self._turn_id
                    prob = self.vad.is_speech(frame)
                    if not ducking:
                        if prob >= self.vad_threshold:
                            vad_hits += 1
                        else:
                            vad_hits = 0

                        if vad_hits >= self.trigger_frames:
                            vad_hits = 0
                            if self.backchannel_filter is None:
                                self._trigger_barge_in(replay_preroll=True, reason="vad")
                            else:
                                # Stage 1: 平滑压低播报音量，不断流，仅预滚 0.3s 喂 ASR 偷听验证（避免灌入更早的满音量回声残音）
                                with self._lock:
                                    if self._asr_reset_pending.is_set() or self.state != State.SPEAKING:
                                        continue
                                    self._in_ducking = True
                                    self._set_player_gain(self.ducking_gain)
                                ducking_speech_ms = self.trigger_frames * FRAME_MS
                                ducking_silence_frames = 0
                                last_partial = ""
                                self.backchannel_filter.reset()
                                self.asr.reset()
                                ducking_preroll_sec = min(self.preroll_sec, 0.3)
                                for pf in self.ring.preroll(ducking_preroll_sec):
                                    self.asr.feed(pf)
                                self.logger.event(
                                    "ducking_start",
                                    turn_id=self._turn_id,
                                    gain=self.ducking_gain,
                                )
                    else:
                        # Stage 2: 偷听验证中，实时喂 ASR 并判定是附和还是实质打断
                        self.asr.feed(frame)
                        if prob >= self.vad_threshold:
                            ducking_speech_ms += FRAME_MS
                            ducking_silence_frames = 0
                        else:
                            ducking_silence_frames += 1

                        partial_text = self.asr.partial()
                        if partial_text.strip() and partial_text.strip() != last_partial:
                            last_partial = partial_text.strip()
                            self.logger.event(
                                "asr_partial", turn_id=self._turn_id, text=last_partial, ducking=True
                            )
                        decision = self.backchannel_filter.classify(partial_text, float(ducking_speech_ms))
                        # A short VAD hit can finish before the streaming ASR emits a token.
                        # Flush its tail once, then release ducking if it still has no words.
                        release_unknown = (decision == "undecided"
                                           and ducking_silence_frames * FRAME_MS >= empty_transcript_silence_ms)
                        if release_unknown:
                            partial_text = self.asr.final()
                            decision = self.backchannel_filter.classify(partial_text, float(ducking_speech_ms))
                        reached_timeout = ducking_speech_ms >= self.backchannel_max_ms
                        if decision == "barge_in" or reached_timeout:
                            self._trigger_barge_in(
                                replay_preroll=False,
                                reason="semantic_barge_in",
                                sub_reason="max_ms_timeout" if reached_timeout else "non_backchannel",
                                partial_text=partial_text,
                                speech_ms=ducking_speech_ms,
                            )
                        elif release_unknown or (decision == "backchannel" and
                                                 (ducking_silence_frames >= 4 or self.asr.endpoint())):
                            with self._lock:
                                if self._asr_reset_pending.is_set():
                                    continue
                                self._in_ducking = False
                                self._set_player_gain(1.0)
                            self.asr.reset()
                            last_partial = ""
                            self.logger.event(
                                "backchannel_ignored" if decision == "backchannel" else "ducking_no_transcript",
                                turn_id=self._turn_id,
                                text=partial_text,
                                speech_ms=ducking_speech_ms,
                            )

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
                self._capture_running = False
                if self._turn is not None and self._is_active(self._turn):
                    self._turn.cancelled.set()
                    self._turn.sentences.put(None)
                    self.tts.cancel()
                    self.dialogue.cancel()
            self.logger.event("engine_stop", total_turns=self._turn_id)
            self.player.close()
            self.mic.close()
