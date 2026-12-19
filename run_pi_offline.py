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
import warnings
from contextlib import ExitStack
from pathlib import Path
from threading import Event

from core.config import DEFAULT_CONFIG_PATH, RuntimeConfig, load_config
from core.engine import VoiceAssistantEngine
from core.logger import EventLogger
from eval.analyze_logs import analyze_jsonl


def _faq_sentences(answer: str, config: RuntimeConfig) -> list[str]:
    from core.sentence_splitter import StreamingSentenceSplitter

    options = config.engine_options
    if not options["streaming"]:
        return [answer]
    splitter = StreamingSentenceSplitter(
        first_chunk_split_comma=options["first_chunk_split_comma"],
        min_first_chars=options["min_first_chunk_chars"],
    )
    return splitter.feed(answer) + splitter.flush()


def build_tts(sherpa_root, *, live: bool = False, config=None, faq_answers=()):
    from tts.sherpa_tts import SherpaMatchaTTS, SherpaVitsTTS

    if live:
        model_dir = Path(sherpa_root) / "matcha-icefall-zh-baker"
        if all((model_dir / name).is_file() for name in SherpaMatchaTTS.MODEL_FILES):
            print("[Init] Loading sherpa-onnx Matcha-Baker (22.05 kHz, 3 threads)...", flush=True)
            tts = SherpaMatchaTTS(model_dir, num_threads=3)
            tts.warmup()
            if config is not None and faq_answers and not config.qa_polish:
                from tts.wav_cache import WavCachedTTS

                # 模型、词典、音色或语速变化时使用不同的缓存。
                files = []
                for name in SherpaMatchaTTS.MODEL_FILES:
                    info = (model_dir / name).stat()
                    files.append((name, info.st_size, info.st_mtime_ns))
                return WavCachedTTS(
                    tts,
                    allowed_sentences=(s for a in faq_answers for s in _faq_sentences(a, config)),
                    voice_signature=repr(("matcha-baker", files, tts.default_sid, tts.speed)),
                )
            return tts

    print("[Init] Loading sherpa-onnx VITS aishell3 (4 threads)...", flush=True)
    return SherpaVitsTTS(
        os.path.join(sherpa_root, "vits-icefall-zh-aishell3"),
        num_threads=4,
        default_sid=21,
    )


def warm_faq(config: RuntimeConfig, questions: list[str]) -> None:
    """静默预合成指定标准答案，无需打开声卡或启动对话模型。"""
    from qa.local_qa import DEFAULT_FAQ, load_faq_csv
    from tts.wav_cache import WavCachedTTS

    answers = {q: a for q, a, _ in load_faq_csv(DEFAULT_FAQ)}
    missing = set(questions) - answers.keys()
    if not questions or missing:
        raise ValueError(f"请通过 --question 指定 FAQ 里的原始问题，未找到 {sorted(missing)}")
    tts = build_tts(Path.home() / "models/sherpa", live=True, config=config,
                    faq_answers=answers.values())
    if not isinstance(tts, WavCachedTTS):
        raise RuntimeError("预热需要 Matcha-Baker 和 qa.polish=false")
    for question in dict.fromkeys(questions):
        sentences = _faq_sentences(answers[question], config)
        first_ms = None
        start = time.perf_counter()
        for sentence in sentences:
            for chunk in tts.synth(sentence):
                if first_ms is None and len(chunk):
                    first_ms = (time.perf_counter() - start) * 1000
            if not tts.cache_path(sentence).is_file():
                raise RuntimeError(f"未能缓存句段：{sentence}")
        print(f"[FAQ] {question}  {len(sentences)} 句  首块 {first_ms:.1f} ms  "
              f"总耗时 {time.perf_counter()-start:.2f} s", flush=True)


def build_dialogue(config: RuntimeConfig, resources: ExitStack | None = None):
    options = config.dialogue_options
    model_path = Path(options["model_path"]).expanduser()
    print(f"[Init] Loading {model_path.name} with {options['backend']}...", flush=True)
    if options["backend"] == "llama_server":
        from dialogue.native_dialogue import open_native_dialogue

        if resources is None:
            raise ValueError("Pass an ExitStack to own the llama_server process")
        server_bin = Path(options["server_bin"]).expanduser()
        return resources.enter_context(open_native_dialogue(
            model_path, executable=server_bin, live_profile=True,
            n_threads=options["threads"], n_ctx=options["n_ctx"], max_tokens=options["max_tokens"],
        ))

    from dialogue.local_llm import LocalLlamaDialogue

    return LocalLlamaDialogue(
        model_path=str(model_path),
        n_ctx=1024,
        n_threads=4,
        max_tokens=72,
        repeat_penalty=1.18,
        warmup=True,
    )


def build_models(config: RuntimeConfig | None = None, *, live: bool = False,
                 resources: ExitStack | None = None):
    from asr.sherpa_asr import SherpaStreamingASR, SileroVAD
    from qa.local_qa import DEFAULT_FAQ, IntentRouter, LocalQA

    config = config or load_config()
    sherpa_root = os.path.expanduser("~/models/sherpa")

    t0 = time.perf_counter()
    print("[Init] Loading Silero VAD...", flush=True)
    vad = SileroVAD(
        os.path.join(sherpa_root, "silero_vad.onnx"),
        threshold=float(config.engine_options["vad_threshold"]),
        num_threads=1,
    )

    asr_dir = os.path.join(sherpa_root, "sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30")
    if os.path.isdir(asr_dir):
        print("[Init] Loading sherpa-onnx Streaming Zipformer-zh-int8-2025-06-30 (2 threads)...", flush=True)
    else:
        asr_dir = os.path.join(sherpa_root, "sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23")
        print("[Init] Loading sherpa-onnx Streaming Zipformer-zh-14M (2 threads)...", flush=True)
    hotwords_file = config.hotwords_file
    if hotwords_file is not None and not hotwords_file.is_file():
        warnings.warn(f"Hotword file missing: {hotwords_file}. Continuing without hotwords.", stacklevel=2)
        hotwords_file = None
    asr = SherpaStreamingASR(
        asr_dir,
        num_threads=2,
        hotwords_file=str(hotwords_file) if hotwords_file else "",
    )

    print(f"[Init] Loading the D2 FAQ ({config.qa_backend}) and calibrated intent router...", flush=True)
    if not DEFAULT_FAQ.is_file():
        raise FileNotFoundError(f"Missing the integrated D2 FAQ: {DEFAULT_FAQ}")
    qa = LocalQA(backend=config.qa_backend, threads=config.qa_threads, model_dir=os.path.expanduser(
        os.environ.get("QA_BGE_MODEL_DIR", "~/models/bge-small-zh-v1.5")))
    router = IntentRouter(qa=qa)

    dialogue = build_dialogue(config, resources)

    tts = build_tts(sherpa_root, live=live, config=config, faq_answers=qa.answers)
    print(f"[Init] All 5 offline models ready in {time.perf_counter() - t0:.2f} s!", flush=True)
    return vad, asr, router, qa, dialogue, tts


def run_demo_bargein(config: RuntimeConfig | None = None) -> None:
    config = config or load_config()
    with ExitStack() as resources:
        models = build_models(config, resources=resources)
        _run_demo(config, models)


def _run_demo(config, models) -> None:
    import numpy as np
    import soundfile as sf

    from asr.sherpa_asr import TimelineWavMic
    from tts.sherpa_tts import OfflineRecordingPlayer

    os.makedirs("outputs", exist_ok=True)
    vad, asr, router, qa, dialogue, tts = models

    # 准备两段真实中文测试语音：
    # 1) Turn 1：用 VITS 预先生成一条清晰的人声提问（或可换任何真实录音 WAV）
    # 2) Turn 2：在问答播放中注入开放式插话，让演示也经过本地对话模型
    q1_wav = "outputs/user_turn1.wav"
    q2_wav = "outputs/user_turn2_bargein.wav"
    print("[Prep] Generating 2 test user utterances as 16kHz-compatible WAVs...", flush=True)
    def write_prompt_wav(path: str, prompt: str) -> float:
        chunks = list(tts.synth(prompt, sid=60))
        if not chunks:
            raise RuntimeError(f"The speech model produced no audio for {prompt!r}")
        samples = np.concatenate(chunks)
        sf.write(path, samples, tts.sample_rate)
        return len(samples) / tts.sample_rate

    options = live_options(config, qa, dialogue)
    first_prompt = "简单介绍一下树莓派是什么。"
    interruption = "我们换个话题，聊聊今天天气。"
    if options.get("idle_wakeup"):
        first_prompt = "你好小派。" + first_prompt
    if options["mode"] == "multi":
        interruption = "你好小派。" + interruption
    dur1 = write_prompt_wav(q1_wav, first_prompt)
    dur2 = write_prompt_wav(q2_wav, interruption)
    print(f"  Turn 1 wav ({dur1:.2f}s) & Turn 2 barge-in wav ({dur2:.2f}s) ready.", flush=True)

    # 从第一段音频结束算起，给 ASR 判停与问答播放留出时间。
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
    log_path = str(config.log_dir / "pi_offline_real_bargein.jsonl")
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
        **options,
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


def live_options(config, qa, dialogue):
    from asr.backchannel import RuleBackchannelFilter
    from qa.fusion import RetrieveThenGenerate
    from qa.kws import WakeWordSpotter

    options = dict(config.engine_options)
    duplex = config.duplex_options
    options.update(mode=duplex["mode"], ducking_gain=duplex["ducking_gain"],
                   backchannel_max_ms=duplex["backchannel_max_ms"])
    if duplex["mode"] == "single":
        options["backchannel_filter"] = RuleBackchannelFilter(max_ms=duplex["backchannel_max_ms"])
    if duplex["mode"] == "multi" or duplex["kws_enabled"]:
        options["kws"] = WakeWordSpotter(
            os.environ.get("QA_KWS_MODEL_DIR", "~/models/kws"),
            Path(__file__).resolve().parent / "qa" / "data" / "wakeword.txt",
            threads=1,
            accepted_words={"你好小派", "小派小派"},
        )
        options["idle_wakeup"] = True
    if config.qa_polish:
        options["qa_reply_stream"] = RetrieveThenGenerate(qa, dialogue).stream_accepted
    return options


def run_live(config: RuntimeConfig | None = None, *, dashboard_port: int = 8765) -> None:
    config = config or load_config()
    with ExitStack() as resources:
        models = build_models(config, live=True, resources=resources)
        _run_live(config, models, dashboard_port=dashboard_port)


def _warmup_live_aec(mic, player, tts, vad, asr, kws, logger) -> None:
    greeting = "你好，我是小派，可以和我对话了"
    finished = Event()
    # The engine installs its own sentence callback after the greeting.
    player.on_sentence_done(lambda _sid, _text: finished.set())
    produced_audio = False
    for chunk in tts.synth(greeting):
        if len(chunk):
            produced_audio = True
            player.play(chunk, sentence_id=0, sentence_text=greeting)
    if not produced_audio:
        raise RuntimeError("TTS produced no audio for the AEC greeting")
    player.mark_sentence_end(0, greeting)
    # wait_idle has no timeout result. Confirm the final marker before listening.
    deadline = time.monotonic() + 10.0
    player.wait_idle(timeout=10.0)
    if not finished.wait(timeout=max(0.0, deadline - time.monotonic())):
        raise TimeoutError("AEC greeting did not finish playing within 10 seconds")
    time.sleep(0.25)
    mic.discard_pending()
    vad.reset()
    asr.reset()
    if kws is not None:
        kws.reset()
    logger.event("aec_warmup_done", text=greeting)


def _make_wakeup_chime(sample_rate: int):
    import numpy as np

    n1 = int(sample_rate * 0.065)
    n2 = int(sample_rate * 0.085)
    t1 = np.arange(n1, dtype=np.float32) / sample_rate
    t2 = np.arange(n2, dtype=np.float32) / sample_rate
    tone1 = 0.22 * np.sin(2.0 * np.pi * 880.0 * t1) * np.hanning(n1)
    tone2 = 0.22 * np.sin(2.0 * np.pi * 1175.0 * t2) * np.hanning(n2)
    return np.concatenate([tone1, tone2]).astype(np.float32)


def _prepare_hot_switch(config: RuntimeConfig, options: dict) -> None:
    """预加载另一模式所需轻量组件，支持大屏/快捷键 0 延迟热切 single ↔ multi。"""
    from asr.backchannel import RuleBackchannelFilter
    from qa.kws import WakeWordSpotter

    duplex = config.duplex_options
    if options.get("backchannel_filter") is None:
        options["backchannel_filter"] = RuleBackchannelFilter(max_ms=duplex["backchannel_max_ms"])
    if options.get("kws") is None:
        kws_dir = Path(os.environ.get("QA_KWS_MODEL_DIR", "~/models/kws")).expanduser()
        kw_file = Path(__file__).resolve().parent / "qa" / "data" / "wakeword.txt"
        if kws_dir.is_dir() and kw_file.is_file():
            try:
                options["kws"] = WakeWordSpotter(
                    kws_dir,
                    kw_file,
                    threads=1,
                    accepted_words={"你好小派", "小派小派"},
                )
            except Exception as exc:
                warnings.warn(f"KWS preload skipped (multi hot-switch disabled): {exc}", stacklevel=2)


def _run_live(config, models, *, dashboard_port: int = 8765) -> None:
    from asr.sherpa_asr import SoundDeviceMic
    from core.demo_dashboard import DemoDashboardServer
    from tts.sherpa_tts import SoundDevicePlayer

    vad, asr, router, qa, dialogue, tts = models
    options = live_options(config, qa, dialogue)
    _prepare_hot_switch(config, options)
    log_path = str(config.log_dir / f"pi_live_{int(time.time())}.jsonl")
    logger = EventLogger(log_path=log_path, echo=True)
    dashboard: DemoDashboardServer | None = None
    try:
        # 开麦前完成提示音合成，问候语结束后即可接收用户的第一句话。
        filler_chunks = [chunk for chunk in tts.synth("嗯，让我想想") if len(chunk)]
        with ExitStack() as devices:
            mic = SoundDeviceMic()
            devices.callback(mic.close)
            player = SoundDevicePlayer(sample_rate=tts.sample_rate)
            devices.callback(player.close)
            _warmup_live_aec(mic, player, tts, vad, asr, options.get("kws"), logger)
            if options.get("kws") is not None:
                chime = _make_wakeup_chime(tts.sample_rate)
                options["on_wakeup"] = lambda _kw: player.play(chime, sentence_id=0, sentence_text="")
            if filler_chunks:
                import numpy as np
                filler_audio = np.concatenate(filler_chunks).astype(np.float32)
                options["on_chat_thinking"] = lambda: player.play(filler_audio, sentence_id=None, sentence_text="")
            engine = VoiceAssistantEngine(
                mic=mic, vad=vad, asr=asr, router=router, qa=qa, dialogue=dialogue,
                tts=tts, player=player, logger=logger, **options,
            )
            if dashboard_port > 0:
                dashboard = DemoDashboardServer(
                    logger,
                    set_mode=engine.set_mode,
                    clear_history=engine.clear_history,
                    initial_mode=engine.mode,
                    initial_state=engine.state.value,
                    can_switch_mode=engine.kws is not None,
                    port=dashboard_port,
                )
                url = dashboard.start()
                print(
                    f"\n>>> [DASHBOARD] 实时大屏已启动：{url}（浏览器打开即可投屏，点击按钮或按 M 键秒切 single ↔ multi）",
                    flush=True,
                )
            instruction = "请说“你好小派”或“小派小派”唤醒" if options.get("idle_wakeup") else "请对着麦克风说话"
            print(f"\n>>> [LIVE MODE] {instruction}（Ctrl+C 退出）...", flush=True)
            devices.pop_all()  # engine.run() owns and closes both streams.
            engine.run()
    except KeyboardInterrupt:
        print("\n>>> Exiting live mode...")
    finally:
        if dashboard is not None:
            dashboard.close()
        logger.close()
        analyze_jsonl(log_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Raspberry Pi 4 100% Offline Full-Duplex Voice Assistant")
    parser.add_argument("--mode", choices=["demo_bargein", "live", "warm_faq"], default="demo_bargein")
    parser.add_argument("--question", action="append", default=[], help="FAQ 原题，可重复，用于静默预热")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Runtime YAML file")
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=8765,
        help="Live demo web dashboard port (default: 8765, set 0 to disable)",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.mode == "live":
        run_live(config, dashboard_port=args.dashboard_port)
    elif args.mode == "warm_faq":
        warm_faq(config, args.question)
    else:
        run_demo_bargein(config)
