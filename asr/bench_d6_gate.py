"""Replay D6 speech during a held reply via the production single-speaker engine.

Example (from the repository root):
    python -m asr.bench_d6_gate --manifest labels.csv --audio D6.zip --vad VAD.onnx --asr zipformer --scan-ms 700 850 1000 1100 1200 --output scan.csv
    python -m asr.bench_d6_gate --manifest labels.csv --audio D6.zip --vad VAD.onnx --asr zipformer --fixed-ms 850 --output final.csv

The scan reads only the development speakers' audio. The fixed run evaluates
development and holdout speakers separately. Times are input-audio positions
measured from the start of each WAV; they do not measure physical output latency.
"""

import argparse
import csv
import hashlib
import io
import re
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from threading import Event
from zipfile import ZipFile

import numpy as np

from core.config import DEFAULT_CONFIG_PATH, load_config
from core.engine import VoiceAssistantEngine
from core.interfaces import AudioSource, BackchannelFilter, FRAME_MS, FRAME_SAMPLES, Player, SAMPLE_RATE
from mocks.mock_modules import MockDialogue, MockQA, MockRouter, MockTTS
from run_pi_offline import live_options


class HeldPlayer(Player):
    """Keep the reply in SPEAKING until the interruption or the end of the WAV."""

    def __init__(self):
        self.started = Event()
        self.finished = Event()
        self.flushed = False
        self.sentences = []

    def on_sentence_done(self, cb):
        self.done = cb

    def play(self, chunk, sentence_id=None, sentence_text=""):
        self.started.set()

    def mark_sentence_end(self, sentence_id, sentence_text):
        self.sentences.append((sentence_id, sentence_text))

    def flush(self):
        self.flushed = True
        self.finished.set()

    def wait_idle(self, timeout=None):
        if not self.finished.wait(timeout):
            raise TimeoutError("replay did not finish")
        while self.sentences and not self.flushed:
            self.done(*self.sentences.pop(0))


class ReplayMic(AudioSource):
    def __init__(self, pcm, player, tail_ms):
        tail = tail_ms * SAMPLE_RATE // 1000 + (-len(pcm) % FRAME_SAMPLES)
        self.pcm = np.pad(pcm, (SAMPLE_RATE, tail))
        self.player = player
        self.position = 0

    @property
    def file_ms(self):
        return self.position * 1000 // SAMPLE_RATE - 1000

    def read(self):
        if self.player.flushed or self.position >= len(self.pcm):
            self.player.finished.set()
            return None
        if not self.player.started.wait(5):
            raise TimeoutError("engine did not start playback")
        start = self.position
        self.position += FRAME_SAMPLES
        return self.pcm[start:self.position]


class DecisionTrace(BackchannelFilter):
    """Observe the production classifier and the corresponding engine events."""

    def __init__(self, rule, mic):
        self.rule = rule
        self.mic = mic
        self.text, self.speech_ms = "", 0
        self.decisions = []
        self.duck_ms = None
        self.ducking = False

    def reset(self):
        self.rule.reset()

    def classify(self, partial_text, speech_ms):
        self.text, self.speech_ms = partial_text, speech_ms
        return self.rule.classify(partial_text, speech_ms)

    def event(self, name, **fields):
        if name == "ducking_start":
            self.duck_ms = self.mic.file_ms
            self.ducking = True
        elif name in ("barge_in_triggered", "backchannel_ignored", "ducking_no_transcript"):
            self.decisions.append((name, self.duck_ms, self.mic.file_ms, self.text, self.speech_ms))
            self.ducking = False


def replay(pcm, config, vad, asr):
    vad.reset()
    asr.reset()
    player = HeldPlayer()
    limit = config.duplex_options["backchannel_max_ms"]
    mic = ReplayMic(pcm, player, max(1200, limit + FRAME_MS))
    dialogue = MockDialogue(first_token_delay=0, chunk_delay=0)
    qa = MockQA()
    options = live_options(config, qa, dialogue)
    trace = DecisionTrace(options["backchannel_filter"], mic)
    options["backchannel_filter"] = trace
    engine = VoiceAssistantEngine(mic=mic, player=player, vad=vad, asr=asr, tts=MockTTS(rtf=0),
                                  dialogue=dialogue, router=MockRouter(), qa=qa, logger=trace, **options)
    engine._start_turn("播报测试")
    engine.run()
    if trace.ducking:
        outcome, duck, decision, text, speech = "ducking_unresolved", trace.duck_ms, None, trace.text, trace.speech_ms
    elif trace.decisions:
        outcome, duck, decision, text, speech = trace.decisions[-1]
    else:
        outcome, duck, decision, text, speech = "no_vad_gate", None, None, "", None
    if player.flushed != (outcome == "barge_in_triggered"):
        raise RuntimeError("playback flush did not agree with the engine's decision")
    action = "interrupt" if player.flushed else "continue"
    return dict(action="unresolved" if trace.ducking else action, outcome=outcome,
                duck_at_ms=duck, decision_at_ms=decision, decision_text=text, decision_speech_ms=speech)


def select_clips(records, dev, holdout, fixed):
    if not dev or not holdout:
        raise ValueError("development and holdout speaker sets must be nonempty")
    if set(dev) & set(holdout):
        raise ValueError("development and holdout speakers must be disjoint")
    wanted = set(dev) | (set(holdout) if fixed else set())
    clips = []
    seen = set()
    for row in records:
        if row["标签"] not in {"backchannel", "barge_in"}:
            continue
        speaker = re.search(r"\bm\d+\b", row["成员"], flags=re.ASCII)
        if not speaker:
            raise ValueError(f"missing member ID (e.g. m3): {row['成员']}")
        member = speaker.group()
        if member not in wanted:
            continue
        name = PurePosixPath(row["整理后文件"].replace("\\", "/"))
        if name.is_absolute() or PureWindowsPath(name).drive or ".." in name.parts or name.as_posix() in seen:
            raise ValueError(f"invalid or repeated recording path: {name}")
        seen.add(name.as_posix())
        clips.append(dict(member=member, split="development" if member in dev else "holdout",
                          audio_path=name.as_posix(), label=row["标签"], reference=row["标准提示词"]))
    for member in wanted:
        if {c["label"] for c in clips if c["member"] == member} != {"backchannel", "barge_in"}:
            raise ValueError(f"incomplete or missing labels for {member}")
    return clips


def summarize(rows):
    backchannels = [r for r in rows if r["label"] == "backchannel"]
    interruptions = [r for r in rows if r["label"] == "barge_in"]
    false_stops = sum(r["action"] == "interrupt" for r in backchannels)
    hits = sum(r["action"] == "interrupt" for r in interruptions)
    return dict(backchannels=len(backchannels), false_stops=false_stops,
                interruptions=len(interruptions), hits=hits,
                unresolved=sum(r["action"] == "unresolved" for r in rows))


def choose_limit(summaries):
    eligible = [r["max_ms"] for r in summaries if r["split"] == "development"
                and not r["unresolved"] and r["interruptions"] > 0
                and r["false_stops"] * 10 < r["backchannels"] and r["hits"] == r["interruptions"]]
    return min(eligible, default=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True, help="UTF-8 D6 整理清单 CSV")
    parser.add_argument("--audio", type=Path, required=True, help="ZIP or its extracted root directory")
    parser.add_argument("--vad", type=Path, required=True)
    parser.add_argument("--asr", type=Path, required=True, help="Zipformer model directory")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dev", nargs="+", default=["m3", "m4"])
    parser.add_argument("--holdout", nargs="+", default=["m5"])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scan-ms", type=int, nargs="+")
    mode.add_argument("--fixed-ms", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fixed = args.fixed_ms is not None
    limits = [args.fixed_ms] if fixed else sorted(set(args.scan_ms))
    if min(limits) < 100:
        parser.error("each gate duration must be at least 100 ms")
    config = load_config(args.config)
    if (config.duplex_options["mode"] != "single" or config.duplex_options["kws_enabled"]
            or not config.engine_options["barge_in"]):
        parser.error("use the single-speaker, barge-in-enabled profile without idle wakeup")
    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        clips = select_clips(csv.DictReader(f), args.dev, args.holdout, fixed)

    from asr.bench_phase2 import write_csv
    from asr.sherpa_asr import SherpaStreamingASR, SileroVAD
    import soundfile as sf

    vad = SileroVAD(str(args.vad.expanduser()), threshold=config.engine_options["vad_threshold"])
    if config.hotwords_file and not config.hotwords_file.is_file():
        parser.error(f"missing configured hotword file: {config.hotwords_file}")
    asr = SherpaStreamingASR(str(args.asr.expanduser()), num_threads=2,
                             hotwords_file=str(config.hotwords_file or ""))
    settings = dict(vad=vad.backend, threshold=config.engine_options["vad_threshold"],
                    trigger_frames=config.engine_options["trigger_frames"],
                    hotwords_sha256=hashlib.sha256(config.hotwords_file.read_bytes()).hexdigest()
                    if config.hotwords_file else "")
    rows = []
    with (nullcontext(None) if args.audio.is_dir() else ZipFile(args.audio)) as archive:
        for clip in clips:
            name = clip["audio_path"]
            if archive:
                source = io.BytesIO(archive.read(name))
            else:
                source = (args.audio / name).resolve()
                if not source.is_relative_to(args.audio.resolve()):
                    raise ValueError(f"recording path escapes the input directory: {name}")
            pcm, sr = sf.read(source, dtype="int16")
            if sr != SAMPLE_RATE or pcm.ndim != 1 or not len(pcm):
                raise ValueError(f"{name}: expected nonempty mono {SAMPLE_RATE} Hz recording")
            for limit in limits:
                profile = replace(config, duplex_options={**config.duplex_options, "backchannel_max_ms": limit})
                row = replay(pcm, profile, vad, asr)
                rows.append(dict(**clip, max_ms=limit, **row, **settings))
    summaries = []
    for limit in limits:
        subset = [r for r in rows if r["max_ms"] == limit]
        for split in (("development", "holdout", "all") if fixed else ("development",)):
            group = subset if split == "all" else [r for r in subset if r["split"] == split]
            summaries.append(dict(max_ms=limit, split=split, **summarize(group)))
    write_csv(args.output, rows, list(rows[0]))
    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    write_csv(summary_path, summaries, list(summaries[0]))
    if not fixed:
        print("Smallest eligible development threshold (ms):", choose_limit(summaries))
    print(args.output, summary_path, sep="\n")


if __name__ == "__main__":
    main()
