"""六麦离线评测，从仓库根目录运行。

python -m asr.bench_beamforming --simulate
python -m asr.bench_beamforming --wav session.wav --text "你好小派先去加油站"

现场录制时，先在固定位置念一句唤醒词，以 --doa-window 指定其起止秒数，
随后保持两位说话人位置不变。用 --cer-window 指定逐字稿对应的区间。
如需用一份 WAV 估计 SNR，先录一段稳定背景，之后让目标加入同样的背景，
用 --snr-windows 提供混合段及纯背景段。实际通道顺序可用逐一近讲校准。

硬件输入定义见 https://wiki.seeedstudio.com/ReSpeaker_6-Mic_Circular_Array_kit_for_Raspberry_Pi/
环形几何见 https://github.com/introlab/odas/blob/master/config/odaslive/respeaker_6_mic_array.cfg 。
此处以 ch0 为零度，角度等于 ODAS 坐标系方位减 120° 并取模 360°。
"""

import argparse
from pathlib import Path

import numpy as np

from asr.beamforming import delay_and_sum, estimate_doa_gcc_phat
from asr.bench_asr import compute_cer, normalize_text
from core.interfaces import FRAME_SAMPLES, SAMPLE_RATE


RESULTS = Path(__file__).parent / "results"
ZIPFORMER = Path("~/models/sherpa/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23")


def synthetic_source(azimuth, seed, amplitude, sr=SAMPLE_RATE):
    """Sample an analytical speech-band, amplitude-modulated plane wave at six microphones."""
    rng = np.random.default_rng(seed)
    frequencies = rng.uniform(300, 3400, size=48)
    phases = rng.uniform(0, 2 * np.pi, size=len(frequencies))
    time = np.arange(sr, dtype=np.float64) / sr
    # Generate acoustic path lengths independently of the steering code.
    unit_direction = [np.cos(np.deg2rad(azimuth)), np.sin(np.deg2rad(azimuth))]
    phi = np.arange(6) * np.pi / 3
    positions = 0.0463 * np.column_stack((np.cos(phi), np.sin(phi)))
    paths = positions @ unit_direction
    channels = []
    for path in paths:
        t = time + path / 343.0
        carrier = np.zeros_like(t)
        for hz, phase in zip(frequencies, phases):
            carrier += np.sin(2 * np.pi * hz * t + phase)
        envelope = 0.55 + 0.45 * np.cos(2 * np.pi * 3.0 * t + phases[0])
        channels.append(envelope * carrier)
    source = np.column_stack(channels)
    return source * (amplitude / np.max(np.abs(source)))


def power(signal):
    return float(np.mean(np.square(signal.astype(np.float64))))


def ratio_db(target, interference):
    return 10 * np.log10(power(target) / power(interference))


def simulated_report():
    target = synthetic_source(0, seed=37, amplitude=0.6)
    interference = synthetic_source(90, seed=83, amplitude=0.26)
    direction = estimate_doa_gcc_phat(target + interference)
    before = ratio_db(target[:, 0], interference[:, 0])
    after = ratio_db(delay_and_sum(target, direction), delay_and_sum(interference, direction))
    return (
        "# 六麦空间定向仿真\n\n"
        "16 kHz 自由场平面波，0° 目标与 90° 干扰，声源均为 300–3400 Hz 宽带调幅合成信号。"
        "从混合波形估计方向，再对已知的两个分量分别应用相同的波束，按功率比计算目标/干扰比。\n\n"
        "| 目标角 | 估计角 | 单麦 ch0 | 六麦输出 | 增益 |\n|---:|---:|---:|---:|---:|\n"
        f"| 0° | {direction:.0f}° | {before:.2f} dB | {after:.2f} dB | {after - before:+.2f} dB |\n\n"
        "本表仅含仿真。复现命令为 `python -m asr.bench_beamforming --simulate`。"
        "现场 CER 需要多通道语音及目标说话人的逐字稿。\n"
    )


def time_slice(seconds, length):
    start, end = seconds
    if not 0 <= start < end <= length / SAMPLE_RATE:
        raise ValueError("time window must lie inside the recording (seconds)")
    result = slice(round(start * SAMPLE_RATE), round(end * SAMPLE_RATE))
    if result.start >= result.stop:
        raise ValueError("time window is shorter than one sample")
    return result


def segment_snr(signal, mixed, noise):
    """Estimate S/(I+N) from target+background and stationary background-only windows."""
    background = power(signal[noise])
    target = power(signal[mixed]) - background
    if min(background, target) <= 0:
        return None
    return 10 * np.log10(target / background)


def recognize(recognizer, pcm):
    recognizer.reset()
    for start in range(0, len(pcm), FRAME_SAMPLES):
        recognizer.feed(pcm[start:start + FRAME_SAMPLES])
    return recognizer.final()


def recording_report(args):
    import soundfile as sf
    from asr.sherpa_asr import SherpaStreamingASR

    audio, sr = sf.read(args.wav, dtype="int16", always_2d=True)
    if sr != SAMPLE_RATE or audio.shape[1] not in (6, 8):
        raise ValueError("use a 16 kHz WAV with six mic channels or eight ReSpeaker channels")
    if sorted(args.mic_order) != list(range(6)):
        raise ValueError("--mic-order must be a permutation of channels 0 to 5")
    microphones = audio[:, args.mic_order]
    region = time_slice(args.doa_window, len(audio)) if args.doa_window else slice(None)
    direction = estimate_doa_gcc_phat(microphones[region], sr)
    enhanced = delay_and_sum(microphones, direction, sr)
    reference_channel = microphones[:, 0]
    snrs = [None, None]
    if args.snr_windows:
        mixed = time_slice(args.snr_windows[:2], len(audio))
        noise = time_slice(args.snr_windows[2:], len(audio))
        if max(mixed.start, noise.start) < min(mixed.stop, noise.stop):
            raise ValueError("mixed and background-only SNR windows must be disjoint")
        snrs = [segment_snr(signal, mixed, noise) for signal in (reference_channel, enhanced)]
    asr = SherpaStreamingASR(str(args.model_dir.expanduser()), model_type="transducer")
    evaluation_region = time_slice(args.cer_window, len(audio)) if args.cer_window else slice(None)
    lines = [
        "# 六麦空间定向录音评测", "",
        f"录音 `{args.wav.name}`，{sr} Hz，{audio.shape[1]} 路；圆周麦克风顺序 {args.mic_order}。",
        f"估计方向 {direction:.0f}°（0° 指向所列第一支麦，逆时针为正），定位时间段 {args.doa_window or '全段'}。",
        f"识别模型 `{args.model_dir.name}`，CER 时间段 {args.cer_window or '全段'}，目标逐字稿「{args.text}」。",
        "", "| 输入 | Zipformer 转写 | CER（编辑数/字数） | 估计目标/背景比 |",
        "|---|---|---:|---:|",
    ]
    cers = []
    for label, signal, snr in zip((f"单麦 ch{args.mic_order[0]}", "六麦定向"), (reference_channel, enhanced), snrs):
        hypothesis = recognize(asr, signal[evaluation_region])
        cer, edits, characters = compute_cer(args.text, hypothesis)
        cers.append(cer)
        db = "待测" if snr is None else f"{snr:.2f} dB"
        lines.append(f"| {label} | {hypothesis or '（空）'} | {cer:.1%}（{edits}/{characters}） | {db} |")
    lines += ["", f"CER 降幅为 {(cers[0] - cers[1]) * 100:+.1f} 个百分点。"]
    if None not in snrs:
        lines.append(f"目标/背景比估计增益为 {snrs[1] - snrs[0]:+.2f} dB。")
    if args.snr_windows:
        lines.append(f"混合段与纯背景段（秒）为 {args.snr_windows}。估计假设两段背景功率稳定，"
                     "由混合功率减背景功率估计目标功率；无正功率估计时标为待测。")
    else:
        lines.append("未提供纯背景段及混合段标注，单段混合录音的信噪比待测。")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--simulate", action="store_true", help="生成固定种子的仿真表")
    mode.add_argument("--wav", type=Path, help="16 kHz、6/8 路 WAV，前 6 路为物理麦")
    parser.add_argument("--text", help="目标说话人的逐字稿")
    parser.add_argument("--model-dir", type=Path, default=ZIPFORMER)
    parser.add_argument("--mic-order", type=int, nargs=6, default=list(range(6)), help="按逆时针排列的物理麦通道号")
    parser.add_argument("--doa-window", type=float, nargs=2, metavar=("START", "END"), help="用于定位的目标唤醒片段（秒）")
    parser.add_argument("--cer-window", type=float, nargs=2, metavar=("START", "END"), help="逐字稿对应的语音片段（秒）")
    parser.add_argument("--snr-windows", type=float, nargs=4, metavar=("MIX0", "MIX1", "BG0", "BG1"),
                        help="目标+背景段、纯背景段的起止时间（秒），用于在背景平稳时估计 SNR")
    parser.add_argument("--output", type=Path, help="写入 Markdown 对比表")
    args = parser.parse_args(argv)
    if args.wav and not normalize_text(args.text or ""):
        parser.error("--wav 需要 --text 指定目标说话人的有效逐字稿")
    report = simulated_report() if args.simulate else recording_report(args)
    name = "beamforming_simulation.md" if args.simulate else "beamforming_pi4b.md"
    output = args.output or RESULTS / name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
