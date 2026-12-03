"""Render the four phase-II figures from repository data (no Pi or model required)."""

import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator


ROOT = Path(__file__).resolve().parents[1]
BLUE = "#345e87"
TEAL = "#007768"
OCHRE = "#a45a18"
RED = "#a83a42"
INK = "#1b3042"
GRID = "#d8e0e5"


def read_csv(relative_path):
    with (ROOT / relative_path).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def configure_style():
    candidates = ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei", "Noto Sans SC")
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in candidates if name in available), None)
    if font is None:
        raise SystemExit("Please install Noto Sans CJK SC or another supported Chinese font (see report).")
    plt.rcParams.update({
        "font.family": font, "font.size": 11, "axes.titlesize": 14, "axes.labelsize": 11,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
        "axes.edgecolor": GRID, "axes.axisbelow": True, "axes.unicode_minus": False,
        "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def heading(fig, title, subtitle):
    fig.text(.06, .945, title, fontsize=21, weight="bold", va="top")
    fig.text(.06, .865, subtitle, fontsize=11, color="#4b6170", va="top")


def grid(ax, dimension):
    ax.grid(axis=dimension, color=GRID, linewidth=.7)
    ax.tick_params(axis="both", length=0, pad=6)


ASR_LABELS = {
    "WeNet-FP32 (attention)": "WeNet FP32 · attention",
    "WeNet-FP32 (ctc_greedy_search)": "WeNet FP32 · CTC greedy",
    "WeNet-FP32 (ctc_prefix_beam_search)": "WeNet FP32 · CTC beam",
    "WeNet-INT8 (ctc_greedy_search)": "WeNet INT8 · CTC greedy",
    "WeNet-INT8 (attention)": "WeNet INT8 · attention",
    "Zipformer-zh-14M int8 (streaming, 2T)": "Zipformer 中文 14M",
    "Zipformer-zh-14M int8 (2T)": "中文 14M",
    "Zipformer-zh-14M int8 + hotwords (2T)": "中文 14M + 热词",
    "Zipformer-bilingual-zh-en (enc/joi int8 + dec fp32, 2T)": "中英双语",
    "Zipformer-bilingual-zh-en + hotwords (2T)": "中英双语 + 热词",
    "Zipformer-zh-2025 int8 (2T)": "中文 2025",
}


def plot_asr():
    baseline = read_csv("asr/results/bench_asr_pi4b.csv")
    streaming = read_csv("asr/results/bench_streaming_compare.csv")
    rows = baseline + streaming
    positions = np.arange(len(rows), dtype=float)
    positions[len(baseline):] += .75
    colors = [BLUE] * len(baseline) + [TEAL] * len(streaming)
    fig, (cer_ax, rtf_ax) = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
    fig.subplots_adjust(left=.26, right=.95, bottom=.14, top=.73, wspace=.18)
    heading(fig, "语音识别的速度与字错率", "两轮记录均为 10 条、55.92 秒。上组为树莓派 4B 基线，下组为流式专项对比。")
    labels = [ASR_LABELS[row["system"]] for row in rows]
    cer_ax.set_yticks(positions, labels)
    cer_ax.invert_yaxis()
    for axis, field, factor, title in (
        (cer_ax, "cer", 100, "字错率 CER（%）"),
        (rtf_ax, "rtf", 1, "实时率 RTF"),
    ):
        vals = [float(row[field]) * factor for row in rows]
        xmax = max(vals) * 1.24
        axis.barh(positions, vals, height=.58, color=colors)
        for pos, val in zip(positions, vals):
            label = f"{val:.2f}" if field == "cer" else f"{val:.3f}"
            axis.text(val + xmax*.015, pos, label, va="center", fontsize=9)
        axis.axhline(len(baseline) - .12, color=GRID)
        axis.set_xlim(0, xmax)
        axis.set_title(title, loc="left", pad=10)
        grid(axis, "x")
    fig.text(.06, .035, "两项指标均越低越好。热词组同时启用 modified beam search。", fontsize=10)
    return fig


def plot_tts():
    rows = sorted(read_csv("tts/results/tts_vits_pi4b.csv"), key=lambda r: float(r["audio_sec"]))
    vits_rtf = median([float(row["rtf"]) for row in rows])
    # The three Tacotron2 stages are archived measurements transcribed from the
    # two handoff documents cited in the report. 40 is a lower bound.
    labels = ["原版 Tacotron2", "FFT 声码器修复", "单层 512 维压缩", "VITS · 逐句中位数"]
    values = [40, 2.60, 1.58, vits_rtf]
    fig, (stages, clips) = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=.18, right=.965, bottom=.20, top=.70, wspace=.32)
    heading(fig, "语音合成何时快于实时", "树莓派 4B。前三项来自阶段测量记录，VITS 使用 16 句 8 kHz 音频逐句计时。")
    grid(stages, "x")
    stages.set_xscale("log")
    stages.set_xlim(.1, 100)
    stages.set_xticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    stages.minorticks_off()
    stages.set_yticks(range(4), labels)
    stages.set_ylim(3.65, -.7)
    stages.set_xlabel("实时率 RTF（对数刻度）")
    stages.axvline(1, color=RED, linestyle="--", linewidth=1.4)
    stages.barh(range(4), [v - .1 for v in values], left=.1, height=.50,
                color=[BLUE, BLUE, BLUE, TEAL])
    stages.annotate("", xy=(55, 0), xytext=(39, 0),
                    arrowprops={"arrowstyle": "-|>", "color": BLUE, "lw": 1.3})
    for i, value in enumerate(values):
        label = ">40" if i == 0 else (f"{value:.3f}" if i == 3 else f"{value:.2f}")
        stages.text(58 if i == 0 else value * 1.13, i, label, va="center", fontsize=10)
    stages.set_title("四阶段合成实时率", loc="left", pad=12)
    durations = [float(row["audio_sec"]) for row in rows]
    elapsed = [float(row["elapsed_sec"]) for row in rows]
    clips.plot(durations, elapsed, "o-", color=TEAL, lw=1, markersize=5.5)
    clips.set(xlabel="生成音频时长（秒）", ylabel="合成耗时（秒）", xlim=(0, max(durations)*1.06),
              ylim=(0, max(elapsed)*1.18))
    clips.set_title("VITS 每句的音频时长与合成耗时", loc="left", pad=12)
    grid(clips, "both")
    fig.text(.06, .045, "虚线为实时界线 RTF = 1。原版在 150 秒后仍未完成，箭头表示下界；各阶段语料与汇总方式不同。", fontsize=10)
    return fig


def plot_qa():
    desktop = {r["backend"]: r for r in read_csv("qa/results/bench_qa.csv")}
    first_pi = {r["backend"]: r for r in read_csv("qa/results/pi4b/bench_qa.csv")}
    second_pi = {r["backend"]: r for r in read_csv("docs/phase2_data/retrieval_pi4b.csv")}
    methods = ["bm25", "tfidf", "lsa", "bge", "hybrid(w=0.4)"]
    names = ["BM25", "TF-IDF", "LSA", "BGE", "混合检索"]
    y = np.arange(len(methods))
    fig, (quality, latency) = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=.13, right=.96, bottom=.23, top=.70, wspace=.28)
    heading(fig, "五种 FAQ 检索方案的准确率与代价", "316 条知识库记录；评测含 60 条可答题、30 条超纲题。板端延迟为单次检索的第 95 百分位。")
    for field, offset, color, label in (("top1", -.16, BLUE, "可答题 Top-1"),
                                       ("false_accept@cfg", .16, OCHRE, "超纲题误答率")):
        values = [float(desktop[m][field]) * 100 for m in methods]
        quality.barh(y + offset, values, height=.29, color=color, label=label)
        for pos, val in zip(y + offset, values):
            quality.text(val + 1.3, pos, f"{val:.1f}", va="center", fontsize=9)
    for ax in (quality, latency):
        ax.set_yticks(y, names)
        ax.set_ylim(len(methods) - .5, -.5)
        grid(ax, "x")
    quality.set(xlabel="比例（%）", xlim=(0, 100))
    quality.set_title("本机五路检索，接受阈值 0.65", loc="left", pad=12)
    latency.set_xscale("log")
    latency.set(xlabel="检索 p95（毫秒，对数刻度）", xlim=(.48, 100))
    latency.set_xticks([.5, 1, 3, 10, 30, 100], ["0.5", "1", "3", "10", "30", "100"])
    latency.minorticks_off()
    latency.set_title("树莓派 4B，两次板端评测", loc="left", pad=12)
    for data, offset, marker, color, label in ((first_pi, -.15, "o", BLUE, "初测"),
                                               (second_pi, .15, "s", TEAL, "12 月 2 日")):
        for i, name in enumerate(methods):
            if name in data:
                val = float(data[name]["p95_ms"])
                latency.scatter(val, i+offset, marker=marker, color=color, s=48)
                latency.text(val*1.15, i+offset, f"{val:.2f}", va="center", fontsize=9)
        latency.scatter([], [], marker=marker, color=color, label=label)
    for ax in (quality, latency):
        ax.legend(loc="upper left", bbox_to_anchor=(-.02, -.20), ncol=2)
    return fig


def plot_vad():
    rows = read_csv("asr/results/bench_vad_curve.csv")
    fig, ax = plt.subplots(figsize=(10.5, 6))
    fig.subplots_adjust(left=.13, right=.94, bottom=.19, top=.72)
    heading(fig, "连续语音帧数决定打断检测的等待时间", "Silero 离线扫描，共 21 组；每组使用相同的 10 条人声和 11 条构造负例。")
    for (frames, color, marker) in ((4, TEAL, "o"), (6, BLUE, "s"), (8, OCHRE, "^")):
        selected = sorted((r for r in rows if int(r["trigger_frames"]) == frames),
                          key=lambda r: float(r["vad_threshold"]))
        ax.plot([float(r["vad_threshold"]) for r in selected],
                [float(r["mean_trigger_ms"]) for r in selected],
                color=color, marker=marker, lw=2, ms=6, label=f"连续 {frames} 帧")
    ax.xaxis.set_major_locator(FixedLocator(sorted({float(r["vad_threshold"]) for r in rows})))
    ax.set(xlabel="Silero 人声概率阈值", ylabel="平均触发延迟（毫秒）", ylim=(65, 203))
    ax.legend(loc="upper left", ncol=3)
    grid(ax, "both")
    fig.text(.06, .035, "各组均检出 10/10 条人声，负例 0/11 次触发。当前演示的连续 5 帧另见回放对照。", fontsize=10)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs" / "figures")
    args = parser.parse_args()
    configure_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, make_figure in (("phase2_asr.png", plot_asr), ("phase2_tts.png", plot_tts),
                                  ("phase2_qa.png", plot_qa), ("phase2_vad.png", plot_vad)):
        fig = make_figure()
        path = args.output_dir / filename
        fig.savefig(path, dpi=300)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
