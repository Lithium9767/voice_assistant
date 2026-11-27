"""D1 音频集体检（`qa/data/check_d1.py`，成员 4 交付给全组使用）。

按分工文档 D1 的精确格式校验：

    `16kHz 单声道 16-bit PCM .wav` + `manifest.tsv`（`文件名<TAB>真实文本<TAB>场景`）

用法：
    python qa/data/check_d1.py --dir assets/d1/d1_recordings_m1
    python qa/data/check_d1.py --dir assets/d1/all --json out.json          # 合并后整体体检
    python qa/data/check_d1.py --dir d1_recordings_m1 --emit-fixed fixed.tsv  # 生成修好的 manifest

退出码：0 = 通过（可带 WARN）；1 = 有 ERROR（下游脚本会算错，必须先修）。

为什么值得单独写一个脚本：D1 是 5 个人分别录制、由成员 5 汇总，最容易出问题的不是音频质量，
而是**文件名与 manifest 对不上**（大小写、缺前导零、顺序错位）。这种错在 CER 脚本里不会报错，
只会静默地把 A 的文本配到 B 的音频上，最后数字全错还查不出来。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

EXPECTED_SR = 16000
EXPECTED_CH = 1
EXPECTED_SUBTYPE = "PCM_16"
SCENE_HINTS = {"quiet_qa", "long_sentence", "barge_in", "noise", "far_field", "wake_word"}


class Report:
    def __init__(self) -> None:
        self.errors: List[str] = []
        self.warns: List[str] = []
        self.infos: List[str] = []

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warns.append(msg)

    def info(self, msg: str) -> None:
        self.infos.append(msg)

    @property
    def ok(self) -> bool:
        return not self.errors


def read_manifest(path: Path, rep: Report) -> List[Dict[str, str]]:
    """读 manifest.tsv，返回 [{'file','text','scene'}] 并校验列数与空值。"""
    if not path.is_file():
        rep.error(f"缺少 manifest：{path}（D1 规范要求文件名<TAB>真实文本<TAB>场景）")
        return []
    rows: List[Dict[str, str]] = []
    raw = path.read_text(encoding="utf-8-sig").splitlines()
    for lineno, line in enumerate(raw, start=1):
        if not line.strip():
            continue
        if "\t" not in line:
            rep.error(f"manifest 第 {lineno} 行不是 TAB 分隔（可能是空格或逗号）：{line[:40]}")
            continue
        cols = [c.strip() for c in line.split("\t")]
        if len(cols) < 3:
            rep.error(f"manifest 第 {lineno} 行只有 {len(cols)} 列，应为 3 列：{line[:40]}")
            continue
        name, text, scene = cols[0], cols[1], cols[2]
        if lineno == 1 and name.lower() in {"filename", "文件名", "file"}:
            rep.warn("manifest 带表头，下游脚本按 readlines 处理时会把表头当一条数据（建议删掉表头）")
            continue
        if not text:
            rep.error(f"manifest 第 {lineno} 行真实文本为空：{name}")
        rows.append({"file": name, "text": text, "scene": scene})
    return rows


def check_audio(files: List[Path], rep: Report) -> Dict[str, float]:
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        rep.error("需要 soundfile 与 numpy：pip install soundfile numpy")
        return {}

    stats: Dict[str, object] = {"n": 0, "total_sec": 0.0, "scenes": {}}
    for f in files:
        try:
            info = sf.info(str(f))
        except Exception as exc:  # noqa: BLE001
            rep.error(f"{f.name} 读不出来：{exc}")
            continue
        stats["n"] += 1
        stats["total_sec"] += info.duration
        if info.samplerate != EXPECTED_SR:
            rep.error(f"{f.name} 采样率 {info.samplerate} Hz，应为 {EXPECTED_SR}（ASR/VAD 全部按 16k 硬编码）")
        if info.channels != EXPECTED_CH:
            rep.error(f"{f.name} 声道数 {info.channels}，应为单声道")
        if info.subtype != EXPECTED_SUBTYPE:
            rep.error(f"{f.name} 位深格式 {info.subtype}，应为 {EXPECTED_SUBTYPE}（16-bit PCM）")
        if info.duration < 0.3:
            rep.error(f"{f.name} 只有 {info.duration:.2f}s，太短（可能是误录）")
        elif info.duration > 30:
            rep.warn(f"{f.name} 长 {info.duration:.1f}s，整句评测建议控制在 15s 内")

        data, _ = sf.read(str(f), dtype="float32")
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        if peak < 0.02:
            rep.warn(f"{f.name} 峰值仅 {peak:.3f}，几乎是静音")
        elif peak > 0.999:
            rep.warn(f"{f.name} 出现削波（峰值 1.000），录音增益偏高")
    return stats  # type: ignore[return-value]


def match_files(rows: List[Dict[str, str]], files: List[Path], rep: Report,
                emit_fixed: Optional[Path]) -> List[Dict[str, str]]:
    """核对 manifest 里的文件名与磁盘文件是否一一对应（最容易静默出错的地方）。"""
    by_name = {f.name: f for f in files}
    by_stem = {f.stem: f for f in files}
    missing = []
    for r in rows:
        name = r["file"]
        if name in by_name:
            r["_path"] = str(by_name[name])
            continue
        stem = Path(name).stem
        if stem in by_stem:
            rep.error(f"manifest 写的是 {name}，磁盘上是 {by_stem[stem].name}（扩展名大小写不一致）")
            r["_path"] = str(by_stem[stem])
            continue
        missing.append(name)

    if missing:
        rep.error(f"manifest 引用了 {len(missing)} 个不存在的文件：{missing[:5]}{'…' if len(missing) > 5 else ''}")
        used = {Path(r["file"]).stem for r in rows}
        orphan = [f.name for f in files if f.stem not in used]
        if len(missing) == len(files) and len(rows) == len(files):
            rep.error(
                f"文件名完全对不上，但数量一致（manifest {len(rows)} 条 / 磁盘 {len(files)} 个）："
                f"高度怀疑是**按顺序**打包改名了。可加 --emit-fixed 生成按顺序对齐的 manifest，"
                f"但请先跟录制者确认顺序，不要盲信。"
            )
            if emit_fixed:
                fixed: List[Dict[str, str]] = []
                for r, f in zip(rows, files):
                    fixed.append({**r, "file": f.name})
                write_fixed(emit_fixed, fixed)
                rep.info(f"已生成疑似修好的 manifest：{emit_fixed}（顺序对齐，需人工确认）")
        elif orphan:
            rep.error(f"磁盘上有 {len(orphan)} 个文件没出现在 manifest 里：{orphan[:5]}")
    return rows


def write_fixed(path: Path, rows: List[Dict[str, str]]) -> None:
    lines = [f"{r['file']}\t{r['text']}\t{r['scene']}" for r in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="D1 音频集体检")
    parser.add_argument("--dir", required=True, help="D1 目录（含 wav 与 manifest.tsv）")
    parser.add_argument("--manifest", default=None, help="默认 <dir>/manifest.tsv")
    parser.add_argument("--emit-fixed", default=None, help="按顺序对齐生成修好的 manifest")
    parser.add_argument("--json", default=None, help="把结果写成 JSON")
    args = parser.parse_args(argv)

    d = Path(args.dir).expanduser()
    if not d.is_dir():
        print(f"[ERROR] 目录不存在：{d}", file=sys.stderr)
        return 2
    rep = Report()
    wavs = sorted(p for p in d.iterdir() if p.suffix.lower() == ".wav")
    if not wavs:
        print(f"[ERROR] {d} 下没有 wav 文件", file=sys.stderr)
        return 2
    rep.info(f"目录：{d}")
    rep.info(f"wav 文件：{len(wavs)} 个")

    manifest = Path(args.manifest) if args.manifest else d / "manifest.tsv"
    rows = read_manifest(manifest, rep)
    emit = Path(args.emit_fixed) if args.emit_fixed else None
    if rows:
        rows = match_files(rows, wavs, rep, emit)

    stats = check_audio(wavs, rep)

    # 场景分布（来自 manifest）
    scene_count: Dict[str, int] = {}
    for r in rows:
        scene_count[r["scene"]] = scene_count.get(r["scene"], 0) + 1
        if r["scene"] not in SCENE_HINTS:
            rep.warn(f"未知场景标签 {r['scene']!r}（建议用 {sorted(SCENE_HINTS)} 之一，便于统计划分）")

    # script.txt 交叉核对
    script = d / "script.txt"
    if script.is_file():
        script_lines = [s.strip() for s in script.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
        stripped = [s.split(". ", 1)[-1].strip() for s in script_lines]
        texts = {r["text"] for r in rows}
        extra = [s for s in stripped if s not in texts]
        if extra:
            rep.info(f"script.txt 有 {len(extra)} 条不在 manifest 里（可能是本次未录制的条目）：{extra[:3]}")
        else:
            rep.info(f"script.txt 的 {len(stripped)} 条文本都能在 manifest 中找到，编号顺序一致")

    # 输出
    print("\n=== 汇总 ===")
    print(f"  wav 数        : {stats.get('n', 0)}")
    print(f"  总时长        : {stats.get('total_sec', 0.0):.1f} s")
    if scene_count:
        print(f"  场景分布      : {scene_count}")
    print(f"  ERROR         : {len(rep.errors)}")
    print(f"  WARN          : {len(rep.warns)}")
    for m in rep.infos:
        print(f"  [INFO] {m}")
    for m in rep.errors:
        print(f"  [ERROR] {m}")
    for m in rep.warns:
        print(f"  [WARN] {m}")

    print("\n文件明细：")
    name_to_scene = {Path(r["file"]).stem: r["scene"] for r in rows}
    for f in wavs:
        scene = name_to_scene.get(f.stem, "-")
        try:
            import soundfile as sf

            info = sf.info(str(f))
            print(f"  {f.name:14s} {info.duration:6.2f}s  {info.samplerate:6d}Hz  {scene}")
        except Exception:  # noqa: BLE001
            print(f"  {f.name:14s} <读取失败>")

    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "dir": str(d),
                    "wav_count": stats.get("n", 0),
                    "total_sec": round(float(stats.get("total_sec", 0.0)), 2),
                    "scenes": scene_count,
                    "errors": rep.errors,
                    "warns": rep.warns,
                    "infos": rep.infos,
                    "ok": rep.ok,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\n已写出 JSON：{args.json}")

    print(f"\n[{'OK' if rep.ok else 'FAIL'}] D1 体检{'通过' if rep.ok else '未通过'}")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
