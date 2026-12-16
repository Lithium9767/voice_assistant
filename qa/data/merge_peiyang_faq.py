"""精洗北洋维基候选 QA 并安全追加至 qa/data/faq.csv（保留原 316 条索引不变）与 asr/hotwords.txt。"""

from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "qa" / "data"
META_IN = DATA_DIR / "peiyang_wiki_faq_meta.csv"
CLEAN_OUT = DATA_DIR / "peiyang_wiki_faq_clean.csv"
FAQ_PATH = DATA_DIR / "faq.csv"
HOTWORDS_PATH = ROOT / "asr" / "hotwords.txt"

_BAD_ANSWER_RE = re.compile(
    r"(图片：|提示：|请浏览|分布如下|以下位置|：。|表格：|参见|点击|扫码|二维码|链接|附件|图片来源|2024年电脑选购|2025年电脑选购)"
)
_BAD_QUESTION_RE = re.compile(r"(电脑选购推荐|捐赠|赠书接收|科技查新|会议接待中心|大型仪器平台|社保卡|电话卡)")


def normalize_spoken(text: str) -> str:
    text = text.strip()
    text = text.replace("㎡", "平方米").replace("~", "到").replace("～", "到")
    text = re.sub(r"\s*([，。！？；：、（）()])\s*", r"\1", text)
    # 去掉中文与数字/字母间的多余空格，便于 TTS 自然连读
    text = re.sub(r"([一-龥])\s+([A-Za-z0-9一-龥“”])", r"\1\2", text)
    text = re.sub(r"([A-Za-z0-9“”])\s+([一-龥])", r"\1\2", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main() -> int:
    existing_rows: list[tuple[str, str]] = []
    existing_qs: set[str] = set()
    with FAQ_PATH.open("r", encoding="utf-8") as fp:
        for row in csv.reader(fp):
            if len(row) >= 2:
                q, a = row[0].strip(), row[1].strip()
                existing_rows.append((q, a))
                existing_qs.add(q)

    cleaned: list[tuple[str, str, str]] = []
    seen_new: set[str] = set()
    with META_IN.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            q = normalize_spoken(row["question"])
            a = normalize_spoken(row["answer"])
            cat = row["category"].strip()
            # 涉及个人联系方式的候选留在本地，人工核对后再纳入题库。
            if re.search(r"(?<!\d)1[3-9]\d{9}(?!\d)", q + " " + a):
                continue
            if _BAD_QUESTION_RE.search(q) or _BAD_ANSWER_RE.search(a):
                continue
            if len(a) < 22 or len(a) > 120:
                continue
            if q in existing_qs or q in seen_new:
                continue
            seen_new.add(q)
            cleaned.append((q, a, cat))

    with CLEAN_OUT.open("w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        for q, a, _ in cleaned:
            w.writerow([q, a])

    with FAQ_PATH.open("a", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        for q, a, _ in cleaned:
            w.writerow([q, a])

    # 追加天大校园高频热词（去重）
    campus_hotwords = [
        ("北洋园", "1.8"),
        ("卫津路", "1.8"),
        ("郑东图书馆", "1.8"),
        ("春水图书馆", "1.6"),
        ("求是餐厅", "1.6"),
        ("学一食堂", "1.6"),
        ("六里台", "1.6"),
        ("七里台", "1.6"),
        ("三问园", "1.6"),
        ("三问桥", "1.6"),
        ("牛顿苹果树", "1.6"),
        ("七星灯火", "1.6"),
        ("智慧教室", "1.6"),
        ("校园一卡通", "1.6"),
        ("海河教育园", "1.6"),
    ]
    hw_lines = [ln.strip() for ln in HOTWORDS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hw_existing = {ln.split(":")[0].replace(" ", "").strip() for ln in hw_lines}
    added_hw = 0
    for word, score in campus_hotwords:
        if word not in hw_existing:
            hw_lines.append(f"{' '.join(word)} :{score}")
            hw_existing.add(word)
            added_hw += 1
    HOTWORDS_PATH.write_text("\n".join(hw_lines) + "\n", encoding="utf-8")

    print(
        f"[Merge Done] 原有 FAQ={len(existing_rows)} 条，新增精洗北洋维基 QA={len(cleaned)} 条，"
        f"合并后总计={len(existing_rows) + len(cleaned)} 条；新增热词={added_hw} 条（总计 {len(hw_lines)} 条）。"
    )
    print("\n--- 新增天大校园 QA 抽样（前 10 条）---")
    for q, a, cat in cleaned[:10]:
        print(f"  [{cat}] {q} => {a}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
