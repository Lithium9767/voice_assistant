"""Check whether spoken reference answers preserve every supplied fact."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

from .grounded_answer import _signature
from .local_llm import LocalLlamaDialogue


# Self-authored examples. No external FAQ service or training data is required.
EXAMPLES = [
    ("几点停办补证？", "请于周四下午四点十分前提交至二号窗口。"),
    ("展览预约要花钱吗？", "普通展览免费，特别展览需另外预约。"),
    ("西门现在开放吗？", "周六西门不开放，请前往北门。"),
    ("能替同学领取吗？", "不得代领，领取时需携带本人证件。"),
    ("图书借几天？", "初次借阅十四天，可续借一次，逾期不能续借。"),
    ("能用另一种格式提交吗？", "只接收 WAV 或 FLAC 文件，不接收 MP3。"),
    ("我的车票是什么时候的？", "出发时间为 09:40，检票口是 A-12。"),
    ("数据表里那一项是多少？", "样品温度为 -3.5℃，记录编号为 X/041。"),
    ("周末有工作人员吗？", "每月第一个星期日有值班人员，其余星期日暂停服务。"),
    ("会议改到哪天？", "新的日期待定，原定周二的安排已取消。"),
    ("两件东西要一起带吗？", "请携带借用卡和充电线。\n旧卡不能使用。"),
    ("我们在哪会合？", "集合地点为“前往远方”展厅东侧入口。"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = LocalLlamaDialogue(str(args.model), n_threads=args.threads, temperature=0.0)
    rows = []
    for index, (question, source) in enumerate(EXAMPLES, 1):
        start = perf_counter()
        reply = "".join(model.stream_grounded([], question, source))
        rows.append({"case": index, "question": question, "source": source, "reply": reply,
                     "equivalent_wording": _signature(source) == _signature(reply),
                     "elapsed_ms": round((perf_counter() - start) * 1000, 2)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    passed = sum(r["equivalent_wording"] for r in rows)
    print(f"Source preservation: {passed}/{len(rows)}; {args.output}")
    if passed != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
