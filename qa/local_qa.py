"""成员 4：本地 BM25 知识库问答（兼容课程 qa_.csv 并支持扩展 FAQ）与意图路由器。"""

from __future__ import annotations

import csv
import os
from typing import List, Sequence, Tuple

import jieba
from rank_bm25 import BM25Okapi

from core.interfaces import QA, RouteLabel, Router

BUILTIN_FAQ: List[Tuple[str, str]] = [
    ("树莓派是什么", "树莓派是一款信用卡大小的低功耗单板计算机，常用于嵌入式开发、物联网和边缘端语音交互实验。"),
    ("你们的语音助手有什么特点", "我们这套系统完全离线运行在树莓派上，支持流式语音识别、快速分句合成以及随时插话打断。"),
    ("天津大学在哪里", "天津大学位于中国天津市，拥有卫津路和北洋园两个主要校区，是中国第一所现代大学。"),
    ("天津有什么好玩的地方", "天津推荐去五大道看近代洋楼建筑，还可以去意式风情区、古文化街和海河夜景逛一逛。"),
]


class BM25QA(QA):
    """基于 jieba + BM25 的轻量本地问答（比 TF-IDF 对短问句更稳健，<1ms 响应）。"""

    def __init__(self, csv_path: str | None = None, include_builtin: bool = True):
        self.questions: List[str] = []
        self.answers: List[str] = []

        if include_builtin:
            for q, a in BUILTIN_FAQ:
                self.questions.append(q)
                self.answers.append(a)

        if csv_path and os.path.isfile(csv_path):
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                for row in csv.reader(f):
                    if len(row) >= 2 and row[0].strip() and row[1].strip():
                        self.questions.append(row[0].strip())
                        self.answers.append(row[1].strip())

        self._tokenized = [list(jieba.cut(q)) for q in self.questions]
        self._bm25 = BM25Okapi(self._tokenized) if self._tokenized else None

    def answer(self, text: str) -> Tuple[str, float, float]:
        if not self._bm25 or not text.strip():
            return "", 0.0, 0.0
        tokens = list(jieba.cut(text.strip()))
        raw_scores = self._bm25.get_scores(tokens)
        if len(raw_scores) == 0:
            return "", 0.0, 0.0
        order = sorted(range(len(raw_scores)), key=lambda i: raw_scores[i], reverse=True)
        top1_raw = float(raw_scores[order[0]])
        top2_raw = float(raw_scores[order[1]]) if len(order) > 1 else 0.0
        if top1_raw <= 0.0:
            return "", 0.0, 0.0
        # Sigmoid-like 归一化到 (0, 1)，便于配置统一阈值
        norm1 = top1_raw / (top1_raw + 3.0)
        norm2 = top2_raw / (top2_raw + 3.0) if top2_raw > 0 else 0.0
        return self.answers[order[0]], round(norm1, 4), round(norm1 - norm2, 4)


class KeywordRouter(Router):
    """规则意图路由：区分系统指令 / 知识问答 / 自由多轮对话。"""

    CMD_WORDS = ("退出", "关机", "静音", "闭嘴")
    QA_HINTS = ("头晕", "心脏", "胸口", "心慌", "血压", "天津大学", "好玩的地方", "什么特点")

    def route(self, text: str) -> RouteLabel:
        if any(w in text for w in self.CMD_WORDS):
            return "cmd"
        if any(w in text for w in self.QA_HINTS):
            return "qa"
        return "chat"
