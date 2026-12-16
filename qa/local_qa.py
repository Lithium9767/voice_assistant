"""成员 4：本地单轮问答（TF-IDF → BM25 → LSA → bge 向量）与意图路由（`feat/qa`）。

对外契约严格遵循 `core/interfaces.py`：
- `QA.answer(text) -> (best_answer, top1_score, score_margin)`，其中两个分数**已标定到 [0,1]**，
  因此 `config.yaml` 的 `qa.score_threshold` / `qa.margin_threshold` 可以直接使用；
- `Router.route(text) -> "qa" | "chat" | "cmd"`。

为兼容已有调用，保留 `BM25QA` 与 `KeywordRouter` 两个类名（`run_pi_offline.py` 仍在用）。
"""

from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from core.interfaces import QA, RouteLabel, Router

from qa.retrievers import (
    DATA_DIR,
    HybridRetriever,
    ScoreCalibrator,
    available_backends,
    make_retriever,
    save_json,
)

DEFAULT_FAQ = DATA_DIR / "faq.csv"
_INTRO_PREFIX = re.compile(r"^(?:请你?|麻烦你?)?(?:简单)?介绍(?:一下)?(.+)$")
_INTRO_QUESTIONS = {
    "天津大学": "天津大学在哪里",
    "树莓派": "树莓派是什么",
    "求是餐厅": "介绍一下卫津路校区求是餐厅",
    "北洋园校区": "介绍一下北洋园校区",
    "卫津路校区": "介绍一下卫津路校区",
    "北洋园": "介绍一下北洋园校区",
    "卫津路": "介绍一下卫津路校区",
    "天津大学北洋园校区": "介绍一下北洋园校区",
    "天津大学卫津路校区": "介绍一下卫津路校区",
}
DEV_CSV = DATA_DIR / "qa_dev.csv"

# 检索建索引用文本：问题 + 答案前 50 字（build_emb.py 与 LocalQA 共用同一口径）。
INDEX_ANSWER_CHARS = 50


def retrieval_text(question: str, answer: str) -> str:
    return f"{question}：{answer[:INDEX_ANSWER_CHARS]}"
CALIBRATION_JSON = DATA_DIR / "calibration.json"
ROUTER_PARAMS_JSON = DATA_DIR / "router_params.json"

# 兼容旧版：原先内置的 4 条示例（现在默认关闭，避免与 D2 题库重复）
BUILTIN_FAQ: List[Tuple[str, str]] = [
    ("树莓派是什么", "树莓派是一款信用卡大小的低功耗单板计算机，常用于嵌入式开发、物联网和边缘端语音交互实验。"),
    ("你们的语音助手有什么特点", "我们这套系统完全离线运行在树莓派上，支持流式语音识别、快速分句合成以及随时插话打断。"),
    ("天津大学在哪里", "天津大学位于中国天津市，拥有卫津路和北洋园两个主要校区，是中国第一所现代大学。"),
    ("天津有什么好玩的地方", "天津推荐去五大道看近代洋楼建筑，还可以去意式风情区、古文化街和海河夜景逛一逛。"),
]


# --------------------------------------------------------------------------- #
# 数据读取
# --------------------------------------------------------------------------- #
def load_faq_csv(csv_path: str | Path, meta_path: str | Path | None = None) -> List[Tuple[str, str, str]]:
    """读取 FAQ。

    按 D2 交接格式，`faq.csv` 只有 `question,answer` 两列；类别放在同目录的
    `faq_meta.csv`（`id,question,category`）里按问题匹配。旧版题库自带的类别优先；
    追加的北洋维基问题从对应的元数据补齐，不改变原题序和评测 ID。
    """
    rows: List[Tuple[str, str, str]] = []
    path = Path(csv_path)
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            q, a = row[0].strip(), row[1].strip()
            if not q or not a:
                continue
            if q.lower() in {"question", "问题"}:  # 跳过表头
                continue
            cat = row[2].strip() if len(row) > 2 and row[2].strip() else "未分类"
            rows.append((q, a, cat))
    if all(cat != "未分类" for _, _, cat in rows):
        return rows

    meta = Path(meta_path) if meta_path else path.parent / "faq_meta.csv"
    categories: Dict[str, str] = {}
    if meta.is_file():
        with meta.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.reader(f):
                if len(row) < 3 or row[0].strip().lower() == "id":
                    continue
                if row[2].strip():
                    categories[row[1].strip()] = row[2].strip()

    wiki_categories: Dict[str, str] = {}
    fallback = "未分类"
    if meta_path is None and path.name == DEFAULT_FAQ.name:
        wiki_meta = path.parent / "peiyang_wiki_faq_meta.csv"
        if wiki_meta.is_file():
            with wiki_meta.open("r", encoding="utf-8-sig", newline="") as f:
                for item in csv.DictReader(f):
                    # 合并脚本会压缩中英文和数字之间的空格。
                    key = "".join((item.get("question") or "").split())
                    category = (item.get("category") or "").strip()
                    if key and category:
                        wiki_categories[key] = category
        if wiki_categories or path.resolve() == DEFAULT_FAQ.resolve():
            fallback = "天大校园"

    for i, (q, a, cat) in enumerate(rows):
        if cat == "未分类":
            category = categories.get(q) or wiki_categories.get("".join(q.split()), fallback)
            rows[i] = (q, a, category)
    return rows


def load_qa_pairs(csv_path: str | Path) -> List[Tuple[str, int]]:
    """读取考卷（query,gold_id）。"""
    rows: List[Tuple[str, int]] = []
    path = Path(csv_path)
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if len(row) < 2 or row[0].strip().lower() == "query":
                continue
            try:
                rows.append((row[0].strip(), int(row[1])))
            except ValueError:
                continue
    return rows


# --------------------------------------------------------------------------- #
# 单轮问答
# --------------------------------------------------------------------------- #
class LocalQA(QA):
    """可切换 backend 的本地知识库问答。

    参数
    ----
    csv_path: FAQ 文件路径，默认 `qa/data/faq.csv`（D2 题库）
    backend:  `tfidf` / `bm25` / `lsa` / `bge` / `hybrid`
    include_builtin: 是否叠加旧版 4 条内置示例（默认 False）
    calibrate: 是否做分数标定（默认 True，保证阈值可比）
    """

    def __init__(
        self,
        csv_path: str | Path | None = None,
        backend: str = "bm25",
        include_builtin: bool = False,
        tokenize_mode: str | None = None,
        calibrate: bool = True,
        calibration_path: str | Path | None = None,
        threads: int = 4,
        **retriever_kwargs,
    ):
        self.csv_path = Path(csv_path) if csv_path else DEFAULT_FAQ
        self.backend = backend
        self.include_builtin = include_builtin
        self.questions: List[str] = []
        self.answers: List[str] = []
        self.categories: List[str] = []
        self._exact_answers: Dict[str, str] = {}

        if include_builtin:
            for q, a in BUILTIN_FAQ:
                self._add(q, a, "内置示例")
        for q, a, cat in load_faq_csv(self.csv_path):
            self._add(q, a, cat)

        if tokenize_mode is None:
            tokenize_mode = "char" if backend in {"lsa"} else "word"
        self.tokenize_mode = tokenize_mode

        self._is_default_corpus = self._same_path(self.csv_path, DEFAULT_FAQ)
        self.retriever = make_retriever(
            backend,
            tokenize_mode=tokenize_mode,
            threads=threads,
            **retriever_kwargs,
        )
        t0 = time.perf_counter()
        retrieval_docs = (
            [retrieval_text(q, a) for q, a in zip(self.questions, self.answers)]
            if backend == "bge"
            else self.questions
        )
        self.retriever.fit(retrieval_docs)
        self.fit_seconds = time.perf_counter() - t0

        self.calibration_path = Path(calibration_path) if calibration_path else CALIBRATION_JSON
        if calibrate and isinstance(self.retriever, HybridRetriever):
            self._setup_hybrid_calibrators()
        self.calibrator = (
            self._load_calibration() if calibrate else ScoreCalibrator(a=1.0, b=0.0)
        )

    # -- 内部 --
    @staticmethod
    def _same_path(a: Path, b: Path) -> bool:
        try:
            return a.resolve() == b.resolve()
        except OSError:
            return False

    def _add(self, q: str, a: str, cat: str) -> None:
        # 去重：`include_builtin=True` 时，旧内置示例可能与 D2 题库里的同一条问题重复
        if q in self._exact_answers:
            return
        self._exact_answers[q] = a
        self.questions.append(q)
        self.answers.append(a)
        self.categories.append(cat)

    @property
    def _calib_key(self) -> str:
        return f"{self.backend}|{self.tokenize_mode}"

    def _load_calibration(self) -> ScoreCalibrator:
        if self.calibration_path.is_file():
            try:
                blob = json.loads(self.calibration_path.read_text(encoding="utf-8"))
                entry = blob.get(self._calib_key)
                if entry:
                    return ScoreCalibrator(a=entry["a"], b=entry["b"])
            except (json.JSONDecodeError, KeyError, TypeError):
                pass
        # 没有现成标定文件时，用随仓库交付的 dev 集现场标定（仅默认题库有效）
        if self._is_default_corpus and DEV_CSV.is_file():
            calib = self.fit_calibration()
            save_json(self.calibration_path, {**self._existing_calibration(), self._calib_key: calib.to_dict()})
            return calib
        return ScoreCalibrator(a=6.0, b=0.45)

    def _existing_calibration(self) -> Dict[str, dict]:
        if self.calibration_path.is_file():
            try:
                return json.loads(self.calibration_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _dev_score_extremes(self, retriever) -> Tuple[List[float], List[float]]:
        """在 dev 集上取每条 query 的最高原始分，按可答/超纲分成正负例。"""
        pos: List[float] = []
        neg: List[float] = []
        for query, gold in load_qa_pairs(DEV_CSV):
            scores = retriever.score_all(query)
            if scores.size == 0:
                continue
            (pos if gold >= 0 else neg).append(float(scores.max()))
        return pos, neg

    def fit_calibration(self) -> ScoreCalibrator:
        """在 dev 集上标定：可答样本 top1 原始分为正例，超纲样本 top1 原始分为负例。"""
        pos, neg = self._dev_score_extremes(self.retriever)
        return ScoreCalibrator.fit(pos, neg)

    def _setup_hybrid_calibrators(self) -> None:
        """混合检索需要先给两路子检索器各配一个标定器（各自在自己的分数尺度上标定）。"""
        assert isinstance(self.retriever, HybridRetriever)
        blob = self._existing_calibration()
        children = [self.retriever.lexical, self.retriever.semantic]
        cals: List[ScoreCalibrator] = []
        new_entries: Dict[str, dict] = {}
        for child in children:
            key = f"{child.name}|{self.tokenize_mode}"
            entry = blob.get(key)
            if entry:
                cals.append(ScoreCalibrator(a=entry["a"], b=entry["b"]))
                continue
            pos, neg = self._dev_score_extremes(child)
            cal = ScoreCalibrator.fit(pos, neg)
            cals.append(cal)
            new_entries[key] = cal.to_dict()
        self.retriever.set_calibrators(cals[0], cals[1])
        if new_entries:
            save_json(self.calibration_path, {**blob, **new_entries})
        # 融合后的分数尺度仍与单路不同，因此还要在 dev 上对本路融合分再标定一次，
        # 保证 0.65 这个阈值在五路 backend 之间含义一致。

    # -- 对外接口 --
    def retrieve(self, text: str, topk: int = 5) -> List[Dict[str, object]]:
        """返回 topk 候选（含标定后的可信度），供融合生成与日志分析使用。"""
        if not text or not text.strip() or not self.questions:
            return []
        scores = self.retriever.score_all(text)
        if scores.size == 0:
            return []
        k = min(topk, scores.size)
        order = order_desc(scores)[:k]
        out = []
        for i in order:
            out.append(
                {
                    "idx": int(i),
                    "question": self.questions[int(i)],
                    "answer": self.answers[int(i)],
                    "category": self.categories[int(i)],
                    "raw_score": float(scores[int(i)]),
                    "score": self.calibrator.transform(float(scores[int(i)])),
                }
            )
        return out

    def exact_answer(self, text: str) -> str | None:
        """优先按原题查表，只对完整的介绍类问句去除口语前缀。"""
        question = text.strip()
        if question in self._exact_answers:
            return self._exact_answers[question]
        match = _INTRO_PREFIX.fullmatch(question.rstrip("。！？?!"))
        if not match:
            return None
        subject = match.group(1)
        subject = re.sub(r"^(卫津路校区|北洋园校区)的(?=.)", r"\1", subject)
        subject = subject.replace("六一五路公交", "615路公交")
        answer = self._exact_answers.get("介绍一下" + subject)
        if answer is None and self._is_default_corpus and subject in _INTRO_QUESTIONS:
            answer = self._exact_answers.get(_INTRO_QUESTIONS[subject])
        return answer

    def answer(self, text: str) -> Tuple[str, float, float]:
        """返回 (best_answer, top1_score, score_margin)。

        标准问句或其完整口语别名匹配时直接查表，只有一个候选，返回 (答案, 1.0, 1.0)。
        其余问法使用相似度检索：
        - `top1_score`：标定后的可信度，落在 [0,1]，可直接与 `config.yaml` 的 0.65 比较；
        - `score_margin`：**原始分的相对间隔** `(raw1 - raw2) / raw1`，同样落在 [0,1]；raw2 取
          第一个与 top1 **答案不同**的候选——这样补多少条同义问法都不会自己压低自己的 margin。
          不用「两个 sigmoid 之差」是因为标定曲线两端饱和，会把正确答案的间隔压到 0.05 以下，
          与 `margin_threshold: 0.10` 冲突（实测会误拒大量正确命中）。
        """
        if not text or not text.strip() or not self.questions:
            return "", 0.0, 0.0
        exact = self.exact_answer(text)
        if exact is not None:
            return exact, 1.0, 1.0
        scores = self.retriever.score_all(text)
        if scores.size == 0:
            return "", 0.0, 0.0
        order = order_desc(scores)
        top1 = int(order[0])
        raw1 = float(scores[top1])
        raw2 = 0.0
        for j in order[1:]:
            if self.answers[int(j)] != self.answers[top1]:
                raw2 = float(scores[int(j)])
                break
        p1 = self.calibrator.transform(raw1)
        if p1 <= 0.0:
            return "", 0.0, 0.0
        denom = raw1 if abs(raw1) > 1e-9 else 1.0
        margin = max(0.0, (raw1 - raw2) / denom) if raw1 > 0 else 0.0
        return self.answers[top1], round(p1, 4), round(min(1.0, margin), 4)

    # -- 诊断信息 --
    def describe(self) -> Dict[str, object]:
        return {
            "backend": self.backend,
            "tokenize_mode": self.tokenize_mode,
            "docs": len(self.questions),
            "csv_path": str(self.csv_path),
            "calibrator": self.calibrator.to_dict(),
            "fit_seconds": round(self.fit_seconds, 4),
            "index_bytes": self.retriever.index_bytes,
        }


def order_desc(scores):
    """按分数降序返回索引数组（numpy 数组，避免全排序开销）。"""
    import numpy as np

    return np.argsort(-scores, kind="stable")


class BM25QA(LocalQA):
    """兼容旧接口的 BM25 问答（`run_pi_offline.py` 直接使用）。"""

    def __init__(self, csv_path: str | None = None, include_builtin: bool = True, **kwargs):
        kwargs.setdefault("backend", "bm25")
        super().__init__(csv_path=csv_path, include_builtin=include_builtin, **kwargs)


# --------------------------------------------------------------------------- #
# 意图路由
# --------------------------------------------------------------------------- #
class IntentRouter(Router):
    """规则 + 检索置信度融合的三分类路由。

    判据优先级：
    1. 系统指令（短句 + 控制类关键词）→ `cmd`
    2. 检索置信度高（score / margin 同时达标）→ `qa`
    3. 有疑问句式但置信度中等 → `qa`
    4. 其余 → `chat`

    纯关键词路由（旧 `KeywordRouter`）在“你觉得我应该考研吗”这类句子上会误判为 `qa`，
    而纯阈值路由会把“图书馆几点关门”误判为 `chat`；两者融合才稳。
    """

    CMD_KEYWORDS = (
        "停下", "停止", "停一下", "别说了", "不要说了", "别念了", "闭嘴", "安静", "静音",
        "关掉", "关闭", "关机", "重启", "退出", "结束对话", "取消", "暂停", "继续播",
        "再说一遍", "重新说", "再念一遍", "音量", "大点声", "小点声", "大声", "小声",
        "调大", "调小", "调高", "调低", "麦克风", "我不想听", "别吵",
        # 真实打断语（来自成员 1 的 D1 录音集，见 qa/data/route_d1_cases.csv）：
        # 插话时人往往“先说一句别说了，再接着讲新问题”，整句可能很长，
        # 所以判定不能看整句长度，只能看开头窗口。
        "说重点", "太长了", "讲得太长", "废话", "先别",
    )
    QUESTION_CUES = (
        "吗", "呢", "什么", "怎么", "怎样", "如何", "多少", "哪", "几", "为什么", "是不是",
        "能不能", "可不可以", "请问", "谁", "何时", "哪些", "有没有",
    )
    CMD_LEAD_RE = re.compile(r"^(停|别|关(?!于)|退出|结束|取消|静音|重启|音量|把声音|大声|小声|调)")
    # 音量类指令常把动词放在中间（“声音小一点”“音量再大一些”），用模式而非关键词匹配
    CMD_VOLUME_RE = re.compile(r"(声音|音量).{0,3}(大|小|减|加|调|关|开|放)")

    def __init__(
        self,
        qa: Optional[QA] = None,
        score_threshold: float = 0.70,
        margin_threshold: float = 0.0,
        cue_score_floor: float = 2.0,
        cmd_max_len: int = 12,
        params_path: str | Path | None = None,
    ):
        self.qa = qa
        self.score_threshold = float(score_threshold)
        self.margin_threshold = float(margin_threshold)
        self.cue_score_floor = float(cue_score_floor)
        self.cmd_max_len = int(cmd_max_len)
        self.params_path = Path(params_path) if params_path else ROUTER_PARAMS_JSON
        self._load_params()

    # -- 参数持久化 --
    def _load_params(self) -> None:
        if not self.params_path.is_file():
            return
        try:
            blob = json.loads(self.params_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return
        for key in ("score_threshold", "margin_threshold", "cue_score_floor", "cmd_max_len"):
            if key in blob:
                setattr(self, key, float(blob[key]) if key != "cmd_max_len" else int(blob[key]))

    def save_params(self, path: str | Path | None = None) -> None:
        save_json(
            Path(path) if path else self.params_path,
            {
                "score_threshold": self.score_threshold,
                "margin_threshold": self.margin_threshold,
                "cue_score_floor": self.cue_score_floor,
                "cmd_max_len": self.cmd_max_len,
            },
        )

    # -- 判据 --
    def is_command(self, text: str) -> bool:
        """指令判定：只看**开头窗口**，不看整句长度。

        真实插话是“先说一句别说了，再接着讲新问题”，整句常有 15–20 字
        （D1 实测：“先别说了，换个话题聊聊今天天气”）。早期写法要求整句 ≤14 字，
        会把这类句子漏判成 chat，用户说“别说了”机器人还在讲——上板前必须避免。
        """
        t = text.strip()
        if not t:
            return False
        if self.CMD_LEAD_RE.match(t):  # 首字就是指令动词，长度不限
            return True
        head = t[: max(1, self.cmd_max_len)]
        return any(k in head for k in self.CMD_KEYWORDS) or bool(self.CMD_VOLUME_RE.search(head))

    def has_question_cue(self, text: str) -> bool:
        return any(c in text for c in self.QUESTION_CUES)

    def looks_like_question(self, text: str) -> bool:
        """短句或带疑问词才算“在提问”。

        D1 实测暴露的反例：用户复述“我们这套语音助手完全离线运行在树莓派上，支持流式语音识别和
        随时插话打断”，与题库条目高度相似（检索分 0.997），但它是一句**陈述**，不应走问答。
        长陈述句即使用词命中，也交给对话模型——否则机器人会答非所问。
        """
        t = text.strip()
        return len(t) <= self.cmd_max_len or self.has_question_cue(t)

    def classify(self, text: str, score: float, margin: float) -> RouteLabel:
        """唯一的判定入口：`route()`、`tune()`、`bench_router.py` 都走这里，避免三处逻辑漂移。"""
        if self.is_command(text):
            return "cmd"
        if (score >= self.score_threshold
                and margin >= self.margin_threshold
                and self.looks_like_question(text)):
            return "qa"
        # cue_score_floor >= score_threshold 时视为关闭兜底（调参时用于消融该规则）
        if (self.cue_score_floor < self.score_threshold
                and self.has_question_cue(text)
                and score >= self.cue_score_floor):
            return "qa"
        return "chat"

    def route(self, text: str) -> RouteLabel:
        if not text or not text.strip():
            return "chat"
        if self.qa is None:
            # 没有检索器时的降级：疑问句 → qa
            return "cmd" if self.is_command(text) else ("qa" if self.has_question_cue(text) else "chat")
        # 完整题库问句有时超过短句判定的 14 字上限，命令仍然优先处理。
        if isinstance(self.qa, LocalQA) and self.qa.exact_answer(text) is not None:
            return "cmd" if self.is_command(text) else "qa"
        _, score, margin = self.qa.answer(text)
        return self.classify(text, float(score), float(margin))

    def tune(self, rows: Sequence[Tuple[str, str]], qa: Optional[QA] = None) -> Dict[str, float]:
        """在路由开发集上网格搜参（避免在测试集上调阈值）。"""
        qa = qa or self.qa
        if qa is None:
            raise ValueError("tune() 需要 qa 实例来给出检索置信度")
        scored = []
        for text, label in rows:
            _, score, margin = qa.answer(text)
            scored.append((text, label, float(score), float(margin)))

        best = {"acc": -1.0, "score_threshold": self.score_threshold,
                "margin_threshold": self.margin_threshold, "cue_score_floor": self.cue_score_floor}
        # 网格刻意取粗：dev 集只有 45 条，细网格会过拟合
        for st in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
            for mt in [0.0, 0.05, 0.10, 0.15]:
                for cf in [2.0, 0.10, 0.40, 0.45, 0.50, 0.55]:
                    self.score_threshold, self.margin_threshold, self.cue_score_floor = st, mt, cf
                    correct = sum(
                        1 for text, label, score, margin in scored
                        if self.classify(text, score, margin) == label
                    )
                    acc = correct / max(1, len(scored))
                    if acc > best["acc"]:
                        best = {"acc": acc, "score_threshold": st,
                                "margin_threshold": mt, "cue_score_floor": cf}
        self.score_threshold = best["score_threshold"]
        self.margin_threshold = best["margin_threshold"]
        self.cue_score_floor = best["cue_score_floor"]
        return best

    def describe(self) -> Dict[str, float]:
        return {
            "score_threshold": self.score_threshold,
            "margin_threshold": self.margin_threshold,
            "cue_score_floor": self.cue_score_floor,
            "cmd_max_len": self.cmd_max_len,
        }


class KeywordRouter(IntentRouter):
    """兼容旧类名：现在等价于 `IntentRouter`（未注入 qa 时退化为纯规则路由）。"""


__all__ = [
    "BUILTIN_FAQ",
    "BM25QA",
    "IntentRouter",
    "KeywordRouter",
    "LocalQA",
    "available_backends",
    "load_faq_csv",
    "load_qa_pairs",
]
