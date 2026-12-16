# 成员 4 交付：单轮问答 + 意图路由 + 语音唤醒 + 互审（`feat/qa`）

本目录对应分工文档中「单轮问答 QA + 意图路由 + 语音唤醒 + 统稿」这一块，即
**D2（扩充中文 FAQ 库与评测集）** 与 `QA` / `Router` 两个接口实现，以及第 158 行要求的
「和成员 5 互审 `core/engine.py`」和第 154 行的「与成员 3 联调检索+生成融合」。

> 一句话结论：**把检索分数做概率标定之后，bge 向量检索的 Top-1 从 TF-IDF 的 0.70 提到 0.80，
> 意图路由从规则版 0.82 提到 0.93（换成 bge 置信度 0.94）；混合检索在 Top-3 与误答率上最好**。
> 所有数字都由本目录的考卷实测得到，三条命令可复现。

> **2026-12-16 更新（446 条题库 / 118 条考卷 / hybrid 主链路）**
>
> 题库并入北洋园等 106 条校园条目后，再加 24 条泛问别名（“天津大学北洋园校区/怎么样/有什么/在哪里…”）；
> 单人/多人配置统一为 **hybrid（BM25 + bge）**；bge 索引改为「问题：答案前 50 字」；
> 路由 `margin` 改为**取第一个答案不同的候选**；引擎在 `score >= 0.85` 时免检 margin，只有 0.65–0.85 灰区看 margin。
> 最新结果（`results/bench_qa.csv`、`results/bench_router.csv`）：
>
> | 项 | 316 / 90 条（旧） | 446 / 118 条（新） |
> | :-- | :-- | :-- |
> | 主链路 | bge（多模式）/ bm25（单模式） | **hybrid** |
> | Top-1（按 gold id） | 0.800（bge） | **0.795**（hybrid；原 60 条子集 0.850） |
> | Top-1（按答案等价） | — | **0.833** |
> | Top-3 / MRR@5 | 0.900 / 0.835 | **0.923 / 0.856** |
> | 召回@0.65 / 误答@0.65 | 0.717 / 0.033 | **0.769 / 0.050** |
> | 引擎采纳可答题 / 其中答对 | — | **0.910 / 0.782** |
> | 路由准确率（120 条） | 0.925 | **0.917** |
>
> 下面 3.x 里 316 条时期的表格保留为历史存档，**最新数字以本块与 `results/` 为准**。

---

## 1. 交付清单

| 交付物 | 文件 | 说明 |
| :-- | :-- | :-- |
| **D2 题库** | `data/faq.csv`（**446 条**） | 严格按交接格式：仅 `question,answer` 两列、UTF-8 |
| **D2 考卷** | `data/qa_eval.csv`（118 条） | `query,gold_id`；`gold_id=-1` 表示“知识库无答案”（超纲题） |
| 题库类别表 | `data/faq_meta.csv` | `id,question,category`，24 个主题；报告统计用，不破坏 D2 约定 |
| 阈值标定集 | `data/qa_dev.csv`（79 条） | 与考卷 **query 与 gold 全不重叠** |
| 路由评测集 | `data/route_eval.csv`（120 条）+ `data/route_dev.csv`（45 条） | qa/chat/cmd 各 40（dev 各 15） |
| 检索实现 | `retrievers.py` `tokenizers.py` | TF-IDF / BM25 / LSA / bge-onnx / hybrid 五路 + Platt 标定 |
| 接口实现 | `local_qa.py` | `LocalQA(QA)`、`IntentRouter(Router)`；保留 `BM25QA` / `KeywordRouter` 旧名 |
| **检索+生成融合** | `fusion.py` | `GroundedDialogue(Dialogue)`：检索优先、生成兜底，成员 3 一行接入 |
| 跑分脚本 | `bench_qa.py` `bench_router.py` | 输出标准 CSV + Markdown 表 |
| 唤醒 | `kws.py` `make_keywords.py` `bench_kws.py` | sherpa-onnx `KeywordSpotter` 封装 + keywords 生成 + 评测协议 |
| **D1 体检** | `data/check_d1.py` | 音频规格 + manifest 一致性校验（成员 5 合并 5 人音频时直接用） |
| **真实口语回归集** | `data/route_d1_cases.csv` | 成员 1 的 D1 转写 9 条，固化成路由回归用例（见 3.6） |
| **代码互审** | `notes/engine_review.md` | `core/engine.py` 351 行审出 6 条问题（含 2 个并发缺陷） |
| **汇报材料** | `notes/standup_40s.md` | 40 秒口播稿（含计时点与提问预案） |
| 单测 | `tests/test_qa_core.py` | **31 项**，不需要任何大模型即可跑 |
| 结果 | `results/*.csv` `results/*.md` | 本文所有数字的来源 |

---

## 2. 复现（三条命令）

```bash
# 0) 依赖（与仓库 4.2 节一致；numpy 红线仍是 <2.0）
pip install jieba onnxruntime            # rank-bm25 不需要，本实现自带 BM25
pip install sherpa-onnx                  # 只有语音唤醒需要

# 1) 重建数据集（校验字段、重复、gold 引用、dev/test 泄漏、类别分布）
python qa/data/build_data.py

# 2) 检索跑分（--model-dir 指向 bge ONNX；没有模型时只跑前四路）
python qa/bench_qa.py --backends all --threads 4 --model-dir ~/models/bge-small-zh-v1.5

# 3) 路由跑分（--backend 决定用哪一路检索分数）
python qa/bench_router.py --backend bm25 --threads 4

# 自检：28 项单测（不需要模型、不需要树莓派）
python -m unittest discover -s qa/tests -t .
```

bge 模型（int8，约 24 MB）与词表获取方式见 `data/build_emb.py` 顶部注释；
题库向量一次性算好（`python qa/data/build_emb.py --model-dir <dir> --with-lsa`），
产物 `data/faq_emb.npy`（632 KB）按铁律**不入 Git**，放群文件。

---

## 3. 实测结果

### 3.1 五路检索（历史存档：考卷 90 条；最新 118 条口径见顶部更新块）

| backend | 分词 | Top-1 | Top-3 | MRR@5 | 召回@t | 误答@t | 精确率@t | p95 延迟 | 索引 |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| `tfidf` | jieba 词级 | 0.700 | 0.817 | 0.764 | 0.550 | 0.167 | 0.733 | 0.2 ms | 1419 KB |
| `bm25` | jieba 词级 | 0.650 | 0.817 | 0.742 | 0.633 | 0.100 | 0.704 | **0.1 ms** | 1422 KB |
| `lsa` | 字符 1–2gram | 0.667 | **0.900** | 0.790 | 0.550 | 0.133 | 0.733 | 0.4 ms | 1152 KB |
| `bge` | WordPiece | **0.800** | 0.850 | **0.829** | 0.717 | 0.033 | **0.827** | 1.7 ms | **632 KB** |
| `hybrid`(w=0.4) | BM25+bge | 0.767 | **0.900** | **0.835** | 0.750 | **0.033** | 0.804 | 1.9 ms | 2054 KB |

> 延迟为本机（x86，4 线程）实测，**树莓派上必须重测**；索引体积是板端常驻成本。

读法：
- **Top-1 决定“直接念出去的答案对不对”** → bge 最优（0.800，TF-IDF 有 0.700）；
- **MRR@5 决定“答案在不在前三里”** → hybrid 最优（0.835），Top-3 也并列最高（0.900）；
- **误答率决定“胡编风险”** → bge 与 hybrid 并列最优（0.033，30 条超纲题只有 1 条越过阈值）；
- **bm25 是性价比基线**：0.1 ms、不带模型，召回反超 TF-IDF（0.633 vs 0.550），B0 保底版够用；
- **bge 索引只有 632 KB**，比 TF-IDF/BM25 的 1.4 MB 更省，对 4 GB 板子几乎无压力。

### 3.2 一次踩坑：混合检索不能“按 top1 归一”

第一版 hybrid 用“各路分数除以本次 query 的最高分再加权”，结果 **误答率从 0.10 涨到 0.633**：
因为按 top1 归一后，任何 query（包括“今天天气怎么样”）的最高分都被强行拉成 1.0，置信度失去意义。
改成**先各自标定为概率、再加权**后误答率降到 0.033。该结论已写进 `retrievers.py` 的注释。

### 3.3 bge 检索指令消融（反直觉结论）

BGE 官方建议给 **query** 加前缀「为这个句子生成表示以用于检索相关文章：」。实测本任务上：

| 配置 | Top-1 | Top-3 | MRR@5 |
| :-- | --: | --: | --: |
| 不加指令（默认） | **0.800** | **0.850** | **0.829** |
| 加官方指令 | 0.083 | 0.250 | 0.168 |

原因：该指令是为“短 query 检索长 passage”的非对称场景设计的；这里是**短问句 vs 短问句**的对称匹配，
指令文本两边都不出现，反而把全部余弦压进 0.55–0.67 的窄带，区分度崩掉。
→ 代码默认 `use_instruction=False`，可用 `--bge-instruction` 复现对照组。

### 3.4 意图路由四段消融（120 条测试集，45 条 dev 上选参）

| 策略 | 准确率(bm25) | 准确率(bge) | 说明 |
| :-- | --: | --: | :-- |
| `rules_only` | 0.817 | 0.817 | 指令关键词 + 疑问句式（旧 `KeywordRouter` 思路） |
| `score_only` | **0.925** | **0.933** | 指令关键词 + 标定分数 ≥ 0.65~0.70 |
| `score+margin` | 0.883 | 0.825 | 再加 Top1/Top2 相对间隔 ≥ 0.05 |
| `score+margin+cue` | 0.900 | 0.933 | 再加“疑问句式兜底”（bge 下调参自动把兜底关掉，`cue_floor=2.0`） |

两个可写的负面结论：
1. **`margin` 双阈值在路由上是负收益**（0.925 → 0.883）。Top1/Top2 间隔反映的是“知识库里有没有近义条目”，
   与“用户是不是在提问”无关，不该当路由判据；
2. **“疑问句式兜底”同样无增益**：bm25 下 +1 个百分点但把“你觉得我应该考研吗”误送进问答；
   bge 下**调参自己把它关掉了**（`cue_floor=2.0`）。
   → 默认配置据此把 `cue_score_floor` 设为 2.0（等价关闭），只信任标定分数。

### 3.5 阈值取舍曲线

`results/threshold_curve.csv` 可直接画图（报告里的“阈值取舍曲线”用它）。要点：
- bge 在 t=0.45–0.65 是平台（召回 0.72–0.78、误答 0.03–0.13）；
- **`config.yaml` 原有的 0.65 恰好落在拐点上**，标定之后不需要改；
- 调到 0.85 可把误答压到 0（精确率 0.91），代价是召回掉到 0.53。

### 3.6 真实录音集验证（D1，成员 1 录制）

合成考卷再像口语也是“造”的。拿到成员 1 的 D1 录音后做了一次真实数据验证，结果很值得写：

**第一步：体检（`python qa/data/check_d1.py --dir <D1目录>`）**

| 检查项 | 结果 |
| :-- | :-- |
| 音频规格 | ✅ 9 个 wav 全部 16 kHz / 单声道 / PCM_16，总时长 51.6 s |
| manifest 列格式 | ✅ 3 列 TAB 分隔 |
| **文件名一致性** | ❌ **manifest 写 `m1_01.wav…`，磁盘上是 `1.wav…9.wav`**（9 条对 9 个） |

工时长的错不是音频质量，而是这种**静默错位**：CER 脚本不会报错，只会把 A 的文本配到 B 的音频上，
最后数字全错还查不出来。所以 `check_d1.py` 对“数量相等但名字全不匹配”的情况直接判 ERROR，
并可用 `--emit-fixed` 生成按顺序对齐的 manifest。本次还做了独立交叉验证：
manifest 的场景顺序是 4 短 + 2 长 + 3 中，而磁盘文件时长恰好是 2.8–4.1 s ×4、13.2/11.0 s ×2、
3.2–5.4 s ×3 —— **时长分布与场景顺序吻合**，说明确实是按顺序打包改名。

**第二步：拿 9 条真实转写跑路由（改动前 4/9，改动后 9/9）**

真实数据立刻打脸三个地方，全部已修：

| 问题 | 现象 | 修复 |
| :-- | :-- | :-- |
| **题库缺演示问题** | “简单介绍一下树莓派是什么”检索分仅 0.070 → 掉进对话分支 | 新增 6 条「演示与常识」（树莓派/天津/头晕心慌/是否联网）→ 316 条，分数 0.997 |
| **打断句按整句长度判定** | “先别说了，换个话题聊聊今天天气”（15 字）被漏判成 chat | `is_command` 改为只看**开头 12 字窗口**，并补 “说重点/太长了/先别” 等真实打断语 |
| **长陈述句被误判成问答** | “我们这套语音助手完全离线运行…”检索分 0.997 就判 qa | 新增 `looks_like_question()` 闸：长句且无疑问词 → 交给对话 |

第一条尤其重要：`run_pi_offline.py` 的 demo 问的正是“树莓派是什么”“天津有什么好玩的地方”，
修之前这两句会掉进 Qwen 对话分支（首包 0.88 s 变成 2.98 s），**demo 的头条数字会直接崩**。

回归确认：120 条合成集路由准确率仍是 **0.925**（bm25）/ **0.933**（bge），没有为了真实集牺牲合成集。

### 3.7 课程原版 TF-IDF 基线对照（`qa/course_baseline.py`）

课程 `QA_base.zip` 的方案是：jieba 分词 + 停用词表 + 自定义词典 → gensim `TfidfModel`
（idf = log2(N/df)、tf·idf、L2 归一化）→ `MatrixSimilarity` 余弦，题库只有 **17 条心脏病问答**。
用 numpy 复刻同一套打分（不引入 gensim），跑三组对照：

| 实验 | 结果 | 说明 |
| :-- | :-- | :-- |
| ① 自洽性：课程算法在自带 17 问上 | Top-1 = 16/17 = **0.941** | 复刻忠实度检查（剩 1 条自匹配失败） |
| ② 课程算法 + D2 316 条题库 | Top-1 **0.317**、Top-3 0.550、MRR 0.443 | 同数据下低于自研 TF-IDF（0.700）/ BM25（0.650） |
| ③ 课程 17 条题库面对 60 条校园问句 | 平均最高余弦 **0.212**（同样问句在 D2 题库上 0.721） | 换话题就答不上来 |

两个能写进报告的结论：
1. **数据是主要瓶颈**：同一套算法换 316 条题库，Top-1 从"几乎答不上"到 0.317；
2. **算法本身也有差距**：同数据下 0.317 vs 0.700，差在 `df≥2` 过滤会丢掉只出现在一条 FAQ 里的专有词，
   且 `log2` IDF 没有平滑（我的实现用 `log((1+N)/(1+df))+1`）。


---

### 3.8 真实闲聊语料上的路由误判（`qa/bench_router_chatfp.py`）

我的 chat 测试集是手写的，可能偏"理想"。课程 `chatbot.zip` 里的青云语料（117381 条真实问句/应答对）
正好可以量一下"面对真实闲聊，路由会不会错判成问答"（错判的代价是答非所问，比回退闲聊更糟）：

| 分布（随机抽 300 条，seed=0） | chat 292 / **qa 7** / cmd 1 |
| :-- | :-- |
| 误判为 `qa` 的比例 | **7/300 = 0.023** |

被判成 qa 的 7 条里有明显的"分数虚高"：`你见过便便没`（score 0.99）→ 答成"参加二次答辩"、
`睡觉吧，睡觉就不想了`（0.76）→ 答成"闭馆前请及时离馆"。原因是**短句 + 生僻词会让 BM25 原始分偏高**，
标定曲线是按校园问句拟合的，对这类输入偏乐观。

结论：手写 chat 集确实偏理想，但真实语料上的误判率只有 **2.3%**，属于可接受范围；
真机联调时建议把 `qa.score_threshold` 从 0.70 提到 0.75（bge 在这段是平台区，召回掉得不多）。

---

## 4. 检索 + 生成融合（`fusion.py`，与成员 3 联调）
0.5B 本地模型最容易“一本正经编事实”（分工文档原话：编出假景点）。融合的做法是**不给它自由生成的机会**：

```
检索命中且 score ≥ 阈值  →  把标准答案当唯一事实源，让模型只做口语化改写（去 Markdown/控长度）
否则                    →  透明地 yield from 原对话模型
```

给成员 3 的接入方式只有一行，接口仍是 `core.interfaces.Dialogue`：

```python
from qa.fusion import GroundedDialogue
dialogue = GroundedDialogue(qa, LocalLlamaDialogue(...))   # 引擎代码不用改
```

已验证的行为（`tests/test_qa_core.py::TestFusion`，用仓库自带 `MockDialogue` 跑通链路）：
1. 高置信命中时，输出文本里的事实必须来自检索答案（用“只回吐提示词里标准答案”的假模型验证）；
2. 未命中时请求原样转交给基础对话模型（断言出现 MockDialogue 的“天津天气晴朗”脚本）；
3. `polish=False` 时跳过模型、直接用检索答案（B0 低延迟路径）；
4. `cancel()` 后生成立即停止，不再吐字（对应打断场景）；
5. `sanitize_for_tts()` 会清掉 Markdown、链接、emoji、括号注释，并在逗号/句号处截断，
   保证交给 TTS 的是“一句能念的话”。

> 局限：改写质量取决于真实 0.5B 模型，本机没有 gguf 权重，所以**只验证了契约与链路，没验证文采**。
> 成员 3 的 checkpoint 到位后，建议用 5~10 句做一次 A/B 听感对比（原文 vs 改写）。

---

## 5. 代码互审：`core/engine.py`（`notes/engine_review.md`）

审阅 351 行，按严重度列了 6 条，其中 **2 个跨回合并发缺陷**会影响 B4 的核心卖点：

| 编号 | 严重度 | 问题 |
| :-- | :-- | :-- |
| F1 | 高 | `_turn_cancel` 跨回合复用，旧 TTS 线程可能以 `interrupted=False` 提交**新回合**的历史 |
| F2 | 高 | `_sentence_queue` 在回合开始时被替换，旧 `_tts_loop` 每轮按属性读取 → 两个线程抢同一队列 |
| F3 | 中 | `config.yaml` 从未被任何运行时加载，`qa_score_threshold` 硬编码在 `run_pi_offline.py`（0.55） |
| F4 | 中 | 被打断时“正在播的半句”不进历史，下一轮模型不知道自己说到哪 |
| F5 | 低 | `wait_idle(timeout=30)` 超时仍按“播完”提交 |
| F6 | 提示 | `qa_score_threshold` 语义已变为“标定概率”，需在注释里写清 |

每条都给了行号、复现步骤与最小改法（F1 只需在 `_commit_assistant_history` 里加一行 turn_id 校验）。
另外也记录了 4 处做对的地方（预滚缓冲补帧、`history[:-1]` 快照、双保险提交、双布尔开关做消融）。

---

## 6. 与 `core/interfaces.py` / `config.yaml` 的对齐

```python
QA.answer(text) -> (best_answer, top1_score, score_margin)   # 后两个已归一到 [0,1]
Router.route(text) -> "qa" | "chat" | "cmd"
```

- `qa_score_threshold` 现在指 **Platt 标定后的可答概率**，语义是“这句话有多可能是知识库能答的”；
- `margin_threshold: 0.10` 的语义变成“Top-1 原始分比 Top-2 高 10%”，**建议 B4 里设为 0.0**（见 3.4）；
- `BM25QA(csv_path=..., include_builtin=...)` 与 `KeywordRouter()` 旧调用仍可用
  （`run_pi_offline.py` 只改两行：注入 `qa`、优先读 D2 题库）。

**给成员 5 的一行集成说明**：`KeywordRouter()` → `KeywordRouter(qa=qa)`，路由准确率 0.82 → 0.93；
不注入也能跑（退化为纯规则），不会破坏现有板端流程。

---

## 7. 语音唤醒（`qa/kws.py` + `qa/make_keywords.py`）

**模型**：`sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01`（3.3 M 参数，int8 编码器），
建模单元是 **ppinyin（声母 + 带调韵母）**，词表只有 227 个 token。

**坑 1（最容易踩）**：这个模型**不能把汉字写进 keywords.txt**，必须转成 ppinyin：

```bash
python qa/make_keywords.py --tokens ~/models/kws/tokens.txt --words 你好小派 小派小派 \
    --boost 2.0 --threshold 0.35 --out ~/models/kws/keywords.txt
#  n ǐ h ǎo x iǎo p ài :2 #0.35 @你好小派
#  x iǎo p ài x iǎo p ài :2 #0.35 @小派小派
```

`make_keywords.py` 现在支持 `ppinyin` / `cjkchar`，并会按词表内容**自动嗅探**类型。
写错格式不会报错，只会永远唤不醒——这是最容易被误判成"模型没效果"的地方。

**实测（模型自带真人 16 kHz 录音：7 条 / 35.6 s / 8 个不同唤醒词）**

| threshold | 唤醒词召回 | 文件触发 | 误唤醒（无关语句） |
| :-- | --: | :-- | --: |
| 0.20 / 0.25 / 0.30 | **7/8 = 0.875**（漏「落实」） | 4/7 | 0 |
| 0.35 / 0.45 | 6/8 = 0.750（另漏「法国」） | 4/7 | 0 |


→ **阈值 0.20–0.30 最稳**：8 个词中 7 个、零误唤醒；取 **0.25**（0.35 起开始连带漏「法国」）。
（按文件统计只有 4/7，是因为 7 段音频里含 8 个词、有的文件含两个词，按文件算会低估。）

**坑 2（Windows 专属）**：`C:\Windows\System32\onnxruntime.dll`（系统自带 1.17.1）会抢在 wheel 之前被加载，
报 `The requested API version [23/28] is not available`。解法：把 onnxruntime(≥1.28) 的
`onnxruntime.dll` 复制到 `sherpa_onnx/lib/` 与 pyd 同目录。**Linux / 树莓派上没有这个问题。**

**坑 3**：VITS 类模型要读 `.fst`，而 kaldifst 的 `ifstream` 打不开**含中文的路径**
（报 `[E] Error opening input stream '...phone.fst'`）。解法：`os.chdir(模型目录)` 后用相对文件名。
KWS 模型不读 `.fst`，所以不受影响。

**还没做的一件**：真人自录的唤醒率。合成音频**不能**用来测唤醒率——对照实验里
把 8 kHz VITS 合成的人声上采样到 16 kHz 后，连官方词都只触发 2/6，瓶颈是丢了 4–8 kHz 高频。
所以提供了 `qa/record_wakeword.py`（有麦克风的同学按提示录 15+15 条、自动写 manifest），
录完直接 `python qa/bench_kws.py --pos-dir assets/kws/pos --neg-dir assets/kws/neg`。

**真人语音上的误唤醒（用课程资料里的标贝数据）**：课程 `speech/语音合成/tacotron2/data_mandarin/biaobei`
带 99 条真人女声（22.05 kHz，合计 5.51 分钟）。重采样到 16 kHz 后作为负样本，
threshold 0.20–0.45 **全部 0 次误唤醒**（`--extra-neg-dir` 参数可直接复现）。
但 5.5 分钟太短：按 rule of three，95% 置信上界约 **33 次/小时**，
所以这条只能说明"没有明显误唤醒"，**不能**证明"每小时 0 次"——要报这个数得录 ≥1 小时。

---

## 8. 已知限制（写报告时照抄，别藏着）

1. **语料是示例性的**：316 条覆盖校园通用办事流程，**刻意不写具体电话/地址/金额**（不同校区、不同年份会变）。
   上线前按学校官方通知逐条校对，或明确标注“演示用知识库”。
2. **考卷主体是人工改写的口语化问句**。已加入成员 1 的 D1 真实转写 9 条做回归（见 3.6），
   但 9 条只能当“用例”不能当“指标”；且真实**ASR 错字**（“房”“法”）还没覆盖。
   **下一步（B4）**：把树莓派 live 模式的真实识别文本沉淀成第二批考卷。
3. **dev 集只有 60 条**，阈值选参方差偏大；网格已取粗，结论按“区间”读，不要过度解读小数位。
4. **延迟是 x86 数据**。必须在 `pi64` 上重跑 `bench_qa.py` 并替换（预计 bge 单条 20–40 ms）。
5. `lsa`/`tfidf` 的矩阵是稠密存储，题库涨到 1 万条会到数百 MB，需要换稀疏实现。
6. **融合文采未验证**：只验证了“事实来自检索”的契约，真实润色效果等成员 3 的权重。

---

## 9. 目录结构

```
qa/
├── data/
│   ├── src/                      # 人工维护的源数据（改这里，再跑 build_data.py）
│   │   ├── faq_01_教务与图书馆.csv / faq_02_后勤资助与升学.csv
│   │   ├── faq_03_医疗交通与科研.csv / faq_04_补充校园卡与资助.csv
│   │   ├── faq_05_演示与常识.csv   # 演示脚本里的问题（树莓派/天津/头晕心慌），缺了 demo 会掉进对话
│   │   ├── qa_eval_src.csv / qa_dev_src.csv     # 用 gold_question 引用，避免手写 id
│   │   └── route_eval.csv / route_dev.csv
│   ├── faq.csv（严格两列）/ faq_meta.csv（类别）  # 构建产物，已纳入 Git
│   ├── qa_eval.csv / qa_dev.csv / route_eval.csv / route_dev.csv
│   ├── route_d1_cases.csv        # D1 真实转写 9 条，路由回归用例
│   ├── stats.json                # 数据统计与一致性校验结果
│   ├── calibration.json          # 各路分数的 Platt 参数
│   ├── router_params.json        # dev 选出的路由阈值
│   ├── build_data.py / build_emb.py / check_d1.py   # 最后一个是 D1 音频集体检
│   └── faq_emb.npy               # bge 题库向量（不入 Git，放群文件）
├── retrievers.py  tokenizers.py  local_qa.py  fusion.py
├── bench_qa.py    bench_router.py
├── kws.py         make_keywords.py  bench_kws.py
├── notes/                        # engine_review.md（互审）、standup_40s.md（汇报稿）
├── results/                      # 跑分产物（CSV + Markdown）
└── tests/test_qa_core.py         # 28 项
```
