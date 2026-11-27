# 代码互审：`core/engine.py`（成员 4 → 成员 5）

日期：2026-11-26｜审阅对象：`core/engine.py`（351 行，提交 `10dd64a`）｜审阅人：成员 4（`feat/qa`）

> 目的对应分工文档第 158 行「和成员 5 互相看一遍 `core/engine.py` 防止逻辑漏洞」。
> 下面按严重程度排序，每条都给行号、复现场景和建议改法。**没有改动你的代码**，改动请你来定。

## 结论先说

状态机主干、预滚缓冲、历史截断的设计是对的，`run_mock_demo.py` 的 B0→B4 对比也证明主路径能跑通。
但有 **2 个跨回合的并发缺陷**会在"连续被打断"时丢历史，另外 `config.yaml` 实际上从未被加载，
这三点建议在真实麦克风接入前修掉，否则上板调试会被"为什么历史不对"困扰很久。

| 编号 | 严重度 | 问题 | 影响 |
| :-- | :-- | :-- | :-- |
| F1 | **高** | `_turn_cancel` 跨回合复用，旧 TTS 线程可能提交新回合历史 | 连续打断后历史错乱，B4 核心卖点失效 |
| F2 | **高** | `_sentence_queue` 在回合开始时被替换，旧 TTS 线程读到新队列 | 两个线程同时消费同一队列 → 丢句/顺序错乱 |
| F3 | 中 | `config.yaml` 没有任何代码加载，参数硬编码在 `run_pi_offline.py` | 改配置不生效；答辩时参数说明对不上 |
| F4 | 中 | 被打断时"正在播的那半句"不进历史 | 下一轮模型不知道自己说到哪 |
| F5 | 低 | `wait_idle(timeout=30)` 超时后仍按"播完"提交 | 长回答被误记为完整播出 |
| F6 | 提示 | `qa_score_threshold` 的语义随我的 PR 变化 | 需在注释里写清"标定概率" |

---

## F1（高）`_turn_cancel` 跨回合复用

**证据**

- L94 定义单个 `threading.Event`，L144 在每回合开始时无条件 `.clear()`，L268 在打断时 `.set()`；
- L257、L259-263 的判断只依赖 `self._turn_cancel` 的状态，**没有 turn_id 校验**；
- L114-135 的 `_commit_assistant_history()` 也**没有 turn_id 参数**。

**复现场景**

1. 第 N 轮助手正在说话，用户插话 → `_trigger_barge_in()` 置位 cancel；
2. 旧的 `_tts_loop` 线程此时卡在 L256 `player.wait_idle(timeout=30.0)`；
3. 用户紧接着说下一句、`asr.endpoint()` 成立 → `_start_turn()` 在 L144 把 cancel **清掉**；
4. 旧线程从 `wait_idle` 醒来，L257 看到 cancel 已清 → 走 L258 以 `interrupted=False` 提交历史；
5. 而 L141-143 已经清空了 `_spoken_sentences`、并把 `_history_committed` 置 False，
   于是新回合被当成"已提交且内容为空"。

**影响**：`【被用户打断】` 的标记和"只把实际播出的句子写进历史"这条核心逻辑，在连续打断时会失准；
组报告里"打断感知对话历史"这个亮点会站不住。

**建议**（最小改动）：把 cancel 变成每回合独立对象，并把 turn_id 传进去。

```python
def _commit_assistant_history(self, turn_id: int, interrupted: bool) -> None:
    with self._lock:
        if turn_id != self._turn_id:      # ← 关键一行：旧回合直接放弃
            return
        ...

# _start_turn 里
turn_cancel = threading.Event()          # 每回合新建，不再复用 self._turn_cancel
self._turn_cancel = turn_cancel
```

## F2（高）`_sentence_queue` 被替换但旧线程按属性读取

**证据**

- L97 初始化；L149 在 `_start_turn()` 里 `self._sentence_queue = queue.Queue()`；
- L229 `item = self._sentence_queue.get()` —— 在 `while True` 里**每轮都重新读属性**。

**复现场景**：旧 `_tts_loop` 尚未退出（例如刚被 `cancel()` 打断、还在 L252 之前的某次 `synth` 里），
新回合替换了队列；旧线程下一轮 `get()` 读到的就是**新队列**，与新线程竞争消费同一条 sentence，
可能出现两句被同一线程连着取走、`sentence_id` 顺序混乱，TTS 出声顺序就错了。

**建议**：队列按回合局部化，作为参数传进 worker，不通过 `self.` 共享：

```python
def _start_turn(...):
    q = queue.Queue()
    self._tts_worker = threading.Thread(target=self._tts_loop, args=(turn_id, q), daemon=True)

def _tts_loop(self, turn_id: int, q: "queue.Queue"):
    while True:
        item = q.get()
        ...
```

## F3（中）`config.yaml` 是"死文件"

全仓库检索 `config.yaml` / `yaml.load`：只有 `scripts/bench_baselines.py` 读了另一个 `pkd/train.yaml`。
`config.yaml` 里的 `qa.score_threshold: 0.65`、`barge_in.trigger_frames: 6`、`preroll_sec: 0.8`
**没有任何运行时代码读取**，真实参数来自 `run_pi_offline.py` 里的硬编码（`qa_score_threshold=0.55`）。

**影响**：一是改配置不生效；二是这个 0.55 与 config 的 0.65 不一致，
而我这次把 `answer()` 的分数改成**标定概率**后，0.55 比实测拐点（0.65~0.70）偏松，误答率会明显升高
（`qa/results/threshold_curve.csv` 里 bm25 从 0.55→0.65 误答率由 0.167 降到 0.100）。

**建议**：加 `core/config.py` 统一读 `config.yaml`，`run_pi_offline.py` 只传路径；
或者至少把 `qa_score_threshold` 改成 `0.65` 与 config 对齐。

## F4（中）被打断时正在播的那半句丢失

`_on_sentence_done`（L102）只在**整句播完**时回调；`_trigger_barge_in`（L278）提交历史时，
`_spoken_sentences` 里没有当前这句。用户明明听到半句，历史里却当没说过。

**建议**：`Player` 增加 `current_sentence_progress()`（已播时长/总时长），
打断时按字数比例截断当前句写入历史，标记为 `（说到一半被打断）`。
这一条对"接话自然度"影响很大，建议排在第 4 周 AEC 调优一起做。

## F5（低）`wait_idle` 超时仍按播完提交

L256 `self.player.wait_idle(timeout=30.0)` 之后没有检查是否真的 idle。长回答（>30 s 播放）会被记成
"完整播完"。建议 `wait_idle` 返回 bool，`False` 时按 `interrupted=True` 提交。

## F6（提示）`qa_score_threshold` 的语义已变

我的 `feat/qa` 把 `QA.answer()` 的第二个返回值从"用 `raw/(raw+3)` 凑出来的归一化分"
改成了 **Platt 标定后的可答概率**。engine 侧的用法（阈值比较）不变，但含义变了：
现在 0.65 才真正跨 backend 可比。建议在 L63 的默认值旁边补一行注释，说明它是"标定概率"。

---

## 做得对的地方（也记一下，避免只挑刺）

1. **预滚缓冲的用法正确**：L281-284 `asr.reset()` 后把 ring 里最近 0.8 s 补喂回去，
   确实解决"打断时用户第一个字被吃掉"，这是整个项目最亮的技术点之一；
2. **`history_snapshot = list(self.history[:-1])`**（L147）避免了把当前这句用户话重复喂给模型，
   是个容易漏但做对了的细节；
3. **播放回调 + `_history_committed` 双保险**（L98、L114-135），正常路径不会漏提交；
4. **B0/B2/B3/B4 用同一套引擎 + 两个布尔开关**（L58-59）实现，消融实验的控制变量做得干净。

---

## 给成员的优先级建议

| 顺序 | 事项 | 理由 |
| :-- | :-- | :-- |
| 1 | F1 + F2（并发，约 20 行） | 不修的话"连续打断"一定出 bug，而这正是答辩要演示的场景 |
| 2 | F3（读 config，约 15 行） | 答辩时"参数在哪、为什么这么设"会被追问 |
| 3 | F4（半句截断） | 影响接话自然度，可与第 4 周调优合并 |
| 4 | F5/F6 | 顺手改 |
