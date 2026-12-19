# 面向树莓派 4B 的纯离线全双工语音交互系统（`voice_assistant`）

天津大学《语音与语言理解综合实践》第 21 组课程项目。  
系统 **100% 离线运行于 Raspberry Pi 4 Model B（4 GB RAM，ARM64）**，在真实外放音箱 + ReSpeaker 6-Mic 麦克风阵列环境下实现“边播边听、单/多人双模式全双工打断、校园知识检索与多轮对话、实时纯离线可视化大屏”完整闭环。

---

## 一、核心特性

- **真实外放声学前端**：基于 PipeWire + WebRTC 离线回消模块（`libspa-aec-webrtc`，关闭非线性后处理 `pure_aec`），将采集与回消周期对齐至 **`960 / 960 帧`（48 kHz / 20 ms）**，同一段插话波形相关系数从 `0.136` 恢复至 **`0.992`**；结合 ReSpeaker 6-Mic 阵列实现 GCC-PHAT 声源定位（`28°`）、频域延时求和波束成形（真实房间估计目标/背景比 **`+1.26 dB`**）及 12 颗 LED 单灯实时指向。
- **双模式全双工状态机与零重启热切**：
  - **单人模式（`single`）**：Silero VAD 连续概率检测 → `40 ms` 平滑压低播报音量至 `30%`（不断流）→ 回捞 `0.3 s` 预滚音频流式识别 → 极速附和语过滤器区分“礼貌附和（恢复 100% 续播）”与“实质插话 / `850 ms` 时长兜底（亚毫秒停播 + 字级进度写回历史）”。
  - **多人模式（`multi`）**：待机与播报期启用 3.3M 流式 KWS 唤醒词门控（`你好小派 / 小派小派`，阈值 `0.25`），词表内引入近音反例 `你好小白`（`boost 1.5`）做竞争抑制，屏蔽旁人交谈并支持播报期唤醒接管。
  - **零重启热切 & 纯离线大屏**：`core/demo_dashboard.py` 基于 Python 标准库提供 `:8765` 实时状态页（SSE 推送），支持点击或快捷键 **`M`** 秒切单人/多人、**`C`** 一键清空历史，无任何外网或第三方前端依赖。
- **全链路端侧加速**：
  - 语音识别：Zipformer-14M（INT8 编码器 + FP32 解码器）+ 27 条领域与天大校园专名热词（`modified_beam_search`），CER 从 `20.5%` 降至 **`13.9%`**；
  - 问答与路由：24 MB 量化 `bge-small-zh` ONNX（兼容极速 BM25）+ Platt 概率标定三分类路由（`81.7% → 92.5%`）+ 422 条 FAQ（316 条标准评测库 + 106 条北洋维基天大校园问答）+ 命中直出播报；
  - 多轮对话：原生 ARM64 `llama-server` 运行 **`Qwen3-0.6B-Q4_K_M`**（3 线程、关思考、slot 前缀 KV Cache 复用），支持上下文自动隔离与规则协同；
  - 语音合成：22.05 kHz **Matcha-Baker + Vocos**（4 线程预热，兼容回退 8 kHz VITS `aishell3`），首逗号分句 + FAQ 语音缓存（`tts/wav_cache.py`）+ `100 ms` 切块与递增 `generation` 令牌防跨轮串音。

---

## 二、目录结构与 5 人分工

| 目录 / 文件 | 负责人 | 核心职责与主要模块 |
| :--- | :--- | :--- |
| `core/`、`eval/`、`scripts/`、`run_pi_offline.py` | **李若凡（组长｜成员 5）** | 系统架构与双模式状态机（`core/engine.py`）、预滚环形缓冲（`audio_ring.py`）、流式分句（`sentence_splitter.py`）、JSONL 日志（`logger.py`）、纯离线实时大屏（`demo_dashboard.py`）；PipeWire 960 帧回消配置（`scripts/aec-headphone-jack.conf`、`voice-assistant-live`）、六麦 DOA 单灯可视化（`scripts/doa_led_ring.py`）与整机实测（`eval/`） |
| `asr/` | **Wilson（成员 1）** | 声学输入与附和判定：WeNet 基线封装（`wenet_asr.py`）、Silero 连续概率 VAD 与热词流式 Zipformer（`sherpa_asr.py`、`hotwords.txt`）、单人模式附和语过滤器（`backchannel.py`）、六麦 GCC-PHAT 与延时求和（`beamforming.py`）及专项评测（`bench_*.py`） |
| `tts/` | **韩涛鸿（成员 2）** | 声学输出与播控：Tacotron2 基线修复与韵律停顿（`tacotron2_tts.py`、`prosody.py`）、VITS / Matcha-Baker 双后端合成与 `SoundDevicePlayer`（`sherpa_tts.py`：`set_gain()` 40 ms 平滑淡变、`current_sentence_progress()` 字级进度）、FAQ 合成缓存与数字口语化（`wav_cache.py`） |
| `dialogue/` | **燕相楠（成员 3）** | 多轮对话与端侧选型：Seq2Seq 基线训练与改进（`seq2seq.py`、`train_seq2seq*.py`、`beam_search.py`）、原生 `llama-server` 后端与前缀 KV Cache（`native_dialogue.py`、`local_llm.py`）、话题隔离与规则分流（`turn_guidance.py`、`context_view.py`、`spoken_output.py`）及三款 Qwen 板端 120 轮对照（`phase2_*.py`） |
| `qa/` | **杨傲翔（成员 4）** | 知识检索、意图路由与唤醒门控：TF-IDF/LSA/BM25/BGE/Hybrid 五路检索（`retrievers.py`）、Platt 概率标定路由（`local_qa.py`）、流式 KWS 与近音反例词表（`kws.py`、`make_keywords.py`）、题库构建与北洋维基爬虫（`qa/data/`） |
| `mocks/`、`tests/` | **公共** | 零硬件模拟件（`mocks/mock_modules.py`、`run_mock_demo.py`）及全链路自动化回归测试（`tests/`、`asr/tests/`、`qa/tests/`、`dialogue/test_*.py`） |
| `docs/` | **公共** | 各阶段设计文档、评测图件（`docs/figures/`）与阶段实测数据快照（`docs/phase2_data/`） |

---

## 三、树莓派 4B 关键实测指标汇总

| 评测维度 | 核心指标（树莓派 4B 真机实测） | 归档证据 |
| :--- | :--- | :--- |
| **外放回声消除** | `1024/480` → `960/960` 周期对齐，波形相关系数 **`0.136 → 0.992`**；60% 外放静默 `max_vad = 0.0017`（零误停） | `eval/results/aec_repair_pi4b.csv`、`live_bargein_60pct_pi4b.md` |
| **六麦空间定向** | 真实房间双扬声器干扰下 GCC-PHAT 锁定 **`28°`**，延时求和目标/背景比提升 **`+1.26 dB`**（`7.93 → 9.19 dB`） | `asr/results/beamforming_real_pi4b_20261204.md` |
| **流式识别 + 热词** | Zipformer-14M（2 线程）+ 领域热词，CER 从 `20.5%` 降至 **`13.9%`**（较 WeNet 基线 `30.5%` 大幅下降） | `asr/results/bench_streaming_compare.csv` |
| **单人附和与打断** | 42 条真人回放：实质插话 **`18/18`**，附和误停 **`20.8% → 8.3%`**；75% 真机外放 20 次插话命中 **`18/20`**（13 语义 + 5 时长），软件停播中位 **`0.24 ms`**，物理停播 P95 **`214.5 ms`** | `docs/phase2_data/single_d6_timeout_scan.csv`、`eval/results/live_bargein_20_pi4b.md` |
| **多人唤醒与门控** | 双唤醒词 + `你好小白` 近音反例：D6 留出正例 **`9/9`**、负例 **`0/9`**；10 分钟连续背景人声 **`0 次误唤醒`（0.00 FA/h）**，播报期唤醒停播 **`0.56 ms`** | `docs/phase2_data/kws_d6.json`、`eval/results/kws_false_alarm_pi4b.md` |
| **检索与路由** | 24 MB `bge-small-zh` ONNX（P95 **`43 ms`**），316 条冻结集 Top-1 **`80.0%`**、超纲误答 **`3.3%`**；Platt 标定路由 **`92.5%`**；取消润色后 FAQ 首声 **`10.16 s → 2.80 s`** | `qa/results/bench_qa.csv`、`qa/results/bench_router.csv` |
| **端侧多轮对话** | `Qwen3-0.6B-Q4` 热前缀首段 **`17.62 s → 5.32 s`**（`-70%`），峰值内存 `879 MiB`，120 轮人工盲评 **`7/10`**（三款最高）；规则协同 **`9/10`** | `dialogue/results/pi4b-20261202-200538/report_manual.md` |
| **语音合成与播控** | VITS 16 句中位 RTF **`0.222`**（短首块 `0.362 s`）；实机采用 22.05 kHz Matcha-Baker（4 线程预热）+ `40 ms` 平滑增益淡变 + 字级进度回写 | `tts/results/tts_vits_pi4b.csv`、`tts/sherpa_tts.py` |

---

## 四、快速运行与测试

### 1. 本机电脑零硬件运行（Mock 对比 & 纯离线大屏预览）
```bash
cd voice_assistant
# 运行 B0（串行基线）vs B4（流式可打断）模拟对比
python run_mock_demo.py

# 启动纯离线实时大屏预览（浏览器打开 http://127.0.0.1:8765/，按 M 键热切模式）
python run_mock_demo.py --dashboard
```

### 2. 树莓派 4B（`pi64`）真机运行
```bash
# 终端 1：启动回消对齐 + 全双工语音主程序 + 纯离线实时大屏（:8765）
sh ~/voice_assistant/scripts/voice-assistant-live

# 终端 2（可选）：启动 ReSpeaker 六麦单灯声源跟随
taskset -c 1,2,3 nice -n 10 python3 ~/voice_assistant/scripts/doa_led_ring.py --window-ms 250

# 无麦/音箱离线真实全链路打断回放
pi64 python3 -u run_pi_offline.py --mode demo_bargein
```
> 默认配置为 `config.yaml`（单人模式 + BM25 + 预加载 KWS 支持热切）；可使用 `--config config.multi.yaml` 以多人模式 + BGE 语义检索启动。

### 3. 运行自动化测试
```bash
cd voice_assistant
# 核心引擎、大屏、声学输入与问答路由测试（无需 GPU / 大模型权重）
python -m pytest tests asr/tests qa/tests -q

# 完整测试（含 dialogue 模块，需安装 jieba 与 llama-cpp-python）
python -m pytest -q
```

### 4. 模型与大文件说明
模型权重（`.onnx` / `.gguf` / `.pt` / `.tar`）与临时运行日志（`logs/`、`outputs/`）已在 `.gitignore` 中排除；FAQ 题库源文件位于 `qa/data/src/`，预计算 BGE 向量 `qa/data/faq_emb.npy` 可通过 `python qa/data/build_emb.py` 离线重建。
