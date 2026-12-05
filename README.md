# 面向树莓派 4 的轻量全双工语音交互系统（`voice_assistant`）

100% 离线运行于 **Raspberry Pi 4B** 的全双工流式可打断中文语音交互系统（《语音与语言理解综合实践》课程项目）。

## 核心特性
- **全链路流式并行**：`Silero VAD` → `sherpa-onnx` 流式中文 ASR → 意图路由（本地 `BM25 QA` / 本地 `Qwen2.5-0.5B` 流式对话）→ 首块逗号切分 → `sherpa-onnx` VITS `aishell3` 快速分句合成 → 低延迟播放队列。
- **低成本实时打断**：播放期间仅运行 1 线程 Silero VAD（实测占单核 4.2%），连续触发后毫秒级停播并取消对话/合成，通过 0.8s 预滚环形缓冲保住用户插话开头的字。
- **打断感知对话历史**：被打断时仅将已实际播出的句子写入历史并标记 `【被用户打断】`。
- **零硬件并行开发**：内置全套 Mock 模拟件与统一 JSONL 事件日志评测脚本，5 位组员可在各自电脑上并行开发。

## 目录结构与 5 人分工

| 目录 | 负责人 | 职责与交付 |
| :--- | :--- | :--- |
| `asr/` | 成员 1 | `core.interfaces.VAD` / `ASR`（WeNet 基线 + `sherpa-onnx` 流式识别 + 麦克风输入） |
| `tts/` | 成员 2 | `core.interfaces.TTS` / `Player`（Tacotron2 基线 + `sherpa-onnx` VITS/Matcha 分句流式合成 + 播放队列） |
| `dialogue/` | 成员 3 | `core.interfaces.Dialogue`（Seq2Seq 基线 + 本地 `Qwen2.5` 流式输出 + `cancel()`） |
| `qa/` | 成员 4 | `core.interfaces.QA` / `Router`（TF-IDF → BM25+向量检索、意图路由、语音唤醒） |
| `core/` & `eval/` | 成员 5（+ 成员 4 互审） | 状态机 `engine.py`、预滚缓冲 `audio_ring.py`、分句器 `sentence_splitter.py`、事件日志 `logger.py`、延迟分析 `eval/analyze_logs.py` |
| `mocks/` | 公共 | 全套零硬件模拟件，支持电脑本地验证 B0–B4 |
| `scripts/` | 公共 | 树莓派 64 位轻量容器环境搭建脚本（`setup_arm64_env.sh`）及各模块基准测速脚本 |

## 树莓派 4B（`pi64`）实测数据速览

| 模块 | 方案 | 实测速度 / RTF |
| :--- | :--- | :--- |
| 前端打断检测 | Silero VAD（1 线程） | 1.34 ms/帧，**RTF = 0.042** |
| 语音识别 | WeNet Conformer PKD（`attention beam=10` 基线） | 1.80 s / 4.28 s，**RTF = 0.420** |
| 语音识别 | WeNet Conformer PKD（`ctc_greedy_search`） | 0.71 s / 4.28 s，**RTF = 0.165** |
| 语音识别（流式升级） | `sherpa-onnx` Zipformer-zh-14M int8（2 线程） | 0.60 s / 4.28 s，**RTF = 0.141** |
| 语音合成 | Tacotron2 + `torchaudio` FFT Griffin-Lim | 9.38 s / 3.61 s，**RTF = 2.598** |
| 语音合成（流式升级） | `sherpa-onnx` VITS `aishell3`（4 线程） | 0.76 s / 3.35 s，**RTF = 0.227**（短首块 **0.38 s**） |
| 本地对话（纯离线） | `llama.cpp` + `Qwen2.5-0.5B-Instruct` Q4_K_M | **8.7 tok/s（~15 字/秒）**，常驻内存 **594 MB** |
| 端到端离线实测 | 全 5 模型同时常驻（含真实中途插话打断） | 问答首包 **0.88 s**，对话首包 **2.98 s**，打断停播 **0.45 ms** |

## 快速开始

### 1. 在自己电脑上运行 Mock 模拟链（对比 B0 串行 vs B4 流式可打断）
```bash
pip install numpy
python run_mock_demo.py
```

### 2. 在树莓派 4B（`pi64`）上运行纯离线真实全链路
```bash
# 无麦克风/音箱离线真实全链路 + 中途插话打断测试
pi64 python3 -u run_pi_offline.py --mode demo_bargein

# 插上 USB 麦克风/ReSpeaker 与音箱后实时语音交互
pi64 python3 -u run_pi_offline.py --mode live
```

运行入口默认读取仓库根目录的 `config.yaml`，也可以用 `--config` 指定文件。入口使用 `PyYAML`
读取插话检测、分句、QA 直接回答阈值及日志目录等参数。意图路由的开发集参数位于
`qa/data/router_params.json`。单人模式用 BM25，多人模式（`--config config.multi.yaml`）用 BGE。两种模式都直接播报通过检索阈值的 FAQ 答案。
仓库自带的两份配置均使用 `pi64` 内的 `/opt/venv/bin/llama-server`，加载 Qwen2.5-0.5B 后预热系统提示词。默认用 3 个推理线程、512 个上下文 token、最多生成 48 个 token。已有 `llama-cpp-python` 环境也可将 `dialogue.backend` 设为 `llama_cpp`。
实时模式优先用 Matcha-Baker 女声，缺少该模型时使用 VITS；两种合成都用 2 个线程。
表中的树莓派延迟是既有实验记录，首次出声相关打点计至音频入队。

### 3. 团队 Git 分支协作规范
- `main` 分支保持可运行，不要直接强推；
- 每位同学从 `main` 切出个人分支开发（如 `feat/asr`、`feat/tts`、`feat/dialogue`、`feat/qa`、`feat/core`），自测通过后提 PR 合并；
- 模型权重（`.onnx` / `.pt` / `.gguf`）与运行日志（`logs/`、`outputs/`）已在 `.gitignore` 中忽略，请勿提交大文件。
