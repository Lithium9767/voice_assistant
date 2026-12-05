# 成员 3 多轮对话

课程 Seq2Seq 用于 B0 基线，本地 Qwen 提供轻量和质量两档多轮对话。两套后端都接受对话历史和本轮识别文本，逐块交给 `VoiceAssistantEngine`，并提供 `cancel()` 供用户插话时调用。

## 成员 3 交接材料

- 汇报和统稿材料见[两页首次汇报 PPT](reports/成员3-多轮对话-首次汇报.pptx)、[个人报告](reports/个人实践报告_成员3离线对话_桌面复测版.docx)和[小组报告章节](reports/小组报告插入章节_成员3离线对话_桌面复测版.docx)。
- 三次桌面对照分别记录了[初始 0.5B 与增强版](reports/repeated_baseline/原版与现版多轮复核.txt)、[同一 4B 的多轮记忆改进](reports/round_generalization_1127/eval/成员3-4B本轮同模型对照.txt)和[已核实短答的文字准备耗时](reports/evidence_round_1127/成员3-4B本轮改进与验收.txt)。[D1 的九段录音](reports/d1_m1_audio/D1九段录音-4B对话实测.txt)另行记录。
- 成员 5 从单独交付的 `D3-Seq2Seq-compact.zip` 取出 `models/seq2seq/4000_checkpoint.tar` 和 `models/seq2seq/voc.json`，配合本分支的代码和[十组打断用例](interruption_cases.json)上板复测。[D3 校验值](reports/d3_compact/verification.json)包含权重、词典和完整压缩包的 SHA-256。

## 在本机体验多轮对话

对上游已经给出参考答案的请求，`stream_grounded` 可以直接返回含时间、数量或编号的可朗读短句。用同一份 4B 权重对 24 条独立参考各测两轮，10 条新增直接返回的参考从 3.34 秒降至 0.05 毫秒（本机完整文本就绪的中位耗时）。两版各 48 次均保留参考中的事实和否定条件。自由问答和整机出声耗时另行评估。

**电脑演示优先用 4B 原生 CPU 档**。模型文件在 `models/llm/Qwen3.5-4B-Q4_K_M.gguf`、CPU 推理程序在下文所列目录时，双击 [start_chat_4b_native.cmd](start_chat_4b_native.cmd)。本轮独立新题上，它最能保住用户改口后的事实。权重为 2.74 GB。[4B 权重和校验值](local_4b_setup.md)

原生后端按上下文余量保留较早的完整对话轮次。与原先只取最近六条消息的同一 4B 配置相比，4–9 轮对话的 12 个新场景从 0 个通过提高到 10 个，16 段 CrossWOZ 对话中只报正确值的答复从 7 条增加到 14 条。另测的 24 个常规场景两版都通过 14 个。电脑上长对话首段文字的中位耗时从 2.12 秒增加到 4.06 秒。流式清理也保留了 `MX_08`、`3~7` 等标识和区间。板端延迟仍需实测。

使用 2B 独立包时，也可以把 4B 的 GGUF 放在解压后的 `models/llm/`，在该目录的上两级（包根目录）运行 `.\启动对话.cmd --model "models\llm\Qwen3.5-4B-Q4_K_M.gguf"`。本机 4B 回忆测试中，单个服务进程的峰值工作集约 4.90 GiB。

**2B 增强档**使用 Qwen3.5-2B Q4_K_M 和本机 CPU。Windows 独立包解压后双击 `启动对话.cmd`。在已有仓库里，把 GGUF 放在 `models/llm/`，将 b12651 的 Windows x64 CPU 归档解压到 `outputs/llama-b12651-cpu/`，再双击 [start_chat_2b.cmd](start_chat_2b.cmd)。两种入口都支持多轮、Ctrl+C 打断和 `/new` 清除对话。[固定修订的模型文件](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf) · [Windows CPU 推理程序](https://github.com/ggml-org/llama.cpp/releases/download/b12651/llama-b12651-bin-win-cpu-x64.zip)

树莓派上的文字试跑需要 64 位系统、项目的 Python 和 NumPy、上述 GGUF，以及本机 ARM64 版 `llama-server`。在仓库根目录运行下面的命令，把可执行文件路径替换为本机位置。权重占 1,280,835,840 字节，SHA-256 为 `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`。服务只监听回环地址，默认 4 个 CPU 线程、2048 token 上下文，使用该模型原生聊天模板。[上游 CPU 构建说明](https://github.com/ggml-org/llama.cpp/blob/b12651/docs/build.md#cpu-build)

```bash
python3 -m dialogue.chat --native-server /path/to/llama-server --model models/llm/Qwen3.5-2B-Q4_K_M.gguf
```

Python 调用方通过 `with open_native_dialogue(model_path, executable=server_path) as model` 管理本地服务，该函数位于 `dialogue.native_dialogue`。对象提供 `stream(history, text)`、`stream_grounded(history, text, reference)` 和 `cancel()`。板端命令启动成员 3 的文字对话。板上首次响应、内存余量和同时运行音频模块时的体验需要实机测量。

Windows 双击本目录的 `start_chat.cmd`。质量档使用 Qwen2.5-1.5B-Instruct Q4_K_M，轻量档使用 Qwen2.5-0.5B-Instruct Q4_K_M。两款权重都放在项目的 `models/llm/` 下。Windows 独立演示包带有运行环境和两款权重，解压到空目录后使用包内启动文件即可。仓库源码也可用以下命令运行。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m dialogue.chat
.\.venv\Scripts\python.exe -X utf8 -m dialogue.chat --profile light
.\.venv\Scripts\python.exe -X utf8 -m dialogue.chat --question "把二十二张券平均分给四个人，每人分几张？"
.\.venv\Scripts\python.exe -X utf8 -m dialogue.chat --question "几点集合？" --reference "集合时间为周四下午三点，地点在北门。"
```

逐轮输入中文即可连续对话，回复过程中按 Ctrl+C 会中断输出。文本演示只记录已在终端显示的部分。`/new` 清空当前历史，`/quit` 退出。两档均使用 Python 3.11、NumPy、`llama-cpp-python==0.3.19`、四个 CPU 线程、上下文 1024、最多 80 个输出 token 和温度 0。质量档的重复惩罚为 1.02，轻量档采用短提示和 1.18。小组总入口另有显式参数。

本机还可运行 `outputs/dialogue/optimization/启动本机2B质量实验.cmd`。它使用 Qwen3.5-2B 和单独的 Windows CPU 运行环境。1.5B 适合日常演示；2B 适合手头有较长指令、愿意多等一会儿时作对照。两者在不同题组上的相对表现有变化。

Windows 上可选用 4B 做文字对话。双击 `dialogue/start_chat_4b.cmd`，输入 `/new` 清空当前历史，输入 `/quit` 退出。权重占 2.74 GB。安装及复现方法见[本机 4B 说明](local_4b_setup.md)。

## 本轮改进

### 独立的 32 对文字对话

固定代码和候选后，用 32 个未参与开发的场景各测两次，每次只改一处事实或要求。两个变体都答对才算一个完整场景。仓库首版和上一交付版统一使用 1.5B 权重和温度 0。新档使用本机原生 CPU 推理，另记录了两位不参与开发的匿名 AI 评审按语义独立打分的结果。

| 版本 | 符合全部词项的单条 | 两个变体都符合词项 | 语义满分单条 | 两个变体都获语义满分 |
| --- | ---: | ---: | ---: | ---: |
| 仓库首版 1.5B | 35/64 | 10/32 | 19/64 | 3/32 |
| 上一交付版 1.5B | 29/64 | 9/32 | 16/64 | 2/32 |
| 增强档 2B | 37/64 | 14/32 | 17/64 | 4/32 |
| 桌面原生 4B | 54/64 | 23/32 | 41/64 | 15/32 |

相对上一交付版，2B 的完整场景新增 9 对、失去 4 对，4B 新增 17 对、失去 3 对。2B 的词项增幅大于语义增幅，仍会在用户已说清时追问。另把同一份 1.5B 放入新入口，得到 27/64 条、7/32 对。同一提示和原生后端下换用 2B 才看到上述增益。之前用于开发的围巾例与这 64 条分开统计。所有分数均来自文字对话，未测板端音频链路。

从 CrossWOZ 另取 32 段中文众包对话，追问用户在前几轮给出的一个值。按“只报正确值／回答包含正确值”，首版分别为 10/32、21/32，交付版为 14/32、17/32，2B 为 9/32、17/32。对已冻结的 4B 追加同题测量为 18/32、23/32。2B 在只给正确值的要求上有明显损失。这 32 段与之前的记忆题没有重复的对话编号或目标值，结尾的追问由本项目构造。[CrossWOZ 来源](https://aclanthology.org/2020.tacl-1.19/)

- 对于含义唯一的算式、平分问题和部分可从用户原话推得的每周时长，使用有理数计算；复述数字、版本号、通知中的数字等仍进入对话模型。对明确逐字替换的要求，只有在可恢复的草稿中唯一命中旧词才直接替换。对于明确改动完整日期和时刻、要求沿用地点的约见，只有用户历史给出唯一可恢复地点时才直接确认。
- 普通对话保留已播内容和最新要求。用户明确要求只改时间且其他不变时，将其在前文给出的数量、标识提示给模型。输出层过滤思考标记、表情和 Markdown，最多交出两句。推理流和可直接确定的答复共享取消机制。
- 当前话语中明确提供要念的原文时，可保留否定、标点和编号里的零。有足够数据的库存扣减、整盒分装、余额与单位速度可以直接计算。从历史补充数量时只采用用户提供的前提。无法确定操作或单位的请求回到常规对话。
- `LocalLlamaDialogue.stream_grounded(history, question, reference)` 接受调用方已经给出的标准答案。可以直接朗读的短中文句子立即返回；带编号、引用、多行或复杂条件的材料由模型提出口语改写，再校验日期、否定、数字及其他内容。校验失败时朗读参考原文的口语版本。两条路径都接受取消。

固定留出集在候选版本确定前已经封存。用同一模型路径、四个 CPU 线程运行下列命令可以复测内容、参考答案与取消行为。内容评测使用每题事先写好的可观察条件，全部通过才记严格通过；它与人工连贯性评分分别记录。

```powershell
python -m dialogue.eval_quality --model models/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf --output outputs/dialogue/optimization/my_holdout.csv
python -m dialogue.bench_grounded --model models/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf --output outputs/dialogue/optimization/my_grounded.csv
python -m dialogue.bench_cancel --model models/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf --repeats 10 --output outputs/dialogue/optimization/my_cancel.csv
python -m unittest discover -s dialogue -t .
```

## 在树莓派上复测

将 `D3-Seq2Seq.zip` 解压到一个空目录。在 `pi64` 的 Python 3.11 环境中进入该目录，准备 `torch==2.5.1`、`numpy==1.26.4` 和 `jieba==0.42.1`。包里自带基线测试所用的代码、十组用例、权重和词典。若使用小组仓库，可将包内的 `models/seq2seq/` 放在仓库的相同位置，并使用成员 3 分支的代码。

同样的命令也可使用 `outputs/dialogue/optimization/D3-Seq2Seq-compact.zip`。精简版将编码器和解码器共享的词嵌入只保存一次，权重文件从 115,439,737 缩至 91,732,479 字节。30 个张量逐字节相同，词典相同，63 个输入的贪心和束宽 3 两种解码合计 126 对逐块输出一致。原始 D3 包可用于复核。

```bash
sha256sum -c SHA256SUMS
python -m dialogue.bench_dialogue --backend seq2seq --model models/seq2seq/4000_checkpoint.tar --voc models/seq2seq/voc.json --threads 4 --beam-width 1 --output outputs/dialogue/pi_greedy.csv
python -m dialogue.bench_dialogue --backend seq2seq --model models/seq2seq/4000_checkpoint.tar --voc models/seq2seq/voc.json --threads 4 --beam-width 3 --output outputs/dialogue/pi_beam3.csv
```

在小组仓库的 `pi64` 环境中使用已有的 `llama-cpp-python` 和 Qwen 模型复测同一组问题。`--threads 4` 控制推理线程数，`--temperature 0` 做确定性解码。依次单独运行三次命令，以免不同后端争抢 CPU。

```bash
python -m dialogue.bench_dialogue --backend qwen --profile light --model ~/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf --threads 4 --temperature 0 --output outputs/dialogue/pi_qwen.csv
```

脚本在载入模型后用“你好”预热一次，再对每条用例测一次。`ttft_ms` 计到首个非空文本块，`first_tts_text_ms` 计到仓库分句器首次能交出文本，`total_ms` 计到最后一个文本块生成完毕。回复为空时，两项首块耗时留空。实际出声时间要在运行音频链路时测量。`format_pass` 检查一到两句、Markdown 和打断标记，语义连贯性由评阅者另行判断。

## 接入基线引擎

在小组仓库中，从负责初始化模块的代码构造 `Seq2SeqDialogue`，作为 `VoiceAssistantEngine` 的 `dialogue` 参数。B0 使用 `streaming=False, barge_in=False`。下面的代码也可单独验证本机词典与权重是否匹配。

```python
from dialogue.seq2seq import Seq2SeqDialogue

model = Seq2SeqDialogue("models/seq2seq/4000_checkpoint.tar", "models/seq2seq/voc.json")
print("".join(model.stream([], "早上好")))
```

课程青云语料由单轮问答组成，Seq2Seq 只读取本轮话语，最长取前 9 个词。默认贪心解码，每步产出一个词。选择 `beam_width=3` 后搜索三条候选路径，对已生成过的词施加 1.18 的重复惩罚，选定整句后输出。需要记住地点、更正时间或切换话题时，使用 `dialogue.local_llm.LocalLlamaDialogue` 读取历史。

## 在训练机复现

在仓库根目录运行以下命令。`--course-zip` 指向老师提供的 `chatbot.zip`，`--output` 使用新的目录。默认固定随机种子 3024。用支持 CUDA 的 PyTorch 训练，交付权重以 CPU 张量保存。模型在 CPU 上也可训练，将 `--device` 改为 `cpu` 即可。

```bash
python -m dialogue.train_seq2seq --course-zip /path/to/chatbot.zip --output outputs/dialogue/retrain --device cuda
```

训练与推理均用 jieba。从 `chatbot/corpus/raw_data/qingyun.csv` 读取原始问答，双方分词后各保留 1–9 词，移除含低频词（出现少于 3 次）的样本。词典为 PAD、SOS、EOS、UNK 分配独立索引。编码器为双向双层 GRU，解码器为双层 GRU，隐藏维度 500，使用 Luong 点积注意力。每批随机采样 100 对，使用完整教师强制和 Adam，编码器和解码器学习率分别为 0.0001 和 0.0005，共更新 4,000 步。训练日志中的 NLL 是训练词元的负对数似然。

`4000_checkpoint.tar` 与 `voc.json` 用于交付。`resume_checkpoint.tar` 额外包含优化器和随机数状态，在训练中断后可传给 `--resume`。在已完成的 4,000 步基础上继续训练时，需要指定更大的 `--steps` 和新输出目录。

## 匿名比较回答

```bash
python -m dialogue.prepare_review --greedy outputs/dialogue/pi_greedy.csv --beam outputs/dialogue/pi_beam3.csv --output-dir outputs/dialogue/pi_review
```

将 `blind_review.csv` 单独给评分人。每题独立给 A、B 两条回答打分，0 分表示答非所问或违背条件，1 分表示方向相关但遗漏关键信息，2 分表示自然连贯且满足本轮要求。写下一句理由，完成后用 `decoder_key.csv` 对回解码方法。两种方法可以同分。十题都是事先编写的情景题，结果仅反映这组用例。

## 实测记录

### 资料缺失与多条件选择

当前质量档继续使用原来的 1.5B 离线权重。用户说明某项资料未测、未记或尚未确认时，对话模块从用户的记录中提取要补充的字段。用户给出完整的候选表时，模块可以逐项检查条件，处理排除、并列和无解；表格无法确定的事实会交由对话模型处理。明确换话题后，新请求仍引用前文时会保留所需的历史。

例如先输入“候选：春型只配圆片、夏型只配长片。”，再输入“我拿到的是长片，现在只说型号。”，预期答“夏型”。输入“我没记录取样时的压力。先问我还缺什么。”，预期追问采样压力。两轮优化的源码快照、逐题回复和评分在 `outputs/dialogue/optimization/next_release_audit/`。

第一轮在用于开发的 24 道旧题上从 14 题提高到 22 题，第一次使用另外 30 道新题时，旧版和第一轮均严格通过 6 题。第二轮用这批题定位错误后，同题回放为 27/30，其中澄清 8/10、条件选择 9/10、普通对照 10/10。独立确认单独保存，重放数据不计入它的分母。

### 封存后只改一个条件的多轮测试

每个场景有两种版本，区别为一条用户证据、一个条件或一次改口。例如在用户补足资料后，助手应从询问缺失信息转为直接回答。先冻结推理代码，再用相同的 12 对场景评测全部配置。完全符合预定词项的回答和同一场景两种回答都合格的对数分别统计。

| 测试项目 | 上版 1.5B | 本版 1.5B | 本版 4B |
| --- | ---: | ---: | ---: |
| 单条通过 | 15/24 | 16/24 | 16/24 |
| 场景两种回答都通过 | 5/12 | 5/12 | 6/12 |
| 其中资料缺失或补齐 | 1/4 | 1/4 | 0/4 |
| 其中多条件筛选 | 1/4 | 1/4 | 3/4 |
| 其中改口、算术、照读与查事实 | 3/4 | 3/4 | 3/4 |

1.5B 在另外两批已经用于开发的题上回放为 27/30 和 9/12。独立成对题上，1.5B 两种版本双侧通过的场景相同；4B 相对本版 1.5B 新增两对通过，同时丢失一对。少数题的正则会漏掉同义回答，材料中另存独立 AI 匿名语义复核，真人栏留空。读数限于桌面文本输入输出。对没有依据的请求，两个模型仍会猜测，实际播报前仍需检查资料是否充分。

本版在本机用 1.5B 重测，暂停读取和并发读取各 10 次，取消后旧文本继续输出 0 次，新轮恢复 20/20。12 次给定参考答案转述全部保留原有内容。Windows 离线包在空目录解压后，两档均已通过实际模型生成和公共启动入口检查。

在同一已预热的模型实例上，12 条给定参考各运行两轮，逐题交替新旧顺序。5 条短中文参考可直接播报，完整文本就绪中位耗时从 818.08 毫秒降至 0.05 毫秒。另 7 条继续生成并校验，中位分别为 838.32 和 954.34 毫秒。两版各 24 次运行均保留参考内容。这里测到文本交出为止，实际出声还要经过合成和播放。另用 4 道普通多轮问题交错跑 72 次，本机默认的 32 个提示处理线程较 4 和 8 线程都快，解码始终使用 4 线程。

### 后续盲测与发布验收

在 24 条预先封存的多轮题上，每题同时满足全部内容条件才计通过。初版 1.5B 为 11/24，加入指代、打断和已知事实处理后的 1.5B 为 12/24。对比逐题有 3 题转好、2 题退步。探索用 2B 为 16/24。另一次 32 题的诊断回放中，1.5B 和 2B 都是 25/32。两组题的历史、用途和模型运行环境见评测 CSV 与摘要。

| 发布验收项目 | 条件和实测结果 |
| --- | --- |
| 首次 20 条专项题 | 首版新增规则通过 11/20；其中 16 个有确定答案的请求，1.5B 完整系统答对 11 个。根据失分修复后复测，原 20 题全部通过，16 个可答题的实际回复也全部通过。 |
| 另行封存的 12 条新题 | 确定性规则满足 9/12 条预期；四条信息不足或不适用的请求均交回一般对话。独立核对其余八题的实际回复，数量题 4/4，逐字朗读 3/4。一次朗读保留了灰色和银色的限制，但改写了原句。 |
| 生成中打断 | 1.5B 在 10 次暂停读取和 10 次并发读取场景中，取消后旧回复继续输出 0 次，新轮得到文本 20/20。 |
| 给定标准答案 | 12 组含编号、日期、否定条件等的原始答案，校验后的播报文字均保留了给定内容。 |

24 题确认阶段，1.5B 在本机首个文本块和首段可合成文本的中位耗时分别为 444 ms、753 ms；2B 分别为 529 ms、807 ms。真人评分表留在评测材料中，填写后才能汇报听感和主观连贯性。更新版在树莓派的实际出声与停播时间仍待现场测量。

### 0.5B 打断对话复测

延期通知保留未定日期，改截止时间时沿用其余提交条件，重选候选时从已播出的内容中找回原选项。独立新问题可以省略旧话题，仍涉及前文的请求保留历史。

使用同一份 Qwen2.5-0.5B-Instruct Q4_K_M、同一组题和 CPU 4 个生成线程及 4 个提示处理线程，对比提交 `10de54a`。课程 10 道打断题正序和倒序各测一次，每轮均从 5/10 提高到 8/10，直接回答由 4 道增加到 7 道。另三组共 60 道独立题在前后两版的答全数相同。这里的延迟和内容评价来自桌面文本对照。树莓派上的首段文字、出声和停播耗时各自测量。

### 阶段二板端验收

在树莓派的 `pi64` 环境中进入仓库根目录。准备 ARM64 `llama-server` 和三份 Q4_K_M 权重。权重文件名、来源和 SHA-256 见 [模型清单](phase2_models.json)。将两个路径换成板上的实际位置，先跑一道题。

```bash
python3 -m dialogue.phase2_board --server ~/llama.cpp/build/bin/llama-server --models ~/models/llm --out results/pi4b-smoke --rounds 1 --case-id interrupt_08
```

单题通过后用新的输出目录运行完整对照。每款模型使用相同十题，各测两轮冷前缀和热前缀，依次启动模型。

```bash
python3 -m dialogue.phase2_board --server ~/llama.cpp/build/bin/llama-server --models ~/models/llm --out results/pi4b
```

脚本关闭思考，记录首字时间、首段可送合成的时间、服务器内存和命中的缓存 token 数。文字对照直接调用模型。首段实际出声还需录音测量。

运行完成后保留三份模型 JSONL。`report.md` 汇总延迟和内存。`review.jsonl` 中的 `semantic_pass` 按各题的 `human_check` 逐条填写，再汇总答全率。

```bash
python3 -m dialogue.phase2_report results/pi4b/qwen*.jsonl --review results/pi4b/review.jsonl > results/pi4b/scored-report.md
```

半句打断联调时保存同一会话的引擎 JSONL 和实际播放录音，或可核对到文字的播放器对齐数据。确认旧轮实际播出的前缀、历史截断内容和新轮回复，再评分接话自然度。联调版本需要能回传播放进度的播放器。查看示例和验收命令。

```bash
python3 -m dialogue.phase2_half_interrupt examples
python3 -m dialogue.phase2_half_interrupt audit observations.jsonl --engine-log session.jsonl
```

`observations.jsonl` 中将实测行标为 `source=board`，填入旧轮 `turn_id`、计划播报的 `planned_text` 和实际播出的 `played_prefix`。录音核对使用 `prefix_source=recording_review`，播放器对齐使用 `player_alignment`。同时填写 `case_id`、`next_prompt`、`required` 和 `forbidden`，可人工填写布尔值 `naturalness`。

### 初版十组情景

在 Windows 笔记本的 i9-13980HX 上，四种配置分别用 4 个 CPU 线程跑了相同的 10 组打断历史。每组耗时取中位数，单位为毫秒，首段指已可交给 TTS 的文本。训练使用 RTX 4080 Laptop 和 PyTorch 2.10.0+cu128。独立解压交接包后，又用小组指定的 PyTorch 2.5.1+cpu 验证了加载、两种解码、取消和下一轮恢复。

| 配置 | 首个文本块 | 首段文本 | 生成完毕 |
| --- | ---: | ---: | ---: |
| Seq2Seq 贪心 | 14.70 | 39.60 | 45.96 |
| Seq2Seq 束搜索，宽度 3 | 21.64 | 21.66 | 21.66 |
| Qwen2.5-0.5B，Q4_K_M | 327.06 | 460.01 | 579.78 |
| Qwen2.5-1.5B，Q4_K_M | 468.75 | 1043.53 | 1135.79 |

Seq2Seq 两种解码在十组打断场景中都有跑题回答。在另一组十个简短闲聊问题上，束搜索改变了三条回复，其中“晚上好”的回复更贴题，但带有语料里的表情标记。短闲聊组未与训练语料去重。这批输出不足以说明束搜索整体更连贯。

Qwen 两款均产出 10 条符合朗读格式的回复。0.5B 把未定的延期日期说成了下周三。1.5B 能接住“还是换成第二个”的要求，答出“小声”，也能从前文得出每周四十分钟，两款都将十二块饼干分给四人答成每人四块。1.5B 的权重约为 1,117 MB，0.5B 约为 491 MB。测速脚本可通过 `--model` 选择已有权重，原树莓派入口默认用 0.5B。

成员 5 可在板上依次复测两种 Seq2Seq 解码和 0.5B，再结合整条音频链路记录首次出声和打断停播时间。成员 4 的 FAQ 与评测集就绪后，还需联调检索结果的口语化表达，核对日期、数字等事实是否保留。
