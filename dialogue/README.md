# 成员 3 多轮对话

课程 Seq2Seq 用于 B0 基线，Qwen2.5-0.5B-Instruct 用于离线多轮对话。两个实现都接受对话历史和本轮识别文本，逐块交给 `VoiceAssistantEngine`，并提供 `cancel()` 供用户插话时调用。

## 在树莓派上复测

将 `D3-Seq2Seq.zip` 解压到一个空目录。在 `pi64` 的 Python 3.11 环境中进入该目录，准备 `torch==2.5.1`、`numpy==1.26.4` 和 `jieba==0.42.1`。包里自带基线测试所用的代码、十组用例、权重和词典。若使用小组仓库，可将包内的 `models/seq2seq/` 放在仓库的相同位置，并使用成员 3 分支的代码。

```bash
sha256sum -c SHA256SUMS
python -m dialogue.bench_dialogue --backend seq2seq --model models/seq2seq/4000_checkpoint.tar --voc models/seq2seq/voc.json --threads 4 --beam-width 1 --output outputs/dialogue/pi_greedy.csv
python -m dialogue.bench_dialogue --backend seq2seq --model models/seq2seq/4000_checkpoint.tar --voc models/seq2seq/voc.json --threads 4 --beam-width 3 --output outputs/dialogue/pi_beam3.csv
```

在小组仓库的 `pi64` 环境中使用已有的 `llama-cpp-python` 和 Qwen 模型复测同一组问题。`--threads 4` 控制推理线程数，`--temperature 0` 做确定性解码。依次单独运行三次命令，以免不同后端争抢 CPU。

```bash
python -m dialogue.bench_dialogue --backend qwen --model ~/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf --threads 4 --temperature 0 --output outputs/dialogue/pi_qwen.csv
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

## 本机实测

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
