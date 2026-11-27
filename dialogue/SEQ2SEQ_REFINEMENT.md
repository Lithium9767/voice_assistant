# Seq2Seq 单轮对话优化实验

课程原版 D3 保留。本实验另训两个同配置模型：一个从课程原始采样池训练，一个从清理后的池训练。两个模型使用相同训练集词典、随机种子、批大小、学习率、神经网络和 4,000 步训练预算。清理规则跳过旧表情与网页标记、风险词句、非口语片段和长串重复。语义相关性另外留给人工盲评。

## 训练与验证

取课程 `chatbot.zip` 中的青云原始问答。问句和回复经过 NFKC、大小写与标点归一后先去重。用归一化问句做 SHA-256 分组切分，约 90% 训练、5% 验证、5% 测试，同一问句的多种回复不会跨集合。词典只从训练集合建。词频、句长限制和编码方法承袭 D3。两个实验只用同一组词典内、通过规则的参考回复做验证和测试。测试 NLL 是教师强制下的参考词分布诊断，含 EOS，在固定词表下可比较。它不能代替对自由生成回复的评估；近义或改写问句仍可能跨课程语料集合。

训练后在已冻结的 60 条新短句上比较原版 D3、两组第 4,000 步模型、验证集选出的清理模型，以及给 D3 或清理模型加播报检查的版本。冻结文件为 `seq2seq_optimization_prompts.json`。分别用原句和前九个 jieba 词截断后的文本对完整课程问句、回复查重。在去除标点、大小写和宽度差异后，排除完全相同或 `SequenceMatcher` 字符相似度达到 0.88 的样本。所有样本仍保留在原始 CSV。字符匹配可以减少表面重合，不能排除语义相似。

两组模型均在第 4,000 步达到各自最低验证损失。清理后训练池由 49,630 对降至 48,159 对，词表同为 10,948 项。相同的 2,488 对课程留出样本上，原始池模型的 token NLL 为 1.3809，清理池为 1.3756；逐 token 首选准确率分别为 76.75% 和 76.85%。单种子差异很小。训练集词表更小且候选权重只存一份共享词嵌入，文件约 88.10 MB，原 D3 为 115.44 MB。

## 独立短句结果

审查了完整青云原始材料中的 133,312 条不同归一文本，主统计排除 1 条有重合的样本，留下 59 条，其中 2 条输入发生分词截断。延迟来自 Intel Core i9-13980HX Windows 笔记本、PyTorch 2.5.1+cpu、单线程的本地文本推理，不含语音识别、合成或播放。

| 模型 | 首块中位数（ms） | 完成中位数（ms） | 有限规则命中 |
| --- | ---: | ---: | ---: |
| 原 D3 | 8.67 | 22.01 | 0/59 |
| D3 加播报检查 | 24.09 | 24.09 | 0/59 |
| 原始池重训 | 8.20 | 19.79 | 0/59 |
| 清理池重训 | 8.55 | 22.32 | 0/59 |
| 清理池重训加播报检查 | 22.04 | 22.04 | 0/59 |

播报检查没有在这批样本中触发。清理模型有些回答更直接，例如对“你在听我说话吗”回答“说吧”。它也会退步，例如对“要不要带件外套”接出歌词，对日常陈述冒出含混俚语。零规则命中并不代表这些回复都合适。尚无独立人工盲评，不替换原 D3。

另在 300 个互不重合的课程验证问句组试了字符检索。相似度阈值 0.72、首二名差值 0.05 下，32 条接受检索，18 条与至少一个归一参考回复相同。开放对话有多个合理答案，逐字匹配只作诊断。当前覆盖低，检索未接入候选；试验也未读取冻结短句结果。

## 上板接口

默认保留 D3。需要试用单轮优化时，用同样的课程 `Seq2SeqDialogue` 加载 `clean/best_validation_checkpoint.tar`。外层 `GuardedSeq2SeqDialogue` 接收现成对话接口，等待最多 10 个解码词全部生成，再检查是否可以播报。含标记或命中风险规则时只输出一句通用澄清。它不依赖网络、外部语音模型、语料索引或额外的模型推理。它用首段延迟换取不播出半句坏回复，并支持原有取消接口。

```python
from dialogue.seq2seq import Seq2SeqDialogue
from dialogue.seq2seq_refine import GuardedSeq2SeqDialogue

base = Seq2SeqDialogue("outputs/dialogue/seq2seq_refinement/clean/best_validation_checkpoint.tar")
dialogue = GuardedSeq2SeqDialogue(base)
```

## 复现

已有训练与评测文件时，复现实验请用一个新的 `--output` 目录。部署只需要验证集选中的 `clean` 权重；同目录的 `voc.json` 可用于核验。原版 D3 权重仍是原文件。

```powershell
python -m dialogue.train_seq2seq_refined --course-zip E:/chatbot.zip --output outputs/dialogue/seq2seq_refinement --device cuda --steps 4000
python -m dialogue.eval_seq2seq_refined --course-zip E:/chatbot.zip --output outputs/dialogue/seq2seq_refinement --baseline outputs/dialogue/seq2seq/4000_checkpoint.tar --threads 1
python -m unittest dialogue.test_seq2seq_refine -v
```

`corpus_split.json` 保存数据清理与切分统计，两个 `training_metrics.json` 保存验证曲线与共用参考回复的测试指标。`frozen_paired_raw.csv` 保存各后端的原始回复、重合审计和耗时。给评审者只发 `blind_review.csv`，评测负责人单独保存 `blind_review_key.csv`，评分全部留空待评。规则命中率是有限规则的指标，不能证明没有不适合播报的内容。
