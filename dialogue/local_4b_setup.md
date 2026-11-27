# Windows 本机 4B 对话实验

双击 [start_chat_4b.cmd](start_chat_4b.cmd)，出现 `你 >` 后输入中文。输入 `/new` 清空历史，输入 `/quit` 退出，模型生成时可按 `Ctrl+C` 打断。此入口是成员 3 的本机文字对话实验。已有质量档、轻量档与树莓派沿用各自的启动方式。

也可从仓库根目录在 PowerShell 中运行一问一答。

```powershell
.\dialogue\start_chat_4b.cmd --question "明天有半天要写报告，怎么集中处理工作消息？"
```

## 权重和依赖

权重为 Unsloth 对 Qwen3.5-4B 的 Q4_K_M 量化。将 `Qwen3.5-4B-Q4_K_M.gguf` 放在仓库 `models/llm/` 下。文件大小为 **2,740,937,888 字节**，SHA-256 为 `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4`。本机文件从 ModelScope 镜像下载，完整文件已与 Hugging Face 固定修订的 LFS 摘要核对。[Qwen 原模型](https://huggingface.co/Qwen/Qwen3.5-4B) · [固定修订的 GGUF 与 LFS 摘要](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/720bb031aae5488eae5d6a78768e6d826662b2ae/Qwen3.5-4B-Q4_K_M.gguf) · [ModelScope 下载](https://modelscope.cn/models/unsloth/Qwen3.5-4B-GGUF/resolve/master/Qwen3.5-4B-Q4_K_M.gguf)

Windows x64 需要 64 位 Python 3.11、`llama-cpp-python` 0.3.38 绑定和匹配的 `llama.cpp` b12651 CPU 动态库。已有本机 2B 实验环境时可直接复用。启动器优先使用 `outputs/llm-2b-tools/Scripts/python.exe`，也可使用仓库 `.venv/Scripts/python.exe`。

在新的工作目录准备时，把 Windows x64 wheel 和 CPU ZIP 下载到仓库根目录并核对发布文件摘要。CPU ZIP 解压后，`llama.dll`、`ggml.dll` 与 `ggml-cpu-*.dll` 应直接位于 `outputs/llama-b12651-cpu/`。启动器按 CPU 型号加载动态库。这台 i9-13980HX 使用 `ggml-cpu-alderlake.dll`。[Python wheel](https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38/llama_cpp_python-0.3.38-py3-none-win_amd64.whl) · [b12651 CPU ZIP](https://github.com/ggml-org/llama.cpp/releases/download/b12651/llama-b12651-bin-win-cpu-x64.zip)

| 发布文件 | SHA-256 |
| --- | --- |
| `llama_cpp_python-0.3.38-py3-none-win_amd64.whl` | `8c6a06b7128cd9dff06e9c3d918e6a7a7f95b39554a1bec12e84537df9a4bdf4` |
| `llama-b12651-bin-win-cpu-x64.zip` | `b2d794fa7587aba29f654d717ff9b73e31caeabf50a7766692903008bbe0855d` |

```powershell
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install numpy==1.26.4 diskcache==5.6.3 Jinja2==3.1.6 MarkupSafe==3.0.4 typing-extensions==4.16.0
& $python -m pip install --no-deps --target outputs\llm-v038 .\llama_cpp_python-0.3.38-py3-none-win_amd64.whl
Expand-Archive -LiteralPath .\llama-b12651-bin-win-cpu-x64.zip -DestinationPath outputs\llama-b12651-cpu
Get-FileHash -Algorithm SHA256 -LiteralPath .\models\llm\Qwen3.5-4B-Q4_K_M.gguf
```

## 本机实验记录

Windows CPU 默认配置为 4 个解码线程、温度 0、最多 80 个生成 token。本地 4B 文件的 `qwen35` 模板默认关闭思考。使用本次运行的 0.3.38 绑定渲染提示，不传 `enable_thinking` 与显式传 `false` 得到相同的空思考段，显式传 `true` 才会开启思考段。

4B 在第二轮冻结源码上，公开 G24 严格词项通过 23/24。主 30 回放通过 27/30，与同阶段 1.5B 成绩相同，其中 25 题由确定规则接管。已开备用 12 题用于本机选型。第二轮冻结源码上 4B 和 1.5B 分别通过 9/12 和 5/12，最终冻结源码回放分别通过 10/12 和 9/12。最终的 4B 回放普通题 6/6、边界题 4/6，仍有一道把未记录属性当成不合格。

在最终冻结源码与独立的 24 道反事实确认题上，4B 与 1.5B 的自动严格词项均通过 16/24，全部回复满足格式。两个变式都通过的题对分别为 6/12 和 5/12，4B 增 2 对、损 1 对，双侧精确检验 `p=1.0`。4B 全通过的条件题对为 3/4、证据题对为 0/4，1.5B 两组各为 1/4。原始回复中既有正确说法被漏判，也有误把已知事实当成缺失的回答通过关键词检查。

公开 G24 的 16 条生成题，4B 首字、首段送 TTS 的文字、整条回复的中位分别为 2.22、3.90、5.88 秒。备用 12 的峰值进程工作集约 4.36 GB，测试时并有其他模型进程。以上为文字端测量。

本机已实测中文交互、追问、清空和退出。正式入口的一次单问烟测给出了喝茶邀约，但添加了用户没有提供的周末天气。`outputs/dialogue/optimization/next_release_audit/` 保存开放对话及逐题回复，确认组文件为 `qwen35_4b_preselected_confirm_final_release_counter24.csv`，配对文件为 `qwen35_4b_preselected_confirm_vs_final1p5b_counter24_pairs.csv`。
