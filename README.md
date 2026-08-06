# nanoGPT：从零实现、训练与调试一个小型 GPT

这是一个面向学习与工程实践的小型 GPT 项目。项目使用 PyTorch 实现 causal self-attention、Transformer Block、GPT 语言模型、训练循环、自回归生成、采样策略实验、early stopping 和 checkpoint 断点续训，并为关键路径提供自动测试。

项目不加载预训练权重，默认在 Tiny Shakespeare 上从零训练。重点不是追求大模型效果，而是理解并验证完整链路：

```text
文本 → tokenizer → Dataset/DataLoader → GPT → loss → backward
     → checkpoint → prompt → 自回归采样 → 解码文本
```

## 已实现功能

- GPT-2 风格的 Pre-LN Transformer
- causal multi-head self-attention
- token embedding、position embedding 和权重共享的 `lm_head`
- AdamW、warmup + cosine decay、梯度裁剪
- train/validation loss 评估与 loss 曲线
- 基于 validation loss 的 early stopping
- `checkpoint.pt` 最佳模型保存
- `latest.pt` 完整训练状态与断点续训
- checkpoint 原子保存，避免中断时破坏上一份恢复点
- temperature、top-k 和固定 seed 的自回归生成
- 多 seed 采样策略和 prompt 条件实验
- 模型、CLI 和 checkpoint 的快速自动测试

## 默认模型

默认配置位于 `config.py`：

| 配置 | 默认值 |
|---|---:|
| Transformer layers | 6 |
| Attention heads | 6 |
| Embedding size | 384 |
| Context length | 256 |
| Vocabulary size | 50,257 |
| Dropout | 0.1 |
| Batch size | 8 |
| Max iterations | 5,000 |

默认模型约 30M 参数，`batch_size=8` 是针对 6GB RTX 3060 Laptop GPU 的本地配置。CPU 也可运行，但正式训练会明显更慢。

## 环境与依赖

项目已在以下环境验证：

- Windows
- Python 3.9
- PyTorch 2.8.0 + CUDA 12.8
- NVIDIA RTX 3060 Laptop GPU

核心依赖：

```powershell
python -m pip install torch requests tiktoken matplotlib
```

PyTorch 的 CPU/CUDA 安装方式取决于本机环境。请确保下面命令能正确识别你的设备：

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## 数据

首次训练时，`data.py` 会自动下载 Tiny Shakespeare：

```text
https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

文本经过 GPT-2 tokenizer 编码，并按连续文本的前 90% / 后 10% 划分训练集和验证集。`data/` 已被 Git 忽略，不会提交训练数据。

## 训练

在项目根目录运行：

```powershell
python main.py train
```

训练超参数直接在 `config.py::GPTConfig` 中修改。每次新训练会创建时间戳目录：

```text
runs/YYYY-MM-DD_HHMM/
├── config.json
├── checkpoint.pt
├── latest.pt
├── history.json
└── loss.png
```

- `checkpoint.pt`：历史最佳 validation loss 对应的模型，主要用于推理。
- `latest.pt`：最近一次完整训练状态，包含模型、AdamW、global step、训练历史、early-stopping 计数和 RNG 状态，主要用于续训。

## 断点续训

显式指定 `latest.pt`：

```powershell
python main.py train --resume "runs/YYYY-MM-DD_HHMM/latest.pt"
```

续训会恢复模型权重、AdamW 状态、global step、历史最佳 validation loss、early-stopping 状态和 RNG 状态，学习率调度沿原 global step 继续。

当前实现验证了训练状态能够从中断点继续，但没有宣称与不中断训练逐 step、逐数值完全一致。严格复现还需要保存和恢复 DataLoader/sampler 的采样位置。

## 文本生成

生成命令要求显式指定最佳 checkpoint，避免静默选中 smoke test 或其他实验模型：

```powershell
python main.py generate `
  --checkpoint "runs/YYYY-MM-DD_HHMM/checkpoint.pt" `
  --prompt "ROMEO:" `
  --max_tokens 200 `
  --temperature 0.8 `
  --top_k 40 `
  --seed 42
```

生成采用逐 token 自回归采样：

```text
prompt token IDs
→ 取最近 block_size 个 token
→ GPT forward
→ 最后位置 logits
→ temperature
→ top-k
→ softmax
→ multinomial
→ 拼接新 token 并重复
```

## 采样实验

`experiment.py` 用于固定 checkpoint、prompt 和多个随机种子，对比 temperature、top-k 或不同 prompts：

```powershell
python experiment.py `
  --checkpoint "runs/YYYY-MM-DD_HHMM/checkpoint.pt" `
  --prompt "ROMEO:" `
  --temperatures 0.5 0.8 1.2 `
  --seeds 42 43 44 45 46
```

实验结果写入 `runs/`。当前项目在五个随机种子上的观察表明，`top_k=40` 相比 `top_k=5` 能明显降低局部重复；相比 `top_k=100`，在当前模型和实验条件下表现出较好的多样性与稳定性平衡。该结论只适用于当前 checkpoint、数据与采样设置。

## 自动测试

运行全部测试：

```powershell
python -m unittest discover -s tests -v
```

当前测试覆盖：

- forward 输出形状、标量/有限 loss 和有效梯度
- 超过 `block_size` 的输入错误
- 生成输出形状、prompt 保留、大 `top_k` 和固定 seed
- CLI 缺少、无效及显式有效 checkpoint
- global step 学习率
- checkpoint 原子保存的中断安全性
- 模型、历史、学习率和 AdamW 状态的断点恢复

当前共有 9 项测试，CPU 上通常在数秒内完成。

## 参考训练结果

一次默认 30.02M 参数模型的 5,000-step 训练结果：

- 总耗时约 605 秒（RTX 3060 Laptop GPU）
- 最佳 checkpoint：step 2,000
- 最佳 validation loss：3.4070
- step 2,000 后 training loss 继续下降、validation loss 回升，出现过拟合

这组结果用于验证训练、评估、生成和诊断链路，不应被解释为与其他 GPT 实现的公平性能比较。

## 项目结构

```text
├── config.py          # 模型与训练配置
├── data.py            # 数据下载、tokenize、Dataset/DataLoader
├── model.py           # Attention、Block 和 GPT
├── train.py           # 训练、评估、调度和 checkpoint
├── generate.py        # checkpoint 加载与文本生成外层
├── experiment.py      # 多 seed 采样策略实验
├── main.py            # train/generate CLI
├── tests/             # unittest 自动测试
├── 01-*.ipynb         # Attention 教学与形状推导
├── 02-*.ipynb         # Transformer Block 教学
├── 03-*.ipynb         # GPT 外层结构教学
├── 04-*.ipynb         # 自回归生成教学
└── LEARNING_PROGRESS.md
```

## 已知边界

- 数据集规模很小，模型容易过拟合。
- 当前生成没有 KV cache，每生成一个 token 都会重新计算上下文。
- 仅实现 temperature + top-k，没有 top-p 等其他采样策略。
- 断点续训尚未恢复 DataLoader/sampler 位置，因此不保证逐数值严格复现。
- 这是学习与实验项目，不是生产级训练框架。

更详细的学习过程、实验记录和验收边界见 `LEARNING_PROGRESS.md`。
