# nano-GPT 学习进度

更新时间：2026-08-06

## 已完成

### CausalSelfAttention

- 理解 Q、K、V 的含义与分工
- 理解张量维度 B、T、C
- 理解 `C = n_head × head_dim`
- 理解多头拆分与 `transpose`
- 理解 `Q @ Kᵀ` 及 `(B, n_head, T, T)` 注意力矩阵
- 理解缩放、causal mask、softmax 和对 V 加权
- 已完成相关口头检查

配套 notebook：`01-causal-self-attention-explained.ipynb`

### Transformer Block

- 理解 Pre-LN Block 的完整数据流
- 理解 LayerNorm 沿每个 token 的 C 维特征进行规范化
- 理解 Attention 负责 token 之间的信息交流
- 理解 MLP 负责独立加工每个 token 的特征
- 理解 MLP 的 `C → 4C → GELU → C`
- 理解 GELU 提供非线性表达能力
- 理解残差连接保留信息并帮助梯度传播
- 理解 Pre-LN 与 Post-LN 的主要区别
- 已完成相关口头检查

配套 notebook：`02-transformer-block-explained.ipynb`

### GPT 外层结构

- 理解 `idx` 是形状为 `(B, T)` 的 token ID 整数张量
- 理解一个整数表示一个 token，一行表示一条 token 序列
- 理解 token embedding 将 `(B, T)` 映射为 `(B, T, C)`
- 理解 position embedding 的形状为 `(T, C)`，并沿 batch 维广播
- 理解 batch 编号没有语言语义，位置编码只描述序列内部顺序
- 理解进入第一个 Block 前的表示是 token embedding 与 position embedding 之和
- 理解 Block 前后的形状均为 `(B, T, C)`，但经过 Block 后包含上下文信息
- 理解 `(B, T, C)` 表示 token 当前携带的信息
- 理解 `(B, H, T, T)` 表示各注意力头中 token 之间的信息获取权重
- 理解 `(B, T, C) → Q/K/V → (B, H, T, T) → 加权 V → (B, T, C)` 的关系
- 理解 `lm_head` 将 `(B, T, C)` 映射为 `(B, T, V)`
- 理解生成时 `logits[:, -1, :]` 的形状为 `(B, V)`，用于预测每条序列的下一个 token

配套 notebook：`03-gpt-outer-structure-explained.ipynb`

### 训练目标与交叉熵

- 理解输入 `x` 与目标 `y` 只错开一个 token
- 理解 `logits[b, t, :]` 应与 `y[b, t]` 直接对应
- 理解 `(B, T, V)` 与 `(B, T)` 展平为 `(B×T, V)` 与 `(B×T)`
- 理解 target 保存正确 token 的整数 ID，不需要 one-hot 向量
- 理解交叉熵从原始 logits 计算正确 token 的负对数概率，并对所有位置求平均得到标量 loss
- 已通过 `B=4、T=32、V=10000` 的张量形状检查
- 用户确认已掌握梯度清零、前向传播、反向传播、梯度裁剪和优化器更新的训练五步

### 数据管线

- 理解 tokenizer 将原始文本转换为一维 token ID 序列 `(N,)`
- 理解训练集与验证集按连续文本的前 90% / 后 10% 划分，不能打乱 token 内部顺序
- 理解 Dataset 为构造长度为 `T` 的 `x/y` 必须先取 `T+1` 个 token
- 理解 `x=chunk[:-1]` 与 `y=chunk[1:]` 只错开一个 token
- 理解单个样本的 `x/y` 均为 `(T,)`，DataLoader 组成 batch 后均为 `(B,T)`
- 理解 Dataset 定义所有连续窗口，而 `shuffle=True` 打乱的是窗口样本顺序，不是窗口内部 token 顺序
- 理解一个 batch 包含 `B×T` 个下一 token 预测位置
- 已通过 `N=10000、T=128、B=32、V=50257` 的数据与 logits 形状检查
- 理解 `logits[b,t,:]` 是该位置对整个词表的 `V` 个原始分数，`logits[b,t,v]` 才是单个候选的标量分数
- 理解当前重复错位会删除最后位置的有效预测，而不是该位置越界

### main.py 流程编排

- 理解 `main.py` 负责连接配置、运行目录、随机种子、数据、模型与训练函数
- 理解配置对象决定 `B/T/C/V`、模型层数、训练参数和日志参数，但不是模型输入张量
- 理解运行目录用于隔离并保存每次实验的配置、checkpoint、历史与 loss 曲线
- 理解固定随机种子有助于复现实验，但不等于保证所有 GPU 运算完全确定
- 理解 `main.py` 不负责 batch 获取、前向传播、loss、反向传播或参数更新
- 理解删除 `main.py` 后仍可训练，但必须手动创建配置、保存目录、DataLoader、模型并调用 `train()`
- 理解 `main.py` 是命令行入口和编排层，而不是训练算法的必要组成

### train.py 训练逻辑

- 理解训练循环按 step/iteration 控制，而不是按 epoch 控制
- 理解训练五步：清空梯度、前向传播、反向传播、梯度裁剪、优化器更新
- 理解 PyTorch 默认累加 `parameter.grad`，`zero_grad()` 不是用于防止过拟合
- 理解梯度范数裁剪会等比例缩小超出阈值的整体梯度，不改变方向
- 理解 `loss.backward()` 计算梯度，`optimizer.step()` 才修改参数
- 理解 `model.train()` / `model.eval()` 控制 Dropout 等层的行为
- 理解 `torch.no_grad()` 控制自动求导，与 `model.eval()` 不能互相替代
- 理解 `estimate_loss()` 用多个 batch 的平均值估计 train/val loss
- 理解 train loss 下降而 val loss 上升是典型过拟合信号
- 理解 warmup、cosine decay、min_lr 三段学习率调度
- 理解 AdamW 参数组、weight decay、梯度与优化器历史动量的区别
- 理解只保存模型与优化器状态仍不足以完整续训，还需要恢复全局 step、训练历史、early-stopping 状态与 RNG 状态
- 理解最佳 checkpoint 根据 val loss 保存，并会覆盖之前的最佳文件

### 训练目标修复与实际训练

- 已修复 `model.py` 中 Dataset 和模型重复移位 target 的问题
- 当前 loss 直接将 `(B,T,V)` 与 `(B,T)` 展平为 `(B*T,V)` 与 `(B*T)`
- 已用小模型验证前向传播、标量 loss 和反向梯度均正常
- 已安装 `tiktoken 0.13.0`
- 已将 PyTorch 从 CPU 版更换为 `torch 2.8.0+cu128`
- GPU 为 NVIDIA GeForce RTX 3060 Laptop GPU，CUDA 实际运算与反向传播验证通过
- 因 6GB 显存将正式 `batch_size` 从 64 调整为 8
- 已于 2026-08-04 重新完成一次 5000-step 正式训练，模型参数量 30.02M，总耗时约 605 秒
- 当前正式运行目录：`runs/2026-08-04_1233`；此前 `runs` 内容已移入 Windows 回收站
- 最佳 checkpoint 位于 step 2000，val loss 为 3.4070
- step 2000 后 train loss 继续下降、val loss 回升，观察到典型过拟合
- checkpoint、history.json、loss.png 均已验证，最佳模型可以生成莎士比亚风格文本
- `main.py generate` 现要求通过 `--checkpoint` 显式指定模型，避免静默选中 smoke test 或其他实验模型

### 文本生成机制

**章节状态：已完成。** 核心机制、口试、独立实现与运行测试均已通过；后续生成策略对照实验归入模型评估阶段，不再视为 `generate` 章节欠账。

- 理解 `generate.py::generate()` 负责字符串编码、调用模型生成与 token 解码，输入和输出均为字符串
- 理解 `model.py::GPT.generate()` 只处理 token ID，输入 `(B,T)`，生成 `N` 个 token 后输出 `(B,T+N)`
- 理解一次 forward 输出 `(B,T,V)`，生成时只取最后位置得到 `(B,V)`
- 理解训练能够并行计算所有位置，是因为真实序列已存在且 causal mask 防止未来信息泄漏
- 理解生成必须逐 token 进行：实际采样结果需要拼入 `idx`，成为下一轮预测的上下文
- 理解 temperature 不改变候选排序，但会改变 softmax 分布的集中程度与采样随机性
- 理解 top-k 在 softmax 前将低分 logits 设为 `-inf`，使其概率变为 0，并让剩余候选自动归一化
- 理解超过 `block_size` 时，`idx_cond` 只保留最近的上下文窗口，完整 `idx` 仍保留全部生成结果
- 理解 `model.eval()` 改变 Dropout 等层的运行行为，`torch.no_grad()` 关闭自动求导记录，两者不能互相替代
- 已通过 7 题生成机制口试
- 已脱离参考实现，独立复写并解释 `GPT.generate()` 核心循环
- 独立实现中发现并修正 top-k 淘汰值误设为正无穷的问题，能够解释 `-inf → exp(-inf)=0 → softmax 概率为 0`
- 已通过运行验收：输入 `(1,3)`、生成 5 个 token 后输出 `(1,8)`，`top_k=2` 与 `top_k=100 > V=8` 均正常运行

### 代码讲解标准

- 先说明代码整体目的，再追踪输入、操作和输出
- 所有张量明确标出形状，并解释每一维的实际语义
- 区分“形状不变”和“信息内容变化”
- 说明广播、切片和矩阵乘法发生在哪些维度
- 使用具体数字示例，指出易混淆概念，并用检查题验证理解

### 生成策略对照实验与结果评估

**章节状态：已完成。** 已完成控制变量设计、可复现性改造、五种子实验、指标分析与口试验收。

- 已为生成入口加入 `--seed`，并在每次正式生成前重置 CPU/CUDA 随机种子
- 已验证相同 checkpoint、prompt、temperature、top-k 与 seed 在独立进程中逐字符复现
- 已固定 checkpoint、prompt、top-k 与 seeds 42–46，对比 temperature 0.5 / 0.8 / 1.2
- 观察到 temperature 升高时平均唯一 token 比例上升、局部重复下降，但高温更容易出现语法和语义跳跃
- 已固定 temperature=0.8，对比 top-k 5 / 40 / 100，并使用 seeds 42–46 重复生成
- top-k=5 / 40 / 100 的平均唯一 token 比例分别为 27.1% / 39.2% / 39.6%
- 三组平均二元组重复率分别为 51.4% / 30.5% / 33.5%，平均三元组重复率分别为 36.6% / 19.3% / 23.7%
- 对当前模型与实验条件，top-k=40 在多样性、重复程度与跨种子稳定性之间取得较好平衡
- 理解扩大 top-k 只增加候选资格，不保证新增候选一定被抽中，也不保证单次输出更丰富
- 能区分单次观察与多次重复支持的稳定结论，并明确结论不能直接推广到所有模型

实验记录：

- temperature 五种子实验：`runs/temperature_experiment_2026-08-04_130441`
- top-k 分批五种子实验：`runs/sampling_experiment_2026-08-04_133015`、`135454`、`140102`、`141313`

### Prompt 条件控制与泛化观察

**章节状态：已完成。** 已完成三种 prompt、五个随机种子的控制变量实验与口试验收。

- 固定 checkpoint、temperature=0.8、top-k=40 与 seeds 42–46，对比 `ROMEO:`、`JULIET:`、`KING:`
- `KING:` 在五个种子中稳定触发 king、queen、crown、lord、duke、sovereign 等王权语境
- `ROMEO:` 稳定偏向爱情及《罗密欧与朱丽叶》角色语境
- `JULIET:` 多数种子触发 Capulet、Nurse、mother、husband 等家族或婚姻语境，但稳定性弱于 `KING:`
- 理解 prompt 改变输入 embedding 与上下文表示，进而改变 logits、概率分布和采样路径，但不修改 checkpoint 权重
- 理解训练通过前向传播计算 loss、反向传播和优化器更新把统计关联写入权重；推理只使用固定权重
- 能将模型表现表述为训练数据中的统计关联，而不是宣称模型真正理解角色或概念

实验记录：

- seed 42：`runs/sampling_experiment_2026-08-04_142226`
- seeds 43–46：`runs/sampling_experiment_2026-08-04_143006`

### 过拟合诊断与 Early Stopping

**章节状态：已完成。** 已完成状态逻辑设计、代码实现和确定性短测。

- 在 `config.py::GPTConfig` 中加入 `early_stopping_patience=3`
- 在 `train.py::train()` 中加入 `evals_without_improvement` 状态变量
- 验证损失刷新历史最佳值时保存 checkpoint 并将计数器清零
- 验证损失未刷新历史最佳值时计数加一，达到 patience 后退出训练循环
- 理解 step 3000 的 val loss 虽低于 step 2500，仍未低于历史最佳 step 2000，因此不算改善
- 能区分 early stopping 的停止 step 与最佳 checkpoint 所在 step
- 理解 history 先记录触发早停的评估结果，随后才执行 `break`
- 已通过确定性短测：val loss 1.00 / 1.10 / 1.05 / 1.20，在第 4 次评估触发停止，最佳 checkpoint 保留第 1 次评估

测试记录：`runs/early_stopping_smoke_2026-08-05`

### Checkpoint 断点续训

**章节状态：已完成。** 已完成代码实现、两次实际中断恢复和异常修复。

- 区分 `checkpoint.pt`（历史最佳模型，用于推理）与 `latest.pt`（最新完整训练状态，用于续训）
- `latest.pt` 保存模型权重、优化器状态、全局 step、训练历史、最佳 val loss、early-stopping 计数和 RNG 状态
- `python main.py train --resume <path>` 可以从 checkpoint 中的下一个 step 继续训练
- 恢复后学习率调度沿原全局 step 继续，optimizer 动量没有重置
- 第一次实际中断发生在写入 `latest.pt` 时，验证了直接覆盖保存可能损坏旧 checkpoint
- 已实现原子保存：先写临时文件，保存成功后再替换正式文件；中断时保留上一份完整 checkpoint
- 修复 CUDA RNG 恢复问题：`map_location=cuda` 会把 RNG 状态一并映射到 GPU，而 `torch.cuda.set_rng_state_all()` 要求 CPU ByteTensor，因此恢复前逐项调用 `.cpu()`
- 第二次在 step 174 中断，成功加载 step 170 的 `latest.pt`；确认 optimizer 含 52 组状态，并可从 step 171 继续
- 当前验收结论是“训练状态可以连续恢复”，尚未证明中断续训与不中断训练能够逐 step、逐数值完全一致；严格复现还需要恢复 DataLoader 的采样位置

验收记录：`runs/2026-08-05_1039`

### 最小自动测试

**章节状态：工程实现完成，基础理解已在指导下验收。** 测试代码由 AI 根据一次性指令生成，并非用户独立设计或编写；用户随后逐项学习模型测试、CLI mock 与 checkpoint 故障注入，独立补充有限 loss 断言并完成运行验证。当前可以认定具备基础测试阅读和修改能力，但尚不能据此认定能够独立设计完整测试体系。

- `tests/test_model.py`：验证 `GPT.forward()` 输出形状、标量 loss 和有效有限梯度
- 验证输入序列超过 `block_size` 时触发预期错误
- 验证 `GPT.generate()` 输出形状、保留 prompt、`top_k > vocab_size` 和固定 seed 可复现性
- `tests/test_generate_cli.py`：验证生成入口缺少 checkpoint、路径无效和显式指定有效 checkpoint 三种情况
- `tests/test_checkpoint.py`：验证全局 step 学习率、原子保存的中断安全性，以及模型、历史、学习率和 AdamW 状态的断点恢复
- checkpoint 测试使用单参数微型模型、临时目录、CPU，并禁用绘图和正式历史输出
- 执行命令：`python -m unittest discover -s tests -v`
- 验收结果：9 项测试全部通过，测试主体耗时 3.246 秒
- 用户已理解输出形状、标量/有限 loss、梯度存在/有限/非零三层断言的差别，并独立加入 `torch.isfinite(loss)` 断言
- 用户已理解 CLI mock 只验证参数解析与传递，不验证真实 checkpoint 内容或生成逻辑
- 用户已理解原子保存通过“临时文件写入成功后再替换”保护旧 checkpoint，以及只恢复模型权重而不恢复 AdamW 状态仍能运行但不属于连续续训

### 工程收口与 GitHub 发布

**章节状态：已完成。** 代码、教学材料、测试和项目说明已纳入版本控制并推送 GitHub；nanoGPT 的实现与工程交付已收口，但项目整体仍需通过综合答辩后才能标记毕业。

- 完善 `.gitignore`，忽略 `data/`、`runs/`、`*.pt`、`*.pth`、Python/Jupyter 缓存、本地环境与系统临时文件
- 删除无用的 `Untitled.ipynb`，并将第二份教学文件统一命名为 `02-transformer-block-explained.ipynb`
- 创建 `README.md`，记录项目目标、架构、环境、训练、续训、生成、实验、测试、参考结果和已知边界
- 初始化 Git `main` 分支，审核待跟踪文件与未忽略大文件，确认数据和约 345 MiB checkpoint 未进入版本库
- 首次提交：`a268275 Initial nanoGPT implementation and learning artifacts`
- 本地 `main` 已设置为跟踪 `origin/main`，推送后本地与远程 commit 一致
- GitHub 仓库：`https://github.com/pkgoldcoast-dotcom/nano-gpt-from-scratc`
- 仓库名末尾采用用户已确认保留的 `scratc` 拼写，不再作为待办项

## 下一步

进行 nanoGPT 综合答辩，至少覆盖：

- 从 `(B,T)` token 输入到 `(B,T,V)` logits、标量 loss 与梯度更新的完整链路
- target 重复移位、过拟合、checkpoint 中断和 CUDA RNG 恢复的调试证据链
- temperature、top-k 和 prompt 控制实验的设计、结果与结论边界
- `checkpoint.pt` / `latest.pt`、训练 / 续训 / 生成 / 测试之间的系统关系

综合答辩通过后，更新本文件并创建一个小型 follow-up commit，正式将 nanoGPT 项目标记为毕业，再切换到 AMC 科研升级。

损坏 checkpoint、缺少字段、resume step 已达到 `max_iters` 等失败路径，以及严格可复现的断点续训，均为选做项，不作为当前收口前置条件。
