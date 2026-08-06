"""
nano-gpt 集中配置
修改这里的值，然后 python main.py train 即可
"""

from dataclasses import dataclass
from datetime import datetime


@dataclass
class GPTConfig:
    """GPT-2 模型超参"""
    # 架构
    n_layer: int = 6          # Transformer block 层数
    n_head: int = 6           # 多头注意力头数
    n_embd: int = 384         # embedding 维度
    block_size: int = 256     # 上下文窗口大小（最大序列长度）
    vocab_size: int = 50257   # GPT-2 tokenizer 词表大小
    dropout: float = 0.1      # dropout 概率

    # 训练
    batch_size: int = 8          # RTX 3060 6GB 安全批大小
    max_iters: int = 5000
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # 学习率调度
    warmup_iters: int = 500
    lr_decay_iters: int = 5000
    min_lr: float = 3e-5

    # 日志 & 评估
    eval_interval: int = 500
    log_interval: int = 100
    eval_iters: int = 100 # 评估时取多少 batch 平均
    early_stopping_patience: int = 3 # 如果连续这么多次评估 loss 没有下降，就提前停止训练

    # 系统
    num_workers: int = 0        # Windows 必须 0
    seed: int = 42

    # 数据
    dataset: str = "shakespeare"  # 暂时只用 tinyshakespeare


def get_run_dir() -> str:
    """生成带时间戳的运行目录"""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    return f"runs/{timestamp}"
