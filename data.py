"""
数据管道：下载 tinyshakespeare → tiktoken tokenize → DataLoader
"""

import os
import requests
import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader


DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_DIR = "data"
DATA_PATH = os.path.join(DATA_DIR, "tinyshakespeare.txt")


def download_shakespeare():
    """下载 tinyshakespeare，如果本地已有则跳过"""
    if os.path.exists(DATA_PATH):
        print(f"✅ 数据已存在: {DATA_PATH}")
        return

    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"⬇️  下载 tinyshakespeare ...")
    response = requests.get(DATA_URL, timeout=30)
    response.raise_for_status()

    with open(DATA_PATH, "w", encoding="utf-8") as f:
        f.write(response.text)
    print(f"✅ 已保存到 {DATA_PATH}（{len(response.text):,} 字符）")


class ShakespeareDataset(Dataset):
    """将 tokenized 文本切成固定长度的序列"""

    def __init__(self, data, block_size):
        self.block_size = block_size
        self.data = data

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, i):
        # 取 block_size 长度的 token 序列
        chunk = self.data[i:i + self.block_size + 1]  # 多取一个作为 target
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


def load_data(config):
    """
    加载数据，返回 train/val DataLoader

    返回:
        train_loader, val_loader, enc (tokenizer)
    """
    # 1. 下载数据
    download_shakespeare()

    # 2. 读文本
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"📖 文本总长度: {len(text):,} 字符")

    # 3. Tokenize
    enc = tiktoken.get_encoding("gpt2")
    data = enc.encode(text)
    print(f"🔢 Token 数量: {len(data):,}（词表大小: {enc.n_vocab:,}）")

    # 4. 切 train/val（90/10）
    n = int(len(data) * 0.9)
    train_data = data[:n]
    val_data = data[n:]

    # 5. 建 Dataset + DataLoader
    train_dataset = ShakespeareDataset(train_data, config.block_size)
    val_dataset = ShakespeareDataset(val_data, config.block_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )

    print(f"📦 Train batches: {len(train_loader):,}, Val batches: {len(val_loader):,}")
    return train_loader, val_loader, enc
