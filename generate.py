"""
文本生成：加载 checkpoint → 自回归采样
"""

import os
import torch
import tiktoken


@torch.no_grad()
def generate(model, enc, prompt, max_new_tokens=200, temperature=0.8, top_k=40):
    """
    自回归生成文本

    参数:
        model: GPT 模型（eval 模式）
        enc: tiktoken encoder
        prompt: 输入文本（字符串）
        max_new_tokens: 最多生成多少个 token
        temperature: 温度（>1 更随机，<1 更确定）
        top_k: top-k 采样（只从概率最高 k 个中选）
    """
    model.eval()
    device = next(model.parameters()).device

    # tokenize prompt
    idx = torch.tensor(enc.encode(prompt), dtype=torch.long, device=device).unsqueeze(0)

    # 生成
    output_ids = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k)

    # decode
    output_text = enc.decode(output_ids[0].tolist())
    return output_text


def sample(
    checkpoint_path,
    prompt="ROMEO:",
    max_new_tokens=200,
    temperatures=(0.5, 0.8, 1.2),
    top_k=40,
    seed=42,
):
    """
    加载 checkpoint，用不同 temperature 生成样本

    参数:
        checkpoint_path: checkpoint.pt 路径
        prompt: 起始文本
        max_new_tokens: 生成 token 数
        temperatures: 要尝试的 temperature 列表
        top_k: top-k 采样参数
    """
    from model import GPT
    from config import GPTConfig

    # 加载
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]

    model = GPT(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    enc = tiktoken.get_encoding("gpt2")

    # 生成
    results = []
    for temp in temperatures:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        print(f"\n{'─'*60}")
        print(f"Temperature: {temp}")
        print(f"{'─'*60}")
        output = generate(model, enc, prompt, max_new_tokens, temperature=temp, top_k=top_k)
        print(output)
        results.append(f"## Temperature: {temp}\n\n{output}\n\n")

    return results
