"""
入口脚本
    python main.py train      训练
    python main.py generate   生成文本
"""

import os
import sys
import json
import torch

from config import GPTConfig, get_run_dir
from model import GPT
from data import load_data
from train import train, setup_device, count_parameters
from datetime import datetime


def cmd_train(resume_path=None):
    """训练 GPT 模型"""
    if resume_path is not None:
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"resume checkpoint does not exist: {resume_path}")
        resume_checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        config = resume_checkpoint["config"]
        run_dir = os.path.dirname(os.path.abspath(resume_path))
    else:
        config = GPTConfig()
        run_dir = get_run_dir()

    # 创建运行目录
    os.makedirs(run_dir, exist_ok=True)
    print(f"📁 运行目录: {run_dir}")

    # 保存配置
    config_path = os.path.join(run_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config.__dict__, f, indent=2)

    # 固定随机种子
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    # 1. 加载数据
    print("\n── 加载数据 ──")
    train_loader, val_loader, enc = load_data(config)

    # 2. 建模型
    print("\n── 构建模型 ──")
    model = GPT(config)
    total, _ = count_parameters(model)
    print(f"参数量: {total:.2f}M")

    # 3. 训练
    print("\n── 训练 ──")
    history = train(model, config, train_loader, val_loader, run_dir, resume_path=resume_path)

    print(f"\n✅ 完成！运行目录: {run_dir}")
    print(f"   下一步: python main.py generate --help")


def cmd_generate():
    """从 checkpoint 生成文本"""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="用于生成的 checkpoint.pt 路径")
    parser.add_argument("--prompt", type=str, default="ROMEO:", help="起始文本")
    parser.add_argument("--max_tokens", type=int, default=200, help="生成 token 数")
    parser.add_argument("--temperature", type=float, default=0.8, help="采样温度")
    parser.add_argument("--top_k", type=int, default=40, help="top-k 采样")
    parser.add_argument("--seed", type=int, default=42, help="生成时的随机种子")
    args = parser.parse_args()

    from generate import sample

    # 使用户显式指定的checkpoint路径
    checkpoint_path = args.checkpoint

    if not os.path.isfile(checkpoint_path):
        parser.error(f" checkpoint 不存在:{checkpoint_path}")
    sample(checkpoint_path, args.prompt, args.max_tokens, temperatures=[args.temperature], top_k=args.top_k, seed=args.seed)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python main.py train | generate")
        sys.exit(1)

    cmd = sys.argv[1]
    if cmd == "train":
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--resume", type=str, default=None, help="latest.pt path")
        args = parser.parse_args(sys.argv[2:])
        cmd_train(args.resume)
    elif cmd == "generate":
        # 把 sys.argv 改成 argparse 能吃的格式
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        cmd_generate()
    else:
        print(f"❌ 未知命令: {cmd}（可选: train / generate）")
        sys.exit(1)
