"""
训练循环：五步心脏 + AdamW + Cosine 调度 + 日志 + checkpoint
"""

import os
import json
import math
import time
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import GPTConfig


def atomic_torch_save(state, path):
    """Write a checkpoint without destroying the previous valid file."""
    temp_path = f"{path}.tmp"
    try:
        torch.save(state, temp_path)
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def setup_device():
    """自动选设备"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def count_parameters(model):
    """统计参数量（百万）"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total / 1e6, trainable / 1e6


@torch.no_grad()
def estimate_loss(model, train_loader, val_loader, eval_iters, device):
    """估计 train/val loss（多个 batch 平均）"""
    model.eval()
    losses = {}

    for name, loader in [("train", train_loader), ("val", val_loader)]:
        total_loss = 0.0
        for i, (x, y) in enumerate(loader):
            if i >= eval_iters:
                break
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            total_loss += loss.item()

        losses[name] = total_loss / min(eval_iters, len(loader))

    model.train()
    return losses


def get_lr(config, it):
    """Cosine 学习率调度（带 warmup）"""
    # warmup
    if it < config.warmup_iters:
        return config.learning_rate * it / config.warmup_iters
    # 超过总迭代数 → min_lr
    if it > config.lr_decay_iters:
        return config.min_lr
    # cosine decay
    decay_ratio = (it - config.warmup_iters) / (config.lr_decay_iters - config.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return config.min_lr + coeff * (config.learning_rate - config.min_lr)


def train(model, config, train_loader, val_loader, run_dir, resume_path=None):
    """主训练循环"""
    device = setup_device()
    model = model.to(device)
    total_params, _ = count_parameters(model)

    print(f"\n{'='*50}")
    print(f"🖥️  设备: {device}")
    print(f"📐 参数量: {total_params:.2f}M")
    print(f"🎯 训练 iters: {config.max_iters}")
    print(f"📦 Batch size: {config.batch_size} × block_size {config.block_size}")
    print(f"{'='*50}\n")

    # 优化器
    optimizer = model.configure_optimizers(config)

    # 日志
    history = {"step": [], "train_loss": [], "val_loss": [], "lr": []}
    best_val_loss = float("inf")
    evals_without_improvement = 0
    start_time = time.time()

    start_step = 0
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_step = checkpoint["step"]
        history = checkpoint.get("history", history)
        best_val_loss = checkpoint.get("best_val_loss", checkpoint.get("val_loss", best_val_loss))
        evals_without_improvement = checkpoint.get("evals_without_improvement", 0)
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if torch.cuda.is_available() and checkpoint.get("cuda_rng_state_all") is not None:
            cuda_rng_states = [state.cpu() for state in checkpoint["cuda_rng_state_all"]]
            torch.cuda.set_rng_state_all(cuda_rng_states)
        print(f"Resumed from {resume_path} at step {start_step}")

    train_iter = iter(train_loader)

    for step in range(start_step + 1, config.max_iters + 1):
        # 取下一批数据（DataLoader 用完自动重头来）
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)

        # 学习率调度
        lr = get_lr(config, step)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # 五步心脏
        optimizer.zero_grad()
        logits, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        # 日志
        if step % config.log_interval == 0:
            elapsed = time.time() - start_time
            print(f"step {step:5d}/{config.max_iters} | loss: {loss.item():.4f} | lr: {lr:.2e} | time: {elapsed:.0f}s")

        # 评估 + checkpoint
        if step % config.eval_interval == 0 or step == config.max_iters:
            losses = estimate_loss(model, train_loader, val_loader, config.eval_iters, device)
            train_loss = losses["train"]
            val_loss = losses["val"]

            history["step"].append(step)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["lr"].append(lr)

            print(f"  📊 eval @ step {step}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

            # 存最优
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                evals_without_improvement = 0
                checkpoint_path = os.path.join(run_dir, "checkpoint.pt")
                atomic_torch_save({
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "config": config,
                }, checkpoint_path)
                print(f"  💾 最优模型已保存 (val_loss={val_loss:.4f})")
            else:
                evals_without_improvement += 1
                print(f"  ⚠️  val_loss 没有刷新历史最佳值，连续 {evals_without_improvement} 次")

            # checkpoint.pt 用于推理（历史最佳）；latest.pt 用于断点续训（最新状态）。
            latest_path = os.path.join(run_dir, "latest.pt")
            atomic_torch_save({
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "best_val_loss": best_val_loss,
                "evals_without_improvement": evals_without_improvement,
                "history": history,
                "config": config,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }, latest_path)
            print(f"  💾 最新训练状态已保存: {latest_path}")

            if evals_without_improvement >= config.early_stopping_patience:
                print(f"   val_loss 连续 {evals_without_improvement} 次未刷新历史最佳值，提前停止训练")
                break

    # 训练结束，画 loss 曲线
    elapsed = time.time() - start_time
    print(f"\n🏁 训练完成！总耗时: {elapsed:.0f}s, 最优 val_loss: {best_val_loss:.4f}")

    plot_loss(history, run_dir)
    save_history(history, run_dir)

    return history


def plot_loss(history, run_dir):
    """画 train/val loss 曲线"""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["step"], history["train_loss"], label="train", linewidth=1.5)
    ax.plot(history["step"], history["val_loss"], label="val", linewidth=1.5)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title("GPT Training Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(run_dir, "loss.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📈 Loss 曲线已保存: {path}")


def save_history(history, run_dir):
    """保存训练历史 JSON"""
    path = os.path.join(run_dir, "history.json")
    with open(path, "w") as f:
        json.dump(history, f, indent=2)
