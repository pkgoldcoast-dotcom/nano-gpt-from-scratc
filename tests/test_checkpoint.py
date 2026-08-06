import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

import train as training


class TinyModel(nn.Module):
    """One-parameter model that exercises AdamW without using the real GPT."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, y):
        prediction = self.weight * x.float()
        loss = (prediction - y.float()).pow(2).mean()
        return prediction, loss

    def configure_optimizers(self, config):
        return torch.optim.AdamW(self.parameters(), lr=config.learning_rate)


def make_config(max_iters):
    return SimpleNamespace(
        max_iters=max_iters,
        learning_rate=0.1,
        warmup_iters=1,
        lr_decay_iters=4,
        min_lr=0.01,
        grad_clip=1.0,
        log_interval=100,
        eval_interval=1,
        eval_iters=1,
        early_stopping_patience=100,
        batch_size=1,
        block_size=1,
    )


class CheckpointTests(unittest.TestCase):
    def test_learning_rate_uses_global_step(self):
        config = make_config(max_iters=4)

        self.assertAlmostEqual(training.get_lr(config, 1), 0.1)
        self.assertAlmostEqual(training.get_lr(config, 4), 0.01)
        self.assertAlmostEqual(training.get_lr(config, 5), 0.01)

    def test_atomic_save_preserves_previous_checkpoint_when_interrupted(self):
        with tempfile.TemporaryDirectory() as run_dir:
            path = os.path.join(run_dir, "latest.pt")
            training.atomic_torch_save({"step": 10}, path)

            def interrupted_save(_state, temp_path):
                with open(temp_path, "wb") as file:
                    file.write(b"incomplete checkpoint")
                raise KeyboardInterrupt

            with mock.patch.object(training.torch, "save", side_effect=interrupted_save):
                with self.assertRaises(KeyboardInterrupt):
                    training.atomic_torch_save({"step": 20}, path)

            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["step"], 10)
            self.assertFalse(os.path.exists(f"{path}.tmp"))

    def test_resume_continues_step_history_lr_and_optimizer(self):
        loader = [(torch.tensor([1.0]), torch.tensor([0.0]))]

        with tempfile.TemporaryDirectory() as run_dir:
            with (
                mock.patch.object(training, "setup_device", return_value=torch.device("cpu")),
                mock.patch.object(training.torch.cuda, "is_available", return_value=False),
                mock.patch.object(training, "plot_loss"),
                mock.patch.object(training, "save_history"),
                redirect_stdout(io.StringIO()),
            ):
                first_config = make_config(max_iters=2)
                training.train(TinyModel(), first_config, loader, loader, run_dir)

                latest_path = os.path.join(run_dir, "latest.pt")
                first_checkpoint = torch.load(
                    latest_path, map_location="cpu", weights_only=False
                )
                self.assertEqual(first_checkpoint["step"], 2)
                self.assertEqual(first_checkpoint["history"]["step"], [1, 2])
                self.assertGreater(
                    len(first_checkpoint["optimizer_state_dict"]["state"]), 0
                )

                resumed_config = make_config(max_iters=4)
                history = training.train(
                    TinyModel(),
                    resumed_config,
                    loader,
                    loader,
                    run_dir,
                    resume_path=latest_path,
                )

            resumed_checkpoint = torch.load(
                latest_path, map_location="cpu", weights_only=False
            )
            optimizer_state = next(
                iter(resumed_checkpoint["optimizer_state_dict"]["state"].values())
            )

            self.assertEqual(history["step"], [1, 2, 3, 4])
            self.assertEqual(resumed_checkpoint["step"], 4)
            self.assertAlmostEqual(history["lr"][2], training.get_lr(resumed_config, 3))
            self.assertEqual(int(optimizer_state["step"].item()), 4)


if __name__ == "__main__":
    unittest.main()
