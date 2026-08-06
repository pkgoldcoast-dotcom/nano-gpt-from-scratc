import unittest

import torch

from config import GPTConfig
from model import GPT


def make_model():
    config = GPTConfig(
        n_layer=1,
        n_head=1,
        n_embd=16,
        block_size=4,
        vocab_size=8,
        dropout=0.0,
    )
    return GPT(config)


class ModelTests(unittest.TestCase):
    def test_forward_shape_scalar_loss_and_gradients(self):
        model = make_model()
        idx = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
        targets = torch.tensor([[2, 3, 4, 5], [3, 2, 1, 0]])

        logits, loss = model(idx, targets)

        self.assertEqual(logits.shape, (2, 4, 8))
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters()]
        self.assertTrue(any(gradient is not None for gradient in gradients))
        self.assertTrue(
            all(
                torch.isfinite(gradient).all()
                for gradient in gradients
                if gradient is not None
            )
        )
        self.assertTrue(
            any(gradient.abs().sum().item() > 0 for gradient in gradients if gradient is not None)
        )

    def test_forward_rejects_sequence_longer_than_block_size(self):
        model = make_model()
        too_long = torch.zeros((1, 5), dtype=torch.long)

        with self.assertRaisesRegex(AssertionError, "超过 block_size"):
            model(too_long)

    def test_generate_shape_large_top_k_and_fixed_seed(self):
        model = make_model().eval()
        prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)

        torch.manual_seed(123)
        first = model.generate(prompt, max_new_tokens=5, temperature=0.8, top_k=100)
        torch.manual_seed(123)
        second = model.generate(prompt, max_new_tokens=5, temperature=0.8, top_k=100)

        self.assertEqual(first.shape, (1, 8))
        self.assertTrue(torch.equal(first[:, :3], prompt))
        self.assertTrue(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main()
