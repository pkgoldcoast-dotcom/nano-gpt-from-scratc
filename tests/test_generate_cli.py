import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest import mock

import main


class GenerateCommandTests(unittest.TestCase):
    def test_missing_checkpoint_argument_is_rejected(self):
        with (
            mock.patch.object(sys, "argv", ["main.py"]),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            main.cmd_generate()

        self.assertEqual(error.exception.code, 2)

    def test_invalid_checkpoint_path_is_rejected(self):
        missing_path = os.path.join("missing", "checkpoint.pt")
        with (
            mock.patch.object(
                sys, "argv", ["main.py", "--checkpoint", missing_path]
            ),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            main.cmd_generate()

        self.assertEqual(error.exception.code, 2)

    def test_explicit_valid_checkpoint_is_passed_to_sample(self):
        with tempfile.TemporaryDirectory() as run_dir:
            checkpoint_path = os.path.join(run_dir, "checkpoint.pt")
            with open(checkpoint_path, "wb"):
                pass

            arguments = [
                "main.py",
                "--checkpoint",
                checkpoint_path,
                "--prompt",
                "TEST:",
                "--max_tokens",
                "3",
                "--temperature",
                "0.7",
                "--top_k",
                "5",
                "--seed",
                "9",
            ]
            with (
                mock.patch.object(sys, "argv", arguments),
                mock.patch("generate.sample") as sample,
            ):
                main.cmd_generate()

            sample.assert_called_once_with(
                checkpoint_path,
                "TEST:",
                3,
                temperatures=[0.7],
                top_k=5,
                seed=9,
            )


if __name__ == "__main__":
    unittest.main()
