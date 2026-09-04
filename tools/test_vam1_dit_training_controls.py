#!/usr/bin/env python3
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "vam1_dit"))

from common import apply_text_dropout, condition_permutation  # noqa: E402


class TrainingControlTest(unittest.TestCase):
    def test_global_permutation_has_no_fixed_points(self):
        permutation = condition_permutation(17)
        self.assertEqual(sorted(permutation.tolist()), list(range(17)))
        self.assertFalse(torch.any(permutation == torch.arange(17)))

    def test_text_dropout_replaces_whole_rows_with_zero(self):
        text = torch.arange(12, dtype=torch.float32).reshape(4, 3) + 1
        output, dropped = apply_text_dropout(
            text, 0.5, random_values=torch.tensor([0.1, 0.8, 0.2, 0.9])
        )
        self.assertEqual(dropped.tolist(), [True, False, True, False])
        self.assertTrue(torch.equal(output[0], torch.zeros(3)))
        self.assertTrue(torch.equal(output[2], torch.zeros(3)))
        self.assertTrue(torch.equal(output[1], text[1]))
        self.assertTrue(torch.equal(output[3], text[3]))

    def test_invalid_dropout_is_rejected(self):
        with self.assertRaises(ValueError):
            apply_text_dropout(torch.ones(2, 3), 1.0)


if __name__ == "__main__":
    unittest.main()

