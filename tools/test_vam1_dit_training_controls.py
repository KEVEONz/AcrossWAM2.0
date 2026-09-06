#!/usr/bin/env python3
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "vam1_dit"))

from common import apply_text_dropout, condition_permutation  # noqa: E402
from train_with_validation import (  # noqa: E402
    capture_rng_state,
    restore_rng_state,
    validation_best,
)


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

    def test_rng_state_round_trip(self):
        torch.manual_seed(123)
        state = capture_rng_state()
        expected = torch.rand(5)
        self.assertTrue(restore_rng_state(state))
        self.assertTrue(torch.equal(torch.rand(5), expected))

    def test_validation_best_ignores_training_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            events = Path(directory) / "events.jsonl"
            events.write_text(
                '{"type":"validation","step":10,"correct":0.5,"text_gate_pass":false}\n'
                '{"type":"train","step":20,"loss":0.1}\n'
                '{"type":"validation","step":30,"correct":0.4,"text_gate_pass":true}\n',
                encoding="utf-8",
            )
            step, score, metrics = validation_best(events)
            self.assertEqual(step, 30)
            self.assertEqual(score, 0.4)
            self.assertTrue(metrics["text_gate_pass"])


if __name__ == "__main__":
    unittest.main()
