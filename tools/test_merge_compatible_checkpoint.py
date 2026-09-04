from __future__ import annotations

import unittest

import torch

from merge_compatible_checkpoint import merge_state_dicts


class MergeCompatibleCheckpointTest(unittest.TestCase):
    def test_only_selected_shape_compatible_tensors_are_transferred(self) -> None:
        donor = {
            "policy_backend.flow.good": torch.ones(2),
            "policy_backend.flow.bad_shape": torch.ones(3),
            "policy_backend.vlm.keep_target": torch.ones(2),
            "policy_backend.lam.decoder.good": torch.full((2,), 2.0),
            "unselected": torch.ones(2),
        }
        recipient = {
            "policy_backend.flow.good": torch.zeros(2),
            "policy_backend.flow.bad_shape": torch.zeros(4),
            "policy_backend.vlm.keep_target": torch.zeros(2),
            "policy_backend.lam.decoder.good": torch.zeros(2),
            "unselected": torch.zeros(2),
        }

        merged, report = merge_state_dicts(
            donor,
            recipient,
            ("policy_backend.flow.", "policy_backend.lam.decoder."),
        )

        self.assertTrue(torch.equal(merged["policy_backend.flow.good"], torch.ones(2)))
        self.assertTrue(torch.equal(merged["policy_backend.lam.decoder.good"], torch.full((2,), 2.0)))
        self.assertTrue(torch.equal(merged["policy_backend.flow.bad_shape"], torch.zeros(4)))
        self.assertTrue(torch.equal(merged["policy_backend.vlm.keep_target"], torch.zeros(2)))
        self.assertTrue(torch.equal(merged["unselected"], torch.zeros(2)))
        self.assertEqual(report["transferred_tensor_count"], 2)
        self.assertEqual(report["shape_mismatch_count"], 1)


if __name__ == "__main__":
    unittest.main()
