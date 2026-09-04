from __future__ import annotations

import unittest
from pathlib import Path

import yaml


REPO = Path(__file__).resolve().parents[1]


class Qwen35TransferConfigTest(unittest.TestCase):
    def test_transfer_variant_only_changes_initialization_and_run_id(self) -> None:
        config_dir = REPO / "starVLA" / "config" / "training"
        base = yaml.safe_load((config_dir / "train_robotwin_qwen35_0p8b.yaml").read_text())
        transfer = yaml.safe_load((config_dir / "train_robotwin_qwen35_0p8b_transfer.yaml").read_text())

        self.assertNotEqual(base.pop("run_id"), transfer.pop("run_id"))
        base_trainer = base["trainer"]
        transfer_trainer = transfer["trainer"]
        self.assertIsNone(base_trainer.pop("pretrained_checkpoint"))
        self.assertFalse(base_trainer.pop("load_pretrained_policy_flow"))
        self.assertEqual(
            transfer_trainer.pop("pretrained_checkpoint"),
            "results/Checkpoints/migrations/robotwin_qwen35_0p8b_from_qwen3_2b/pytorch_model.pt",
        )
        self.assertTrue(transfer_trainer.pop("load_pretrained_policy_flow"))

        # The four-rank transfer job retains a large source checkpoint in host
        # memory during startup.  Disable pinned copies only for this variant;
        # this is an I/O setting and must be the sole non-initialization change.
        self.assertNotIn("pin_memory", base["datasets"]["vla_data"])
        self.assertFalse(transfer["datasets"]["vla_data"].pop("pin_memory"))
        self.assertEqual(base, transfer)


if __name__ == "__main__":
    unittest.main()
