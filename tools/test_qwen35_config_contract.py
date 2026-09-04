from __future__ import annotations

import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
ALLOWED_DIFFS = {
    "run_id",
    "framework.qwenvl.base_vlm",
    "framework.action_model.flow_cfg.vlm_dim",
    "trainer.freeze.keep_llm_first_n_layers",
    "trainer.freeze.freeze_embedding",
    "trainer.pretrained_checkpoint",
    "trainer.load_pretrained_policy_flow",
}


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def flatten(value, prefix: str = "") -> dict[str, object]:
    if isinstance(value, dict):
        flat: dict[str, object] = {}
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            flat.update(flatten(item, path))
        return flat
    return {prefix: value}


class Qwen35ConfigContractTest(unittest.TestCase):
    def assert_attribution_preserved(self, baseline_name: str, variant_name: str) -> None:
        config_dir = REPO / "starVLA" / "config" / "training"
        baseline = flatten(load_yaml(config_dir / baseline_name))
        variant = flatten(load_yaml(config_dir / variant_name))
        changed = {
            key
            for key in set(baseline) | set(variant)
            if baseline.get(key, object()) != variant.get(key, object())
        }
        self.assertEqual(changed, ALLOWED_DIFFS)
        self.assertEqual(variant["framework.qwenvl.base_vlm"], "results/Checkpoints/qwen35_0p8b_weights")
        self.assertEqual(variant["framework.action_model.flow_cfg.vlm_dim"], 1024)
        self.assertFalse(variant["trainer.freeze.freeze_embedding"])
        self.assertIsNone(variant["trainer.pretrained_checkpoint"])
        self.assertFalse(variant["trainer.load_pretrained_policy_flow"])
        self.assertNotIn("trainer.freeze.keep_llm_first_n_layers", variant)

    def test_libero_contract(self) -> None:
        self.assert_attribution_preserved("train_libero.yaml", "train_libero_qwen35_0p8b.yaml")

    def test_robotwin_contract(self) -> None:
        self.assert_attribution_preserved("train_robotwin.yaml", "train_robotwin_qwen35_0p8b.yaml")


if __name__ == "__main__":
    unittest.main()
