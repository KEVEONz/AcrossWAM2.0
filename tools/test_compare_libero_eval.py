from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from compare_libero_eval import EpisodeKey, compare_suite, exact_mcnemar_p, load_suite, pooled_comparison


class CompareLiberoEvalTest(unittest.TestCase):
    def test_exact_mcnemar(self) -> None:
        self.assertEqual(exact_mcnemar_p(0, 0), 1.0)
        self.assertEqual(exact_mcnemar_p(3, 0), 0.25)
        self.assertEqual(exact_mcnemar_p(0, 3), 0.25)

    def test_compare_and_pool(self) -> None:
        a = {
            EpisodeKey("suite", 0, "task", 0): True,
            EpisodeKey("suite", 0, "task", 1): True,
            EpisodeKey("suite", 0, "task", 2): False,
        }
        b = {
            EpisodeKey("suite", 0, "task", 0): True,
            EpisodeKey("suite", 0, "task", 1): False,
            EpisodeKey("suite", 0, "task", 2): True,
        }
        row, only_a, only_b = compare_suite("suite", a, b)
        self.assertEqual((only_a, only_b), (0, 0))
        self.assertEqual(row.success_a, 2)
        self.assertEqual(row.success_b, 2)
        self.assertEqual((row.a_only, row.b_only), (1, 1))
        self.assertEqual(row.mcnemar_p, 1.0)
        pooled = pooled_comparison([row, row])
        self.assertEqual(pooled.paired_episodes, 6)
        self.assertEqual((pooled.a_only, pooled.b_only), (2, 2))

    def test_load_suite_rejects_duplicate_episode(self) -> None:
        record = {
            "task_id": 0,
            "task_name": "task",
            "episode_idx": 0,
            "success": True,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suites" / "suite"
            path.mkdir(parents=True)
            (path / "episodes.jsonl").write_text(
                json.dumps(record) + "\n" + json.dumps(record) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate episode"):
                load_suite(Path(tmp), "suite")


if __name__ == "__main__":
    unittest.main()
