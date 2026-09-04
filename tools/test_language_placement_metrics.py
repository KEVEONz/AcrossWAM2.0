from __future__ import annotations

import unittest

from language_placement_metrics import fisher_exact_two_sided, score, task_instruction_side, wilson


class LanguagePlacementMetricsTest(unittest.TestCase):
    def test_instruction_side(self) -> None:
        self.assertEqual(task_instruction_side("place_a2b_left", "correct"), "left")
        self.assertEqual(task_instruction_side("place_a2b_left", "mirrored"), "right")
        self.assertEqual(task_instruction_side("place_a2b_right", "mirrored"), "left")

    def test_score_separates_adherence_and_collapse(self) -> None:
        episodes = {
            # Y alignment defines completion even when the stricter evaluator
            # band is false and side was therefore left null.
            1: {"placement": {"placed_in_band": False, "side": None, "dx": 0.3, "dy": 0.02}},
            2: {"placement": {"placed_in_band": True, "side": "left", "dx": -0.1, "dy": 0.01}},
            3: {"placement": {"placed_in_band": True, "side": None, "dx": 0.1, "dy": 0.08}},
            4: {"placement": None},
        }
        row = score("baseline", "place_a2b_left", episodes, "mirrored")
        self.assertEqual((row.total, row.completed, row.followed, row.collapse), (4, 2, 1, 2))
        self.assertEqual(row.conditional_adherence, 0.5)
        self.assertEqual(row.collapse_rate, 0.5)

    def test_fisher_exact_reference_table(self) -> None:
        # Canonical scipy.stats.fisher_exact two-sided example.
        self.assertAlmostEqual(fisher_exact_two_sided(1, 9, 11, 3), 0.002759456, places=8)

    def test_wilson_bounds(self) -> None:
        low, high = wilson(5, 10)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        self.assertEqual(wilson(0, 0), (0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
