from __future__ import annotations

import pytest

from tools.acrosswam2.create_libero_init_state_manifest import (
    make_schedule,
    validate_reference_rows,
)


def _tasks():
    return [
        {
            "task_id": 0,
            "task_name": "task_a",
            "task_description": "do a",
            "init_state_count": 2,
        },
        {
            "task_id": 1,
            "task_name": "task_b",
            "task_description": "do b",
            "init_state_count": 3,
        },
    ]


def test_schedule_uses_deterministic_modulo_and_task_order():
    schedule = make_schedule(_tasks(), 4)
    assert [(row["task_id"], row["episode_idx"], row["init_state_idx"]) for row in schedule] == [
        (0, 0, 0), (0, 1, 1), (0, 2, 0), (0, 3, 1),
        (1, 0, 0), (1, 1, 1), (1, 2, 2), (1, 3, 0),
    ]


def test_reference_rows_must_match_all_task_episode_keys_and_text():
    planned = make_schedule(_tasks(), 2)
    validate_reference_rows(planned, _tasks(), 2)
    wrong_text = [dict(row) for row in planned]
    wrong_text[0]["task_description"] = "wrong instruction"
    with pytest.raises(ValueError, match="description mismatch"):
        validate_reference_rows(wrong_text, _tasks(), 2)


def test_reference_rows_reject_duplicate_or_incomplete_keys():
    planned = make_schedule(_tasks(), 2)
    with pytest.raises(ValueError, match="duplicate"):
        validate_reference_rows(planned[:1] + [planned[0]] + planned[2:], _tasks(), 2)
    with pytest.raises(ValueError, match="expected"):
        validate_reference_rows(planned[:-1], _tasks(), 2)
