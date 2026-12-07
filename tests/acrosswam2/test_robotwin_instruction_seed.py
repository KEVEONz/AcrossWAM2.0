from __future__ import annotations

import random
from pathlib import Path

import pytest

from examples.Robotwin.eval_files.robotwin_batch_bridge import _select_instruction


INSTRUCTION_UTILS = Path('/data/models/robotwin/RoboTwin_protocol/description/utils')


@pytest.mark.skipif(
    not (INSTRUCTION_UTILS / 'generate_episode_instructions.py').is_file(),
    reason='RoboTwin instruction generator is not installed on this host',
)
def test_episode_seed_fixes_instruction_without_consuming_global_random(monkeypatch):
    monkeypatch.syspath_prepend(str(INSTRUCTION_UTILS))
    monkeypatch.delenv('ROBOTWIN_INSTRUCTION_OVERRIDE', raising=False)
    monkeypatch.delenv('ROBOTWIN_INSTRUCTION_POOL_JSON', raising=False)
    original_state = random.getstate()
    try:
        selected = []
        for unrelated_seed in range(10):
            random.seed(unrelated_seed)
            state = random.getstate()
            selected.append(_select_instruction(
                task_name='grab_roller', instruction_type='seen',
                episode_info={'{A}': '102_roller/base0'}, seed=100000,
            ))
            assert random.getstate() == state
        assert selected[0]
        assert len(set(selected)) == 1
    finally:
        random.setstate(original_state)
