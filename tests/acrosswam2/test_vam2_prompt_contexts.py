from __future__ import annotations

import pytest

from tools.acrosswam2.prepare_robotwin_vam2_text_prompts import build_prompt_map
from tools.acrosswam2.train_vam2_robotwin_conditioned import SOURCE, patched_source


def test_prompt_map_uses_exact_clip_instruction_and_reserved_null() -> None:
    prompts = build_prompt_map([
        {"clip_id": "rt00002s00010", "task": "lift the red block", "domain": "robotwin"},
        {"clip_id": "rt00001s00011", "task": "place the blue block", "domain": "robotwin"},
    ])
    assert list(prompts) == ["null", "rt00001s00011", "rt00002s00010"]
    assert prompts["null"] == ""
    assert prompts["rt00002s00010"] == "lift the red block"


def test_prompt_map_rejects_duplicate_or_missing_clip_instruction() -> None:
    with pytest.raises(ValueError, match="duplicate clip_id"):
        build_prompt_map([
            {"clip_id": "clip", "task": "one"},
            {"clip_id": "clip", "task": "two"},
        ])
    with pytest.raises(ValueError, match="missing task"):
        build_prompt_map([{"clip_id": "clip", "task": " "}])


def test_conditioned_trainer_supports_per_clip_contexts_without_changing_pin() -> None:
    source = SOURCE.read_text(encoding="utf-8")
    patched = patched_source(source)
    compile(patched, str(SOURCE), "exec")
    assert '--context-key-field' in patched
    assert 'contexts[record[args.context_key_field]]' in patched
    assert '"context_key_field": args.context_key_field' in patched
