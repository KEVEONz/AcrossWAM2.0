from __future__ import annotations

import json

import pytest

from examples.LIBERO.eval_files.counterfactual_language import (
    CounterfactualModelClient,
    LanguageCounterfactual,
    build_manifest,
)
from tools.acrosswam2.freeze_language_manifest import extract_tasks


TASKS = [(0, "fold the towel"), (1, "open the drawer"), (2, "pick up the bowl")]


def _manifest(tmp_path):
    path = tmp_path / "language.json"
    path.write_text(json.dumps(build_manifest("libero_10", TASKS)), encoding="utf-8")
    return path


class FakeClient:
    def __init__(self):
        self.reset_text = None
        self.examples = None
        self.closed = False

    def reset(self, task_description, **kwargs):
        self.reset_text = task_description

    def step(self, example, **kwargs):
        self.examples = [example]
        return {"raw_action": "unchanged"}

    def step_batch(self, examples, **kwargs):
        self.examples = examples
        return [{"raw_action": "unchanged"} for _ in examples]

    def close(self):
        self.closed = True


def test_manifest_derangement_and_client_changes_only_policy_text(tmp_path):
    path = _manifest(tmp_path)
    spec = LanguageCounterfactual.load(arm="shuffled", suite="libero_10", manifest_path=str(path))
    spec.validate_suite(TASKS)
    base = FakeClient()
    client = CounterfactualModelClient(base, spec)
    client.reset("fold the towel", slot_key=3)
    assert base.reset_text == "open the drawer"
    original = {"lang": "fold the towel", "state": object(), "primary_image": object()}
    client.step(original)
    assert original["lang"] == "fold the towel"
    assert base.examples[0]["lang"] == "open the drawer"
    assert base.examples[0]["state"] is original["state"]
    client.step_batch([original, {**original, "lang": "open the drawer"}])
    assert [item["lang"] for item in base.examples] == ["open the drawer", "pick up the bowl"]
    client.close()
    assert base.closed


def test_zero_arm_sends_empty_instruction_and_keeps_task_identity(tmp_path):
    spec = LanguageCounterfactual.load(arm="zero", suite="libero_10", manifest_path=str(_manifest(tmp_path)))
    base = FakeClient()
    client = CounterfactualModelClient(base, spec)
    client.reset("fold the towel")
    client.step({"lang": "fold the towel", "state": 7})
    assert base.reset_text == ""
    assert base.examples[0] == {"lang": "", "state": 7}


def test_manifest_rejects_mutation_or_suite_mismatch(tmp_path):
    path = _manifest(tmp_path)
    payload = json.loads(path.read_text())
    payload["tasks"][0]["shuffled"] = payload["tasks"][0]["correct"]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="derangement"):
        LanguageCounterfactual.load(arm="shuffled", suite="libero_10", manifest_path=str(path))
    path = _manifest(tmp_path)
    with pytest.raises(ValueError, match="schema/suite"):
        LanguageCounterfactual.load(arm="shuffled", suite="libero_spatial", manifest_path=str(path))
    spec = LanguageCounterfactual.load(arm="correct", suite="libero_10", manifest_path=str(path))
    with pytest.raises(ValueError, match="differ"):
        spec.validate_suite([(0, "wrong"), *TASKS[1:]])


def test_manifest_generator_reads_only_public_task_descriptions(tmp_path):
    episodes = tmp_path / "episodes.jsonl"
    rows = [
        {"task_id": 0, "task_description": "fold the towel", "success": False},
        {"task_id": 0, "task_description": "fold the towel", "success": True},
        {"task_id": 1, "task_description": "open the drawer", "success": False},
    ]
    episodes.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert extract_tasks(episodes) == TASKS[:2]
    assert build_manifest("suite", extract_tasks(episodes))["tasks"][0]["shuffled"] == "open the drawer"
