"""Frozen, task-level language counterfactuals for paired LIBERO rollouts."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


SCHEMA = "acrosswam2-language-counterfactual/1.0"
ARMS = frozenset({"correct", "shuffled", "zero"})


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest(suite: str, task_descriptions: Iterable[tuple[int, str]]) -> dict[str, Any]:
    """Deterministic cyclic derangement; never reads rollout outcomes."""
    tasks = sorted((int(task_id), str(text)) for task_id, text in task_descriptions)
    if len(tasks) < 2 or len({task_id for task_id, _ in tasks}) != len(tasks):
        raise ValueError("language counterfactual requires >=2 unique task IDs")
    texts = [text for _, text in tasks]
    if any(not text for text in texts) or len(set(texts)) != len(texts):
        raise ValueError("task instructions must be nonempty and unique")
    return {
        "schema_version": SCHEMA,
        "suite": str(suite),
        "mapping_rule": "cyclic-next-task-id",
        "tasks": [
            {"task_id": task_id, "correct": text, "shuffled": texts[(index + 1) % len(texts)]}
            for index, (task_id, text) in enumerate(tasks)
        ],
    }


@dataclass(frozen=True)
class LanguageCounterfactual:
    arm: str
    suite: str
    mapping: Mapping[str, str]
    manifest_path: str | None
    manifest_sha256: str | None
    task_rows: tuple[tuple[int, str], ...] = ()

    @classmethod
    def load(cls, *, arm: str, suite: str, manifest_path: str | None) -> "LanguageCounterfactual":
        if arm not in ARMS:
            raise ValueError(f"unsupported language arm: {arm}")
        if manifest_path is None:
            if arm != "correct":
                raise ValueError(f"{arm} arm requires a frozen language manifest")
            return cls(arm=arm, suite=suite, mapping={}, manifest_path=None, manifest_sha256=None)
        path = Path(manifest_path).expanduser().resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != SCHEMA or payload.get("suite") != suite:
            raise ValueError("language manifest schema/suite mismatch")
        rows = payload.get("tasks")
        if not isinstance(rows, list) or len(rows) < 2:
            raise ValueError("language manifest requires >=2 task entries")
        ids = [int(row["task_id"]) for row in rows]
        correct = [str(row["correct"]) for row in rows]
        shuffled = [str(row["shuffled"]) for row in rows]
        if len(set(ids)) != len(ids) or len(set(correct)) != len(correct) or any(not text for text in correct):
            raise ValueError("language manifest has duplicate/empty task identities")
        if set(shuffled) != set(correct) or any(a == b for a, b in zip(correct, shuffled)):
            raise ValueError("shuffled instructions must be a complete derangement")
        expected = build_manifest(suite, zip(ids, correct))
        if payload != expected:
            raise ValueError("language manifest differs from frozen cyclic mapping rule")
        return cls(
            arm=arm,
            suite=suite,
            mapping=dict(zip(correct, shuffled)),
            manifest_path=str(path),
            manifest_sha256=_digest(path),
            task_rows=tuple(sorted(zip(ids, correct))),
        )

    def validate_suite(self, task_descriptions: Iterable[tuple[int, str]]) -> None:
        if self.manifest_path is None:
            return
        actual = tuple(sorted((int(task_id), str(text)) for task_id, text in task_descriptions))
        if actual != self.task_rows:
            raise ValueError("language manifest task descriptions differ from current LIBERO suite")

    def apply(self, correct_instruction: str) -> str:
        instruction = str(correct_instruction)
        if self.manifest_path is not None and instruction not in self.mapping:
            raise ValueError("task instruction absent from frozen language manifest")
        if self.arm == "correct":
            return instruction
        if self.arm == "shuffled":
            return self.mapping[instruction]
        return ""  # zero text; no task-language bytes enter the policy request


class CounterfactualModelClient:
    """Transforms only policy input text while preserving environment and outputs."""

    def __init__(self, base: Any, spec: LanguageCounterfactual) -> None:
        self.base = base
        self.spec = spec

    def reset(self, task_description: str, **kwargs: Any) -> Any:
        return self.base.reset(task_description=self.spec.apply(task_description), **kwargs)

    def step(self, example: Mapping[str, Any], **kwargs: Any) -> Any:
        modified = dict(example)
        modified["lang"] = self.spec.apply(str(example["lang"]))
        return self.base.step(example=modified, **kwargs)

    def step_batch(self, examples: Iterable[Mapping[str, Any]], **kwargs: Any) -> Any:
        modified = []
        for example in examples:
            row = dict(example)
            row["lang"] = self.spec.apply(str(example["lang"]))
            modified.append(row)
        return self.base.step_batch(modified, **kwargs)

    def close(self) -> Any:
        return self.base.close()


__all__ = ["ARMS", "SCHEMA", "CounterfactualModelClient", "LanguageCounterfactual", "build_manifest"]
