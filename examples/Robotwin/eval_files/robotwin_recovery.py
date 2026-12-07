"""Durable progress and strict single-slot episode recovery for RoboTwin.

Infrastructure retries keep completed outcomes and retry the interrupted seed.
They never fabricate a failed policy episode or silently skip an accepted seed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any


def atomic_json(path: Path, payload: dict, *, durable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, default=str)
            handle.write("\n")
            handle.flush()
            if durable:
                os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


CONTRACT_KEYS = (
    "task_name", "task_config", "ckpt_setting", "policy_name", "seed",
    "instruction_type", "policy_ckpt_path", "unnorm_key", "replan_steps",
    "action_ensemble", "action_ensemble_alpha", "left_arm_dim", "right_arm_dim",
    "resolved_robotwin_mode", "resolved_env_action_type", "resolved_replan_steps",
    "resolved_action_ensemble", "resolved_action_ensemble_alpha",
    "skip_get_obs_within_replan", "action_reorder", "lang_cfg_guidance_scale",
)


def evaluation_contract(args: dict, num_slots: int) -> dict:
    contract = {key: args.get(key) for key in CONTRACT_KEYS}
    if contract["policy_ckpt_path"]:
        contract["policy_ckpt_path"] = str(Path(contract["policy_ckpt_path"]).resolve())
    contract["num_slots"] = int(num_slots)
    contract["instruction_override"] = os.getenv("ROBOTWIN_INSTRUCTION_OVERRIDE") or None
    pool = os.getenv("ROBOTWIN_INSTRUCTION_POOL_JSON") or None
    contract["instruction_pool_sha256"] = hashlib.sha256(Path(pool).read_bytes()).hexdigest() if pool else None
    contract["world_gate_override"] = os.getenv("ACROSSWAM2_WORLD_GATE_OVERRIDE") or None
    if os.getenv("ROBOTWIN_DETERMINISTIC_FLOW_SAMPLING", "0") == "1":
        contract["flow_sampling"] = "episode_seed_query_index_v1"
    return contract


def validate_episode_records(records: Any, test_num: int) -> list[dict]:
    if not isinstance(records, list) or len(records) > test_num:
        raise ValueError("Invalid completed episode count in recovery state")
    ids, seeds = set(), set()
    for row in records:
        if not isinstance(row, dict) or not isinstance(row.get("success"), bool):
            raise ValueError("Recovery episodes require explicit boolean outcomes")
        eid, seed = int(row["episode_id"]), int(row["seed"])
        if eid < 0 or eid in ids or seed in seeds or int(row.get("steps", -1)) < 0:
            raise ValueError("Duplicate or invalid recovery episode/seed")
        ids.add(eid)
        seeds.add(seed)
    return sorted(records, key=lambda row: int(row["episode_id"]))


@dataclass
class EpisodeResume:
    episodes: list[dict] = field(default_factory=list)
    next_seed: int = 100000
    next_episode_id: int = 0
    retry_seed: int | None = None
    retry_episode_id: int | None = None
    retry_accepted: bool = False
    elapsed_sec: float = 0.0
    perf_counters: dict = field(default_factory=dict)
    legacy_import: bool = False


def load_episode_resume(save_dir: Path, args: dict, *, num_slots: int, test_num: int, enabled: bool) -> EpisodeResume:
    start_seed = 100000 * (1 + int(args.get("seed", 0)))
    fresh = EpisodeResume(next_seed=start_seed)
    if not enabled:
        return fresh
    journal_path = save_dir / "recovery_state.json"
    partial_path = save_dir / "partial_episodes.json"
    if not journal_path.exists() and not partial_path.exists():
        return fresh
    if num_slots != 1:
        raise ValueError("Episode resume currently requires one slot; cannot guess multi-slot seed order")
    contract = evaluation_contract(args, num_slots)
    journal = json.loads(journal_path.read_text()) if journal_path.exists() else None
    if journal is not None:
        if journal.get("schema") != "robotwin-recovery/1" or journal.get("contract") != contract:
            raise ValueError("Recovery evaluation contract differs; refusing to mix outcomes")
        records = validate_episode_records(journal.get("episodes"), test_num)
    else:
        meta = json.loads((save_dir / "meta.json").read_text())
        old_args = meta["usr_args"]
        if evaluation_contract(old_args, int(meta["num_slots"])) != contract:
            raise ValueError("Legacy recovery evaluation contract differs")
        for key, env_name in (("instruction_override", "ROBOTWIN_INSTRUCTION_OVERRIDE"), ("instruction_pool_json", "ROBOTWIN_INSTRUCTION_POOL_JSON")):
            if (meta.get(key) or None) != (os.getenv(env_name) or None):
                raise ValueError("Legacy instruction configuration differs")
        records = []
    if partial_path.exists():
        partial = json.loads(partial_path.read_text())
        if partial.get("task_name") != args["task_name"]:
            raise ValueError("Recovery task identity differs")
        partial_records = validate_episode_records(partial.get("episodes"), test_num)
        if int(partial.get("completed", -1)) != len(partial_records) or int(partial.get("successes", -1)) != sum(r["success"] for r in partial_records):
            raise ValueError("Recovery partial counters disagree with episodes")
        shared = min(len(records), len(partial_records))
        if records[:shared] != partial_records[:shared]:
            raise ValueError("Recovery journal and partial outcomes disagree")
        if len(partial_records) > len(records):
            records = partial_records
    result = EpisodeResume(episodes=records, legacy_import=journal is None)
    result.next_episode_id = max((int(r["episode_id"]) for r in records), default=-1) + 1
    result.next_seed = max((int(r["seed"]) for r in records), default=start_seed - 1) + 1
    source = journal
    if source is None and len(records) < test_num:
        hint_path = save_dir / "recovery_seed_hint.json"
        if not hint_path.exists():
            raise ValueError("Legacy partial resume needs an audited interrupted-seed hint")
        source = json.loads(hint_path.read_text())
        if source.get("task_name") != args["task_name"]:
            raise ValueError("Interrupted-seed hint belongs to another task")
    if source:
        result.elapsed_sec = float(source.get("elapsed_sec", 0))
        result.perf_counters = dict(source.get("perf_counters", {}))
        result.legacy_import = result.legacy_import or bool(source.get("legacy_import", False))
        result.next_seed = max(result.next_seed, int(source.get("next_seed", result.next_seed)))
        result.next_episode_id = max(result.next_episode_id, int(source.get("next_episode_id", result.next_episode_id)))
        slot = source.get("slots", {}).get("0", source.get("interrupted", {}))
        candidate_seed = slot.get("seed")
        if candidate_seed is not None and int(candidate_seed) not in {int(r["seed"]) for r in records}:
            result.retry_seed = int(candidate_seed)
            result.retry_accepted = bool(slot.get("accepted", slot.get("mode") != "seeking"))
            if slot.get("episode_id") is not None:
                result.retry_episode_id = int(slot["episode_id"])
                if result.retry_episode_id in {int(r["episode_id"]) for r in records}:
                    raise ValueError("Interrupted recovery episode ID is already completed")
            result.next_seed = max(result.next_seed, result.retry_seed + 1)
    return result


class ProgressJournal:
    def __init__(self, save_dir: Path, contract: dict, *, prior_elapsed: float = 0.0):
        self.save_dir = save_dir
        self.contract = contract
        self.started_at = time.monotonic()
        self.prior_elapsed = prior_elapsed
        self.sequence = 0
        self.phase_started: dict[int, float] = {}
        self.phase_seconds: dict[str, float] = {}
        self.slots: dict[str, dict] = {}

    def command(self, slot_id: int, message: dict, state: dict) -> None:
        cmd = message["cmd"]
        previous = self.slots.get(str(slot_id), {})
        mode = {"try_seed": "seeking", "accept_candidate": "starting", "get_observation": "waiting_obs", "action": "running", "shutdown": "stopping"}.get(cmd, cmd)
        self.slots[str(slot_id)] = {
            "mode": mode, "seed": message.get("seed", previous.get("seed")),
            "episode_id": message.get("episode_id", None if cmd == "try_seed" else previous.get("episode_id")),
            "accepted": cmd == "accept_candidate" or (cmd != "try_seed" and previous.get("accepted", False)),
        }
        self.phase_started[slot_id] = time.monotonic()
        self.write(state)

    def received(self, slot_id: int) -> None:
        began = self.phase_started.pop(slot_id, None)
        if began is not None:
            phase = self.slots.get(str(slot_id), {}).get("mode", "unknown")
            self.phase_seconds[phase] = self.phase_seconds.get(phase, 0.0) + time.monotonic() - began

    def stage(self, slot_id: int, stage: str, state: dict) -> None:
        self.slots.setdefault(str(slot_id), {})["mode"] = stage
        self.phase_started[slot_id] = time.monotonic()
        self.write(state)

    def write(self, state: dict, *, durable: bool = False) -> None:
        self.sequence += 1
        atomic_json(self.save_dir / "recovery_state.json", {
            "schema": "robotwin-recovery/1", "contract": self.contract,
            "updated_at_unix": time.time(), "sequence": self.sequence,
            "slots": self.slots, "phase_seconds": self.phase_seconds,
            "elapsed_sec": self.prior_elapsed + time.monotonic() - self.started_at,
            **state,
        }, durable=durable)


def read_progress(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text())
        if payload.get("schema") != "robotwin-recovery/1":
            return None
        return payload
    except (OSError, ValueError, TypeError):
        return None


class EvaluationInfrastructureError(RuntimeError):
    """A retryable infrastructure failure, never a policy outcome."""
