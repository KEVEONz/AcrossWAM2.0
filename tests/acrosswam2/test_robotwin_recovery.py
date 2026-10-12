from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from examples.Robotwin.eval_files import batched_eval_runner as runner
from examples.Robotwin.eval_files.robotwin_recovery import (
    EvaluationInfrastructureError, ProgressJournal, atomic_json,
    evaluation_contract, load_episode_resume,
)


def args():
    return {"task_name": "grab_roller", "task_config": "demo_randomized", "seed": 0,
            "policy_name": "model2robotwin_interface", "ckpt_setting": "benchmark_demo_randomized",
            "policy_ckpt_path": "/tmp/model.pt", "replan_steps": 12, "instruction_type": "seen"}


def episode(eid=0, seed=100003):
    return {"slot_id": 0, "episode_id": eid, "seed": seed, "success": True, "steps": 42}


def state(records, next_seed=100005):
    return {"episodes": records, "next_seed": next_seed, "next_episode_id": len(records) + 1, "perf_counters": {}}


def test_recovery_preserves_completed_outcomes_and_interrupted_seed(tmp_path):
    j = ProgressJournal(tmp_path, evaluation_contract(args(), 1))
    records = [episode()]
    j.command(0, {"cmd": "try_seed", "seed": 100004}, state(records))
    j.command(0, {"cmd": "accept_candidate", "episode_id": 1}, state(records))
    j.command(0, {"cmd": "get_observation", "seed": 100004}, state(records))
    recovered = load_episode_resume(tmp_path, args(), num_slots=1, test_num=50, enabled=True)
    assert recovered.episodes == records
    assert (recovered.retry_seed, recovered.retry_episode_id, recovered.retry_accepted) == (100004, 1, True)
    assert recovered.next_seed == 100005


def test_dedicated_worker_claims_failed_task_without_exposing_it_to_other_workers(tmp_path):
    runner.initialize_task_scheduler(tmp_path, ['normal_task'])
    with runner.locked_task_scheduler_state(tmp_path) as scheduler:
        scheduler['failed']['stalled_task'] = {'status': 'failed', 'exit_code': 75}
    claimed = runner.claim_next_task(tmp_path, worker_index=5, lease_timeout_sec=600,
                                    preferred_tasks=['stalled_task'])
    assert claimed == 'stalled_task'
    scheduler = json.loads((tmp_path / '.task_scheduler.json').read_text())
    assert scheduler['pending'] == ['normal_task']
    assert scheduler['in_progress']['stalled_task']['worker_index'] == 5
    assert 'stalled_task' not in scheduler['failed']
    assert runner.claim_next_task(tmp_path, worker_index=2, lease_timeout_sec=600) == 'normal_task'


def test_new_candidate_does_not_inherit_previous_episode_id(tmp_path):
    j = ProgressJournal(tmp_path, evaluation_contract(args(), 1))
    records = [episode()]
    j.command(0, {"cmd": "accept_candidate", "seed": 100003, "episode_id": 0}, state(records))
    j.command(0, {"cmd": "try_seed", "seed": 100004}, state(records))
    recovered = load_episode_resume(tmp_path, args(), num_slots=1, test_num=50, enabled=True)
    assert recovered.retry_episode_id is None
    assert recovered.retry_accepted is False


@pytest.mark.parametrize("mutation", ["checkpoint", "replan", "duplicate_seed", "duplicate_id", "outcome_type", "partial_conflict"])
def test_recovery_rejects_mixed_contracts_or_corrupted_outcomes(tmp_path, mutation):
    current = args()
    records = [episode()]
    j = ProgressJournal(tmp_path, evaluation_contract(current, 1))
    if mutation == "duplicate_seed":
        records.append(episode(1))
    if mutation == "duplicate_id":
        records.append(episode(0, 100004))
    if mutation == "outcome_type":
        records[0]["success"] = "true"
    j.write(state(records))
    if mutation == "checkpoint":
        current["policy_ckpt_path"] = "/tmp/other.pt"
    if mutation == "replan":
        current["replan_steps"] = 6
    if mutation == "partial_conflict":
        atomic_json(tmp_path / "partial_episodes.json", {"task_name": "grab_roller", "completed": 1, "successes": 0, "episodes": [{**episode(), "success": False}]})
    with pytest.raises(ValueError):
        load_episode_resume(tmp_path, current, num_slots=1, test_num=50, enabled=True)


def test_partial_written_after_journal_keeps_the_newer_completed_episode(tmp_path):
    j = ProgressJournal(tmp_path, evaluation_contract(args(), 1))
    records = [episode()]
    j.command(0, {"cmd": "accept_candidate", "seed": 100004, "episode_id": 1}, state(records))
    extended = records + [episode(1, 100004)]
    atomic_json(tmp_path / "partial_episodes.json", {"task_name": "grab_roller", "completed": 2, "successes": 2, "episodes": extended})
    recovered = load_episode_resume(tmp_path, args(), num_slots=1, test_num=50, enabled=True)
    assert recovered.episodes == extended
    assert recovered.retry_seed is None


def test_legacy_resume_requires_audited_seed_hint(tmp_path):
    atomic_json(tmp_path / "meta.json", {"usr_args": args(), "num_slots": 1})
    atomic_json(tmp_path / "partial_episodes.json", {"task_name": "grab_roller", "completed": 1, "successes": 1, "episodes": [episode()]})
    with pytest.raises(ValueError, match="audited"):
        load_episode_resume(tmp_path, args(), num_slots=1, test_num=50, enabled=True)
    atomic_json(tmp_path / "recovery_seed_hint.json", {"task_name": "grab_roller", "next_seed": 100008,
                "interrupted": {"seed": 100007, "episode_id": 1, "accepted": True}})
    recovered = load_episode_resume(tmp_path, args(), num_slots=1, test_num=50, enabled=True)
    assert recovered.retry_seed == 100007 and recovered.legacy_import


def test_watchdog_detects_live_but_stalled_subprocess(tmp_path):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        began = time.monotonic()
        with pytest.raises(EvaluationInfrastructureError, match="No evaluation progress"):
            runner.wait_for_task_completion(proc, run_dir=tmp_path, task_name="grab_roller", worker_index=0,
                                            heartbeat_sec=1, stall_timeout_sec=.12, poll_sec=.02)
        assert time.monotonic() - began < 2
        assert not (tmp_path / "tasks/grab_roller/summary.json").exists()
    finally:
        runner.terminate_process(proc)


def test_watchdog_detects_dead_policy_server(tmp_path):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    server = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    server.wait(timeout=2)
    try:
        with pytest.raises(EvaluationInfrastructureError, match="Policy server exited"):
            runner.wait_for_task_completion(proc, run_dir=tmp_path, task_name="grab_roller", worker_index=0,
                                            heartbeat_sec=1, server_proc=server, poll_sec=.02)
    finally:
        runner.terminate_process(proc)


def test_watchdog_ignores_stale_progress_from_previous_attempt(tmp_path):
    path = tmp_path / "tasks/grab_roller/recovery_state.json"
    atomic_json(path, {"schema": "robotwin-recovery/1", "updated_at_unix": time.time() - 3600, "sequence": 999})
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        with pytest.raises(EvaluationInfrastructureError):
            runner.wait_for_task_completion(proc, run_dir=tmp_path, task_name="grab_roller", worker_index=0,
                                            heartbeat_sec=1, stall_timeout_sec=.12, poll_sec=.02)
    finally:
        runner.terminate_process(proc)


def test_bridge_fault_recovery_keeps_outcome_and_retries_same_seed(tmp_path, monkeypatch):
    from examples.Robotwin.eval_files import robotwin_batch_bridge as bridge

    faults = {"hang": True, "reject": False, "second_run": False}
    sent_seeds = []

    class Pipe:
        def __init__(self):
            self.messages = []
            self.eid = None
            self.seed = None

        def close(self):
            pass

        def send(self, cmd):
            kind = cmd["cmd"]
            if kind == "try_seed":
                self.seed = cmd["seed"]
                sent_seeds.append(self.seed)
                self.messages.append({"type": "candidate_invalid" if faults["reject"] else "candidate_valid", "seed": self.seed})
            elif kind == "accept_candidate":
                self.eid = cmd["episode_id"]
                self.messages.append({"type": "action_request", "episode_id": self.eid, "seed": self.seed, "instruction": "grab", "step": 0})
            elif kind == "get_observation":
                if faults["hang"] and self.eid == 1:
                    raise RuntimeError("injected renderer interruption")
                self.messages.append({"type": "observation_ready", "episode_id": self.eid, "seed": self.seed, "observation": {}})
            elif kind == "action":
                self.messages.append({"type": "episode_done", "episode_id": self.eid, "seed": self.seed, "steps": 1, "success": not faults["second_run"]})

        def recv(self):
            return self.messages.pop(0)

    class Process:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def join(self, **kwargs):
            pass

        def is_alive(self):
            return False

    class Context:
        def Process(self, **kwargs):
            return Process(**kwargs)

        def Pipe(self):
            return Pipe(), Pipe()

    class Model:
        env_action_type = "ee"

        def close(self):
            pass

        def reset(self, **kwargs):
            pass

        def needs_query(self, **kwargs):
            return True

        def build_example(self, *args):
            return {}

        def step_batch(self, examples, **kwargs):
            return [0] * len(examples)

    monkeypatch.setattr(bridge, "build_save_dir", lambda *a: tmp_path)
    monkeypatch.setattr(bridge, "prepare_task_args", lambda *a, **kw: ({}, "1x1"))
    monkeypatch.setattr(bridge, "_print_task_config", lambda *a: None)
    monkeypatch.setattr(bridge, "get_model", lambda *a: Model())
    monkeypatch.setattr(bridge.mp, "get_context", lambda *a: Context())
    monkeypatch.setattr(bridge, "mp_wait", lambda pipes, **kw: [p for p in pipes if p.messages])
    monkeypatch.setenv("ROBOTWIN_NUM_SLOTS", "1")
    current = {**args(), "test_num": 2}
    with pytest.raises(RuntimeError, match="injected renderer"):
        bridge.run_batched_eval(current)
    assert json.loads((tmp_path / "partial_episodes.json").read_text())["completed"] == 1
    faults.update(hang=False, reject=True, second_run=True)
    with pytest.raises(EvaluationInfrastructureError, match="refusing to skip"):
        bridge.run_batched_eval(current)
    assert sent_seeds == [100000, 100001, 100001]
    faults["reject"] = False
    assert bridge.run_batched_eval(current) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert [(r["seed"], r["success"]) for r in summary["episodes"]] == [(100000, True), (100001, False)]
    assert summary["recovery"]["preserved_episodes"] == 1
