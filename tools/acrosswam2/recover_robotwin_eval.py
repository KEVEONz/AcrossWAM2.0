#!/usr/bin/env python3
"""Audit and replace only verified, stalled RoboTwin workers in an existing run."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from examples.Robotwin.eval_files.robotwin_recovery import atomic_json
from examples.Robotwin.eval_files.batched_eval_runner import release_claimed_task


def read_locals(pid: int, function: str, names: set[str]) -> tuple[dict, list]:
    result = subprocess.run([
        "/data/models/robotwin/envs/robotwin/bin/py-spy", "dump", "--pid", str(pid),
        "--nonblocking", "--json", "--locals",
    ], capture_output=True, text=True, timeout=15, check=True)
    for thread in json.loads(result.stdout):
        if thread.get("thread_name") != "MainThread":
            continue
        for frame in thread["frames"]:
            if frame["name"] == function:
                variables = {}
                for entry in frame.get("locals") or []:
                    if entry["name"] in names:
                        try:
                            variables[entry["name"]] = ast.literal_eval(entry["repr"])
                        except (SyntaxError, ValueError):
                            pass
                return variables, thread["frames"]
    raise RuntimeError(f"Cannot audit {function} in pid={pid}")


def start_replacement(spec: dict, audit_dir: Path) -> int:
    spec["env"]["ROBOTWIN_ISOLATE_RENDER_DEVICE"] = "1"
    with (audit_dir / f"replacement_worker_{spec['worker_index']}.log").open("a") as output:
        process = subprocess.Popen(spec["argv"], cwd=ROOT, env={**os.environ, **spec["env"]},
                                   stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    atomic_json(audit_dir / f"replacement_worker_{spec['worker_index']}.json",
                {**spec, "pid": process.pid, "started_at": datetime.now().isoformat()})
    return process.pid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--audit-dir", required=True, type=Path)
    parser.add_argument("--worker-indices", default="1,2,3,4,5")
    parser.add_argument("--defer-worker", type=int)
    parser.add_argument("--start-deferred", action="store_true")
    parser.add_argument("--min-stall-seconds", type=float, default=600)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    audit = args.audit_dir.resolve()
    audit.mkdir(parents=True, exist_ok=True)
    if args.start_deferred:
        spec = json.loads((audit / "deferred_worker.json").read_text())
        if (audit / f"replacement_worker_{spec['worker_index']}.json").exists():
            raise RuntimeError("Deferred worker already launched")
        print(json.dumps({"worker": spec["worker_index"], "pid": start_replacement(spec, audit)}))
        return
    if (audit / "applied.json").exists():
        raise RuntimeError("This recovery audit was already applied")
    requested = {int(x) for x in args.worker_indices.split(",")}
    meta = json.loads((run / "run_meta.json").read_text())
    if int(meta["expected_test_num"]) != 50 or int(meta["robotwin_num_slots"]) != 1:
        raise ValueError("This recovery requires the audited one-slot full50 run")
    workers = {}
    for p in psutil.process_iter(["pid", "cmdline"]):
        command = p.info["cmdline"] or []
        if str(ROOT / "examples/Robotwin/eval_files/batched_eval_runner.py") not in command:
            continue
        if "--mode" not in command or command[command.index("--mode") + 1] != "worker":
            continue
        if "--run_tag" not in command or command[command.index("--run_tag") + 1] != run.name:
            continue
        index = int(command[command.index("--worker_index") + 1])
        if index in requested:
            if index in workers:
                raise RuntimeError(f"Duplicate live worker index {index}")
            workers[index] = p
    if set(workers) != requested:
        raise RuntimeError(f"Expected workers {requested}, found {set(workers)}")
    scheduler = json.loads((run / ".task_scheduler.json").read_text())
    plans = []
    for index, worker in sorted(workers.items()):
        tasks = [task for task, claim in scheduler["in_progress"].items() if claim["worker_index"] == index]
        if len(tasks) != 1:
            raise RuntimeError(f"Worker {index} does not own exactly one task")
        task = tasks[0]
        directory = run / "tasks" / task
        if (directory / "summary.json").exists():
            raise RuntimeError(f"Refusing completed task {task}")
        progress_path = directory / "recovery_state.json"
        progress_path = progress_path if progress_path.exists() else directory / "partial_episodes.json"
        if time.time() - progress_path.stat().st_mtime < args.min_stall_seconds:
            raise RuntimeError(f"Task {task} has recent progress")
        bridges = [p for p in worker.children() if p.status() != psutil.STATUS_ZOMBIE and str(ROOT / "examples/Robotwin/eval_files/robotwin_batch_bridge.py") in p.cmdline()]
        if len(bridges) != 1:
            raise RuntimeError(f"Cannot identify bridge for {task}")
        bridge = bridges[0]
        children = [p for p in bridge.children() if p.status() != psutil.STATUS_ZOMBIE and "spawn_main" in " ".join(p.cmdline())]
        if len(children) != 1:
            raise RuntimeError(f"Cannot identify renderer for {task}")
        variables, frames = read_locals(children[0].pid, "_slot_worker_main", {"msg"})
        if frames[0]["name"] != "update_picture" or variables["msg"].get("cmd") != "get_observation":
            raise RuntimeError(f"Task {task} is not at the audited renderer stall")
        control, _ = read_locals(bridge.pid, "run_batched_eval", {"next_episode_id", "start_time"})
        current_journal = directory / "recovery_state.json"
        persisted = json.loads(current_journal.read_text()) if current_journal.exists() else {}
        next_episode_id = int(control.get("next_episode_id", persisted.get("next_episode_id")))
        seed = int(variables["msg"]["seed"])
        partial = json.loads((directory / "partial_episodes.json").read_text())
        if seed in {int(row["seed"]) for row in partial["episodes"]}:
            raise RuntimeError("Interrupted seed is already completed")
        hint = {"task_name": task, "next_seed": seed + 1,
                "next_episode_id": next_episode_id,
                "elapsed_sec": time.time() - float(control["start_time"]),
                "interrupted": {"seed": seed, "episode_id": next_episode_id - 1, "accepted": True},
                "provenance": {"worker_pid": worker.pid, "bridge_pid": bridge.pid, "slot_pid": children[0].pid,
                               "method": "nonblocking_py_spy_locals", "audited_at": datetime.now().isoformat()}}
        env = worker.environ()
        allowed = {k: v for k, v in env.items() if k.startswith("ROBOTWIN_") or k in {
            "GPU_IDS", "CUDA_VISIBLE_DEVICES", "NUM_WORKERS", "PORT_BASE", "USE_BF16", "HF_HOME",
            "STAR_VLA_PYTHON", "OUTPUT_ROOT", "OMP_NUM_THREADS", "PYTHONPATH", "TOKENIZERS_PARALLELISM"}}
        allowed.update(ROBOTWIN_RESUME_EPISODES="1", ROBOTWIN_RESUME_INCOMPLETE="1",
                       ROBOTWIN_PROGRESS_TIMEOUT_SEC="300", ROBOTWIN_INFRA_RETRIES="2",
                       ROBOTWIN_ISOLATE_RENDER_DEVICE="1")
        spec = {"worker_index": index, "argv": worker.cmdline(), "env": allowed}
        plans.append({"worker": worker, "descendants": worker.children(recursive=True), "task": task,
                      "hint": hint, "spec": spec, "completed": partial["completed"]})
    checksums = {p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in run.glob("tasks/*/summary.json")}
    amendment = {"schema": "robotwin-infrastructure-recovery/1", "run_dir": str(run), "created_at": datetime.now().isoformat(),
                 "completed_summary_sha256": checksums,
                 "replacements": [{"task": p["task"], "completed": p["completed"], "hint": p["hint"], "spec": p["spec"]} for p in plans],
                 "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [
                     ROOT / "examples/Robotwin/eval_files/robotwin_batch_bridge.py",
                     ROOT / "examples/Robotwin/eval_files/batched_eval_runner.py",
                     ROOT / "examples/Robotwin/eval_files/robotwin_recovery.py"]}}
    atomic_json(audit / "plan.json", amendment, durable=True)
    print(json.dumps({"completed_tasks_preserved": len(checksums), "tasks": [{"task": p["task"], "completed": p["completed"], "retry_seed": p["hint"]["interrupted"]["seed"]} for p in plans]}), flush=True)
    if not args.apply:
        return
    shutil.copy2(run / ".task_scheduler.json", audit / "scheduler_before.json")
    shutil.copy2(run / "run_meta.json", audit / "run_meta_before.json")
    for plan in plans:
        backup = audit / plan["task"]
        backup.mkdir()
        for name in ("meta.json", "partial_episodes.json", "run.log"):
            if (run / "tasks" / plan["task"] / name).exists():
                shutil.copy2(run / "tasks" / plan["task"] / name, backup / name)
        atomic_json(run / "tasks" / plan["task"] / "recovery_seed_hint.json", plan["hint"], durable=True)
        worker = plan["worker"]
        worker.send_signal(signal.SIGTERM)
        _, alive = psutil.wait_procs([worker], timeout=8)
        for child in [*plan["descendants"], *alive]:
            if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                child.kill()
        psutil.wait_procs([*plan["descendants"], *alive], timeout=3)
        release_claimed_task(run, task_name=plan["task"], worker_index=plan["spec"]["worker_index"],
                             expected_num_episodes=50, reason="audited_renderer_recovery")
        if plan["spec"]["worker_index"] == args.defer_worker:
            atomic_json(audit / "deferred_worker.json", plan["spec"], durable=True)
        else:
            pid = start_replacement(plan["spec"], audit)
            print(json.dumps({"task": plan["task"], "new_worker_pid": pid}), flush=True)
    for task, checksum in checksums.items():
        if hashlib.sha256((run / "tasks" / task / "summary.json").read_bytes()).hexdigest() != checksum:
            raise RuntimeError(f"Previously completed task changed: {task}")
    atomic_json(audit / "applied.json", {"status": "APPLIED", "completed_tasks_preserved": len(checksums), "updated_at": datetime.now().isoformat()}, durable=True)


if __name__ == "__main__":
    main()
