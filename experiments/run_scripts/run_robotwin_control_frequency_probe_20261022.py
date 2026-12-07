#!/usr/bin/env python3
"""Run a low-priority, isolated RoboTwin action-cadence probe on GPU1.

The probe waits for the higher-priority Qwen seed-1 paired evaluation to finish.
It runs a separate copied bridge with per-action timestamps; formal sources and
their accepted-seed protocol remain untouched. The result is simulator cadence.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


ROOT = Path("/data/models/AcrossWAM2.0")
TARGET = Path("/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/control_frequency_probe_20261022")
SOURCE = TARGET / "source"
EVAL_ROOT = TARGET / "eval_runs"
TRACE_DIR = TARGET / "trace"
STATE = TARGET / "queue/state.json"
LOG = TARGET / "queue/probe.log"
REPORT = TARGET / "result.json"
SEED1_EVAL_STATE = Path("/data/vam2_backbone_swap_20261018/logs/qwen_flow36_seed1_paired_full50n50_20261022/state.json")
PYTHON = Path("/data/envs/acrosswam2-fastpath-20261012/bin/python")
ROBOTWIN_PYTHON = Path("/data/models/robotwin/envs/robotwin/bin/python")
ROBOTWIN = Path("/data/models/robotwin/RoboTwin_protocol")
CHECKPOINT = Path(
    "/data/models/vam2-data-1/AcrossWAM2.0_migrated/study_20261012/"
    "formal_study_flow_h36_direct_20261012_s0+robotwin_study_flow_h36_direct_budget75k_s0/"
    "deploy_best/final_model/pytorch_model.pt"
)
CHECKPOINT_SHA = "6b6b5f2c6b7ec2643d5b5f44fcac13fca323107469fb5635612291998458dea3"
TASK = "grab_roller"
TAG = "control_frequency_qwen_direct_5episodes_20261022"
GROUP = "control_frequency_qwen_direct_75k_best__demo_randomized"
RUN_DIR = EVAL_ROOT / GROUP / TAG
TRACE = TRACE_DIR / f"{TASK}_slot0.jsonl"
GPU = 1
EXPECTED_SOURCE_SHA = {
    ROOT / "examples/Robotwin/eval_files/batched_eval_runner.py": "541ab118a708f352bd547682c39ca8b50533e82209242d2567e8bc9356f0265c",
    ROOT / "examples/Robotwin/eval_files/robotwin_batch_bridge.py": "088145ba2ff5d8ecc9b4e5adf9bea1eccc5581900e8a70f69c79b00e6e288274",
    ROOT / "examples/Robotwin/eval_files/model2robotwin_interface.py": "113b742673209be881f50207e1afb7c1e1a80ff13cf8124d7b70967ddc60546e",
    ROOT / "examples/Robotwin/eval_files/robotwin_eval_common.py": "8605b16fcf8021542e20e7df0585ed48af3eeb4e863bc8a7ed6f69b845560c1f",
    ROOT / "examples/Robotwin/eval_files/robotwin_recovery.py": "787eb1088c008e7aaca79bb731aa412bbddc6a5172b7a11ce1aa6960d9309a7f",
    ROOT / "deployment/model_server/server_policy.py": "afd2a58f5cf35cf91e89746a30541e56e2cb64a2ea69dc143fd3d5d71ceeb1b5",
    ROOT / "experiments/run_scripts/robotwin_bridge_device_isolation.sh": "a1dfbaff8fa579b55d1afecad025835a7c65bc37f7973e7df1a239ea3dd11b83",
    SOURCE / "batched_eval_runner.py": "2c5dfb15ebc8a7fe0fff3a3371683351663ca56574d67390eeba663f7ba8fc74",
    SOURCE / "robotwin_batch_bridge.py": "40fa9ad38c5a154d2efec76da6d4b480ef289b0a144984f23cd2a2fb4a18c6eb",
    SOURCE / "deploy_policy.yml": "4b7e109db52177199f415b30e03d72252880a0503d3cedbe97fc54b52a7451a8",
    ROOT / "tools/acrosswam2/audit_robotwin_control_frequency.py": "94c27be4a71ec22b3af0720efef4628326ab9fcf7b289fecfca458b51a0b43ea",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record(status: str, **extra: object) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    payload = {"status": status, "time": datetime.now().astimezone().isoformat(),
               "physical_gpu": GPU, "task": TASK, "episodes": 5, **extra}
    temporary = STATE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(STATE)


def verify_static() -> dict[str, str]:
    if not PYTHON.is_file() or not ROBOTWIN_PYTHON.is_file() or not ROBOTWIN.is_dir():
        raise FileNotFoundError("probe Python or RoboTwin simulator path is missing")
    hashes = {}
    for path, expected in EXPECTED_SOURCE_SHA.items():
        actual = digest(path)
        if actual != expected:
            raise ValueError(f"source snapshot changed: {path}: {actual}")
        hashes[str(path)] = actual
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    if RUN_DIR.exists() or TRACE.exists() or REPORT.exists():
        raise FileExistsError("probe outputs already exist; inspect them before any retry")
    return hashes


def seed1_finished() -> bool:
    try:
        state = json.loads(SEED1_EVAL_STATE.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return False
    return state.get("status") == "COMPLETE" and state.get("episodes_per_arm") == 2500


def gpu_idle() -> tuple[bool, dict[str, int] | str]:
    if shutil.disk_usage(TARGET).free < 20 * 1024**3:
        return False, "independent result disk below 20 GiB free"
    try:
        raw = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits", "-i", str(GPU),
        ], text=True, timeout=20).strip()
        idx, used, free, util = [int(part.strip()) for part in raw.split(",")]
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return False, f"GPU observation unavailable: {exc}"
    info = {"index": idx, "used_mib": used, "free_mib": free, "util_percent": util}
    return (idx == GPU and used <= 512 and free >= 28672 and util <= 10), info


def environment() -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(GPU), "NUM_WORKERS": "1", "SEED": "0",
        "ROBOTWIN_TASKS": TASK, "ROBOTWIN_NUM_SLOTS": "1", "ROBOTWIN_TEST_NUM": "5",
        "ROBOTWIN_REPLAN_STEPS": "12", "ROBOTWIN_ACTION_ENSEMBLE": "0",
        "ROBOTWIN_ACTION_ENSEMBLE_ALPHA": "0", "ROBOTWIN_SKIP_GET_OBS_WITHIN_REPLAN": "1",
        "ROBOTWIN_SAVE_VIDEO": "0", "USE_BF16": "1", "ROBOTWIN_ISOLATE_RENDER_DEVICE": "1",
        "ROBOTWIN_CAMERA_SHADER": "rt", "ROBOTWIN_RT_SAMPLES": "32", "ROBOTWIN_RT_PATH_DEPTH": "8",
        "ROBOTWIN_PATH": str(ROBOTWIN), "ROBOTWIN_PYTHON": str(ROBOTWIN_PYTHON),
        "STAR_VLA_PYTHON": str(PYTHON), "ROBOTWIN_EVAL_ROOT": str(EVAL_ROOT),
        "OUTPUT_ROOT": str(EVAL_ROOT), "ROBOTWIN_RUN_GROUP": GROUP,
        "ROBOTWIN_RUN_TAG": TAG, "ROBOTWIN_CKPT_ALIAS": "control_frequency_qwen_direct_75k_best",
        "ROBOTWIN_CONTROL_TRACE_DIR": str(TRACE_DIR), "HF_HOME": str(ROOT / ".hf_home"),
        "MPLCONFIGDIR": "/tmp/mpl-robotwin-control-frequency-probe", "PORT_BASE": "7210",
        "PYTHONPATH": f"{ROOT}:{ROOT / 'third_party'}" + (
            ":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
        "WANDB_MODE": "disabled", "TOKENIZERS_PARALLELISM": "false",
    })
    env.pop("ROBOTWIN_PAIRED_SEED_MANIFEST", None)
    env.pop("LAWAM_LANG_CFG_GUIDANCE_SCALE", None)
    return env


def run_waiting() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    with (TARGET / "queue.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another control-frequency controller owns the queue") from exc
        controller_sha = digest(Path(__file__).resolve())
        source_hashes = verify_static()
        while not seed1_finished():
            record("WAIT_SEED1_FORMAL_EVAL", dependency=str(SEED1_EVAL_STATE))
            time.sleep(30)
        source_hashes = verify_static()
        if digest(Path(__file__).resolve()) != controller_sha:
            raise ValueError("control-frequency controller source changed during dependency wait")
        source_hashes[str(Path(__file__).resolve())] = controller_sha
        if digest(CHECKPOINT) != CHECKPOINT_SHA:
            raise ValueError("Qwen direct checkpoint differs from formal frozen manifest")
        while True:
            second = None
            ready, first = gpu_idle()
            if ready:
                time.sleep(5)
                ready, second = gpu_idle()
                if ready:
                    break
            record("WAIT_GPU_OR_DISK", first_observation=first,
                   second_observation=second)
            time.sleep(30)
        if RUN_DIR.exists() or TRACE.exists() or REPORT.exists():
            raise FileExistsError("probe output appeared during resource wait")
        command = [str(PYTHON), str(SOURCE / "batched_eval_runner.py"), "--mode", "master",
                   "--ckpt_path", str(CHECKPOINT), "--task_config", "demo_randomized",
                   "--run_tag", TAG]
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(command, env=environment(), cwd=str(ROOT),
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            record("RUNNING", pid=proc.pid, command=command,
                   source_sha256=source_hashes, checkpoint_sha256=CHECKPOINT_SHA)
            code = proc.wait()
        if code:
            record("FAILED_RUN", exit_code=code, log=str(LOG))
            raise RuntimeError(f"probe runner exited {code}; inspect {LOG}")
        audit_command = [str(PYTHON), str(ROOT / "tools/acrosswam2/audit_robotwin_control_frequency.py"),
                         "--run-dir", str(RUN_DIR), "--trace", str(TRACE), "--output", str(REPORT)]
        subprocess.run(audit_command, check=True, cwd=str(ROOT), env=environment())
        result = json.loads(REPORT.read_text(encoding="utf-8"))
        if result.get("status") != "PASS_SIMULATOR_CADENCE_ONLY":
            raise ValueError("probe audit did not pass the simulator-cadence scope")
        record("COMPLETE_SIMULATOR_PROBE", result=str(REPORT), source_sha256=source_hashes,
               checkpoint_sha256=CHECKPOINT_SHA,
               effective_simulator_action_hz=result["effective_simulator_action_hz"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify-only", action="store_true")
    group.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        hashes = verify_static()
        print(json.dumps({"status": "PREFLIGHT_PASS_WAITING" if not seed1_finished() else "PREFLIGHT_PASS_DEPENDENCY_READY",
                          "dependency": str(SEED1_EVAL_STATE), "source_count": len(hashes),
                          "checkpoint": str(CHECKPOINT), "physical_gpu": GPU}))
        return
    try:
        run_waiting()
    except Exception as exc:
        record("CONTROLLER_ERROR", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
