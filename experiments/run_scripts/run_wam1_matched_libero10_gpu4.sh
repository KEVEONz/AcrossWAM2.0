#!/usr/bin/env bash
# Evaluate the existing WAM1 slim checkpoint on the same LIBERO-10 keys as WAM2 E1.
# The WAM1 server must use the original AcrossWAM loader (config.yaml semantics).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
WAM2_ROOT="${WAM2_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd -P)}"
WAM1_ROOT="${WAM1_ROOT:-/9950backfile/zhangyafei/AcrossWAM}"
LIBERO_HOME="${LIBERO_HOME:-/9950backfile/zhangyafei/LIBERO}"
LIBERO_CONFIG_PATH="$LIBERO_HOME/libero"
CKPT="${CKPT:-$WAM1_ROOT/results/Checkpoints/deploy/libero_qwen35_0p8b_sft_slim/final_model/pytorch_model.pt}"
WAM1_SUITE_SCRIPT="${WAM1_SUITE_SCRIPT:-$WAM1_ROOT/examples/LIBERO/eval_files/auto_eval_scripts/run_libero_suite_benchmark.sh}"
WAM1_EXPORT="${WAM1_EXPORT:-$WAM1_ROOT/results/Checkpoints/deploy/libero_qwen35_0p8b_sft_slim/export_manifest.json}"
WAM1_SMOKE_SCRIPT="$WAM1_ROOT/tools/smoke_deploy_checkpoint.py"
WAM1_SMOKE="$WAM2_ROOT/docs/reports/frozen_indices/wam1_slim_candidate_cpu_smoke_wam1_loader_20261004.json"
WAM2_E1_RUN="${WAM2_E1_RUN:-$WAM2_ROOT/results/eval_runs/libero/acrosswam2_mature_gpu4_e1_s0/mature_gpu567_s0_libero10_t10e10_chunk8_gpu4}"

PYTHON="${PYTHON:-/9950backfile/zhangyafei/envs/qwen35vla311/bin/python}"
LIBERO_PYTHON="${LIBERO_PYTHON:-/9950backfile/zhangyafei/envs/libero/bin/python}"
MIN_FREE_MIB="${MIN_FREE_MIB:-12288}"
GPU_ID="${GPU_ID:-4}"
TASK_SUITE="libero_10"
SEED=0
MAX_TASKS=10
NUM_TRIALS_PER_TASK=10
EXEC_CHUNK=8
RUN_GROUP="acrosswam2_wam1_existing_slim_gpu${GPU_ID}"
RUN_TAG="${RUN_TAG:-wam1_libero10_seed0_t10e10_chunk8_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$WAM2_ROOT/results/eval_runs/libero}"
RUN_DIR="$OUTPUT_ROOT/$RUN_GROUP/$RUN_TAG"
CURRENT_SMOKE="$RUN_DIR/current_host_wam1_loader_smoke.json"
SUMMARY="$RUN_DIR/suites/$TASK_SUITE/summary.json"
PAIR_REPORT="$WAM2_ROOT/docs/reports/frozen_indices/wam1_vs_e1_s0_${RUN_TAG}.json"
STATUS_ROOT="$WAM2_ROOT/logs/wam1_matched_gpu${GPU_ID}"
STATUS_FILE="$STATUS_ROOT/${RUN_TAG}.status"
PROTOCOL="$RUN_DIR/protocol.txt"
INIT_STATE_MANIFEST="$RUN_DIR/init_state_schedule.json"
LOCK="$STATUS_ROOT/run.lock"

mkdir -p "$STATUS_ROOT"
exec 9>"$LOCK"
flock -n 9 || { echo "another WAM1 matched evaluation owns $LOCK" >&2; exit 73; }
trap 'rc=$?; if [[ "${DRY_RUN:-0}" != "1" ]]; then printf "%s\n" "$rc" > "$STATUS_FILE"; fi' EXIT

for path in "$CKPT" "$WAM1_SUITE_SCRIPT" "$WAM1_EXPORT" "$WAM1_SMOKE" \
            "$WAM1_SMOKE_SCRIPT" "$WAM1_ROOT/deployment/model_server/server_policy.py" \
            "$WAM2_E1_RUN/suites/$TASK_SUITE/episodes.jsonl" \
            "$WAM2_E1_RUN/suites/$TASK_SUITE/summary.json" \
            "$LIBERO_HOME/libero/config.yaml" \
            "$LIBERO_HOME/libero/libero/benchmark/__init__.py" \
            "$LIBERO_HOME/libero/libero/benchmark/libero_suite_task_map.py" \
            "$WAM1_ROOT/examples/LIBERO/eval_files/libero_eval_core.py" \
            "$WAM1_ROOT/examples/LIBERO/eval_files/libero_benchmark_adapters.py" \
            "$WAM1_ROOT/examples/LIBERO/eval_files/model2libero_interface.py" \
            "$WAM2_ROOT/examples/LIBERO/eval_files/libero_eval_core.py" \
            "$WAM2_ROOT/examples/LIBERO/eval_files/libero_benchmark_adapters.py"; do
  [[ -f "$path" ]] || { echo "required artifact missing: $path" >&2; exit 66; }
done
[[ -x "$PYTHON" && -x "$LIBERO_PYTHON" ]] || { echo "configured Python interpreter missing" >&2; exit 69; }

EXPECTED_CKPT_SHA="02978af5846a4205939b9e37655b42968e90e58c13ae4d98e3bcac5549073578"
EXPECTED_CKPT_BYTES=4184989936
ACTUAL_CKPT_BYTES="$(stat -c '%s' "$CKPT")"
[[ "$ACTUAL_CKPT_BYTES" == "$EXPECTED_CKPT_BYTES" ]] || {
  echo "WAM1 checkpoint size mismatch: $ACTUAL_CKPT_BYTES" >&2; exit 74;
}
ACTUAL_CKPT_SHA="$(sha256sum "$CKPT" | awk '{print $1}')"
[[ "$ACTUAL_CKPT_SHA" == "$EXPECTED_CKPT_SHA" ]] || {
  echo "WAM1 checkpoint SHA mismatch: $ACTUAL_CKPT_SHA" >&2; exit 74;
}
"$PYTHON" - "$WAM1_EXPORT" "$WAM1_SMOKE" <<'PY'
import json, sys
manifest, smoke = (json.load(open(path, encoding="utf-8")) for path in sys.argv[1:])
if int(manifest.get("serialized_params_after", -1)) != 1_472_646_976:
    raise SystemExit("WAM1 export parameter count changed")
if smoke.get("status") != "PASS" or int(smoke.get("unique_parameters", -1)) != 1_472_646_976:
    raise SystemExit("original WAM1-loader CPU smoke is missing or changed")
PY

WAM1_CORE="$WAM1_ROOT/examples/LIBERO/eval_files/libero_eval_core.py"
WAM2_CORE="$WAM2_ROOT/examples/LIBERO/eval_files/libero_eval_core.py"
WAM1_ADAPTER="$WAM1_ROOT/examples/LIBERO/eval_files/libero_benchmark_adapters.py"
WAM2_ADAPTER="$WAM2_ROOT/examples/LIBERO/eval_files/libero_benchmark_adapters.py"
cmp -s "$WAM1_ADAPTER" "$WAM2_ADAPTER" || {
  echo "WAM1/WAM2 LIBERO task/environment adapters differ; refusing a matched comparison" >&2; exit 74;
}
TASK_INDEX_HELPER_SHA="$("$PYTHON" - "$WAM1_CORE" "$WAM2_CORE" <<'PY'
import ast, hashlib, pathlib, sys

def helper(path):
    tree = ast.parse(pathlib.Path(path).read_text(encoding="utf-8"))
    node = next(item for item in tree.body if isinstance(item, ast.FunctionDef)
                and item.name == "_task_init_state_index")
    return ast.dump(node, include_attributes=False)

left, right = map(helper, sys.argv[1:])
if left != right:
    raise SystemExit("WAM1/WAM2 task initial-state index helper differs")
print(hashlib.sha256(left.encode()).hexdigest())
PY
)"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf 'DRY_RUN only; no GPU inspection or evaluation performed.\nWAM1 checkpoint: %s\nRun dir: %s\nE1 reference: %s\n' \
    "$CKPT" "$RUN_DIR" "$WAM2_E1_RUN"
  printf 'Planned contract: suite=%s seed=%s tasks=%s episodes/task=%s chunk=%s GPU=%s\n' \
    "$TASK_SUITE" "$SEED" "$MAX_TASKS" "$NUM_TRIALS_PER_TASK" "$EXEC_CHUNK" "$GPU_ID"
  exit 0
fi

command -v nvidia-smi >/dev/null || { echo "nvidia-smi unavailable; cannot enforce GPU gate" >&2; exit 69; }
FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_ID" | tr -d ' ')"
[[ "$FREE_MIB" =~ ^[0-9]+$ ]] && (( FREE_MIB >= MIN_FREE_MIB )) || {
  echo "physical GPU${GPU_ID} free_mib=${FREE_MIB:-unknown} below gate ${MIN_FREE_MIB}" >&2; exit 75;
}
[[ ! -e "$SUMMARY" ]] || { echo "refusing to overwrite existing summary: $SUMMARY" >&2; exit 74; }

mkdir -p "$RUN_DIR"
export LIBERO_HOME LIBERO_CONFIG_PATH
export HF_HOME="${HF_HOME:-$WAM1_ROOT/dataset/.hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
env -u LD_LIBRARY_PATH "$PYTHON" "$WAM1_SMOKE_SCRIPT" \
  --ckpt "$CKPT" --device cpu --output-json "$CURRENT_SMOKE" \
  > "$RUN_DIR/current_host_wam1_loader_smoke.log" 2>&1
"$PYTHON" - "$CURRENT_SMOKE" "$CKPT" <<'PY'
import json, pathlib, sys
report = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = pathlib.Path(sys.argv[2]).resolve()
components = (
    "policy_backend.vlm", "policy_backend.lam.decoder", "policy_backend.flow",
    "policy_backend.vlm_to_lam", "policy_backend.act_query",
    "policy_backend.flow_action_query",
)
if (report.get("status") != "PASS"
        or pathlib.Path(report.get("checkpoint", "")).resolve() != expected
        or report.get("policy_class") != "LaWAMFramework"
        or int(report.get("unique_parameters", -1)) != 1_472_646_976
        or any(report.get("required_components", {}).get(name) is not True
               for name in components)):
    raise SystemExit("current-host original WAM1-loader CPU smoke failed identity/component gates")
PY
CURRENT_SMOKE_SHA="$(sha256sum "$CURRENT_SMOKE" | awk '{print $1}')"
FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_ID" | tr -d ' ')"
[[ "$FREE_MIB" =~ ^[0-9]+$ ]] && (( FREE_MIB >= MIN_FREE_MIB )) || {
  echo "physical GPU${GPU_ID} lost free-memory gate after CPU smoke: ${FREE_MIB:-unknown} MiB" >&2; exit 75;
}
"$LIBERO_PYTHON" "$WAM2_ROOT/tools/acrosswam2/create_libero_init_state_manifest.py" \
  --libero-root "$LIBERO_HOME" \
  --suite "$TASK_SUITE" \
  --episodes-per-task "$NUM_TRIALS_PER_TASK" \
  --reference-episodes "$WAM2_E1_RUN/suites/$TASK_SUITE/episodes.jsonl" \
  --output "$INIT_STATE_MANIFEST"
INIT_STATE_MANIFEST_SHA="$(sha256sum "$INIT_STATE_MANIFEST" | awk '{print $1}')"
{
  echo "schema_version=acrosswam2-wam1-libero10-eval/1.0"
  echo "model=existing_WAM1_Qwen3.5_slim"
  echo "checkpoint_sha256=$ACTUAL_CKPT_SHA"
  echo "checkpoint_bytes=$ACTUAL_CKPT_BYTES"
  echo "suite=$TASK_SUITE"
  echo "task_count=$MAX_TASKS"
  echo "episodes_per_task=$NUM_TRIALS_PER_TASK"
  echo "simulator_seed=$SEED"
  echo "execution_chunk=$EXEC_CHUNK"
  echo "physical_gpu=$GPU_ID"
  echo "gpu_free_mib_at_start=$FREE_MIB"
  echo "loader=AcrossWAM_original_config_yaml"
  echo "current_host_original_loader_cpu_smoke_sha256=$CURRENT_SMOKE_SHA"
  echo "wam1_smoke_script_sha256=$(sha256sum "$WAM1_SMOKE_SCRIPT" | awk '{print $1}')"
  echo "wam1_server_loader_sha256=$(sha256sum "$WAM1_ROOT/deployment/model_server/server_policy.py" | awk '{print $1}')"
  echo "wam1_train_split_all=true; trajectories=1693; wam2_e1_train=1653"
  echo "training_exposure_matched=false; this is an existing-checkpoint product comparison"
  echo "wam2_e1_reference_episode_sha256=$(sha256sum "$WAM2_E1_RUN/suites/$TASK_SUITE/episodes.jsonl" | awk '{print $1}')"
  echo "libero_home=$LIBERO_HOME"
  echo "libero_task_suite_module_sha256=$(sha256sum "$LIBERO_HOME/libero/libero/benchmark/__init__.py" | awk '{print $1}')"
  echo "libero_task_map_sha256=$(sha256sum "$LIBERO_HOME/libero/libero/benchmark/libero_suite_task_map.py" | awk '{print $1}')"
  echo "wam1_libero_eval_core_sha256=$(sha256sum "$WAM1_ROOT/examples/LIBERO/eval_files/libero_eval_core.py" | awk '{print $1}')"
  echo "wam2_libero_eval_core_sha256=$(sha256sum "$WAM2_ROOT/examples/LIBERO/eval_files/libero_eval_core.py" | awk '{print $1}')"
  echo "task_init_state_index_helper_ast_sha256=$TASK_INDEX_HELPER_SHA"
  echo "init_state_schedule_manifest=$INIT_STATE_MANIFEST"
  echo "init_state_schedule_manifest_sha256=$INIT_STATE_MANIFEST_SHA"
  echo "historical_wam2_init_state_asset_bytes_not_cryptographically_recorded=true"
  echo "libero_benchmark_adapters_sha256=$(sha256sum "$WAM1_ADAPTER" | awk '{print $1}')"
  echo "wam1_model_client_sha256=$(sha256sum "$WAM1_ROOT/examples/LIBERO/eval_files/model2libero_interface.py" | awk '{print $1}')"
  echo "wam1_suite_script_sha256=$(sha256sum "$WAM1_SUITE_SCRIPT" | awk '{print $1}')"
} > "$PROTOCOL"

export LIBERO_PYTHON STAR_VLA_PYTHON="$PYTHON"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-acrosswam2-wam1}"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled NUM_WORKERS=1
export GPU_ID EVAL_GPU_ID="$GPU_ID" TASK_SUITE MAX_TASKS NUM_TRIALS_PER_TASK
export LIBERO_RUN_GROUP="$RUN_GROUP" RUN_TAG OUTPUT_ROOT PORT_BASE=9494
export EVAL_ACTION_CHUNK_LEN="$EXEC_CHUNK" SAVE_VIDEOS=True SAVE_ONLY_FAILURE_VIDEOS=True
export SAVE_SIMILARITY_VIDEO=False ACROSSWAM2_LANGUAGE_ARM=correct
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
unset ACROSSWAM2_LANGUAGE_MANIFEST ACROSSWAM2_WORLD_GATE_OVERRIDE LAWAM_LANG_CFG_GUIDANCE_SCALE

cd "$WAM1_ROOT"
env -u LD_LIBRARY_PATH bash "$WAM1_SUITE_SCRIPT" "$CKPT" "$TASK_SUITE" 0 \
  > "$RUN_DIR/launcher.log" 2>&1

[[ -f "$SUMMARY" ]] || { echo "WAM1 evaluation finished without summary: $SUMMARY" >&2; exit 66; }
"$PYTHON" - "$SUMMARY" "$CKPT" <<'PY'
import json, sys
summary = json.load(open(sys.argv[1], encoding="utf-8"))
checks = {
    "task_suite_name": "libero_10",
    "checkpoint_path": sys.argv[2],
    "total_episodes": 100,
    "num_trials_per_task": 10,
    "seed": 0,
    "max_tasks": 10,
}
for key, expected in checks.items():
    if summary.get(key) != expected:
        raise SystemExit(f"WAM1 summary contract mismatch for {key}: {summary.get(key)!r} != {expected!r}")
PY

# Fail closed unless WAM1 produced the same recorded task/episode keys as mature WAM2 E1 seed-0.
# The episode JSONL schema omits init_state_idx; equality of the helper AST, adapters,
# LIBERO_HOME, seed and task/episode ordering pins the deterministic modulo schedule.
"$PYTHON" "$WAM2_ROOT/tools/acrosswam2/summarize_closed_loop.py" \
  --run "wam1=$RUN_DIR" \
  --run "e1_seed0=$WAM2_E1_RUN" \
  --suite "$TASK_SUITE" \
  --bootstrap-draws 10000 --bootstrap-seed 20261004 \
  --output "$PAIR_REPORT" > "$RUN_DIR/paired_summary.log"
echo 0 > "$RUN_DIR/complete.status"
echo "WAM1/WAM2 E1 exact episode-key comparison complete: $PAIR_REPORT"
