#!/usr/bin/env bash
# DexMimicGen `use_state` ablation: does a 24-DoF bimanual dex hand need proprioception?
#
# Why this is the first dex experiment rather than a straight SFT run:
#   - The source cameras are 84x84 (the converter upsamples to 256; the sim eval
#     wrapper also renders 84, so the two sides are consistent). A finger is a few
#     pixels across at that resolution.
#   - Meanwhile the converted stats show hand-action std 0.43-0.45 versus
#     eef_position std 0.46-0.48, i.e. close to half the action variance IS finger
#     motion.
#   - The inherited config has `use_state: false` (a RoboTwin default, sane for a
#     7-DoF EEF gripper whose pose is visible). Together the two facts above make
#     that setting suspect: the policy would have no channel at all telling it the
#     current finger configuration.
#
# Pre-flight already verified this is a clean single-variable intervention:
# flipping `use_state` adds exactly 4 tensors (`enc_state.*`, 34.7M params) and
# changes NO existing tensor shape, so both arms load an identical set of weights
# from `lawam_pretrain`. `enc_state` starts randomly initialized in the ON arm
# (the pretrain was trained with use_state=false); the relaxed loader
# (`load_finetune_init_weights`, strict=False) leaves it that way by design.
#
# The two configs differ in exactly two lines: `run_id` and `use_state`. Global
# batch is identical at 8 x 1 GPU x accum 4 = 32.
#
# One GPU per arm, in parallel: 6 -> OFF, 7 -> ON. Cards 0-5 are held by other
# jobs. train_lawam.sh picks a free main_process_port per run, so the two
# launches do not collide.
set -uo pipefail
cd /9950backfile/zhangyafei/LaWAM
unset LD_LIBRARY_PATH || true
mkdir -p /tmp/dex_ablation

# train_lawam.sh derives HF_HOME from DATASET_ROOT_DIR, whose default resolves to
# `<repo>/../../datasets` = /9950backfile/datasets -- not writable by us. The
# mkdir failure trips `set -e` and kills the run before training starts. Setting
# HF_HOME explicitly bypasses DATASET_ROOT_DIR entirely (it has no other use).
# Do NOT fall back to the default ~/.cache/huggingface: / is 100% full with
# 8.3G free, whereas /9950backfile has 256T.
export HF_HOME=/9950backfile/zhangyafei/LaWAM/.hf_cache
mkdir -p "$HF_HOME"

# train_lawam.sh invokes bare `accelerate`, which on this box resolves to the
# miniconda BASE env (python 3.9, no scipy) and dies importing AutoModel. The
# LaWAM env is `openltm`; put it first on PATH so `accelerate`, `python` and the
# whole toolchain come from there.
export PATH=/public/duyinglong/miniconda3/envs/openltm/bin:$PATH

launch () {
  local gpu="$1" cfg="$2" tag="$3"
  CUDA_VISIBLE_DEVICES="${gpu}" NUM_PROCESSES=1 \
    setsid nohup bash train_lawam.sh "starVLA/config/training/${cfg}" \
    </dev/null >"/tmp/dex_ablation/${tag}.log" 2>&1 &
  echo "launched ${tag} on GPU ${gpu} (pid $!)"
}

# GPU 7 is fully free; GPU 6 is shared with another user's job (~19GB of 80GB).
# Put the OFF arm on the free card and the (slightly larger) ON arm on 6 only
# because 56GB total still fits. If 6 ever OOMs, rerun the arms serially on 7.
launch 7 train_dex_usestate_off.yaml usestate_off
sleep 45   # stagger so the two stats/dataset-build phases do not thrash the same files
launch 6 train_dex_usestate_on.yaml  usestate_on

echo "ABLATION_LAUNCHED $(date)"
