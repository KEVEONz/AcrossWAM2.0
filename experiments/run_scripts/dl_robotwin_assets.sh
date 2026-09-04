#!/usr/bin/env bash
export HF_ENDPOINT=https://hf-mirror.com
cd /9950backfile/zhangyafei/RoboTwin/assets
/public/duyinglong/miniconda3/envs/openltm/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="TianxingChen/RoboTwin2.0",
    allow_patterns=["background_texture.zip","embodiments.zip","objects.zip"],
    local_dir=".",
    repo_type="dataset",
    resume_download=True,
    max_workers=8,
)
print("ASSET_DL_DONE")
PY
