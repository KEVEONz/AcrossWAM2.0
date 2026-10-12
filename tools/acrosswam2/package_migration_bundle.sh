#!/usr/bin/env bash
# Create a portable, developer-oriented AcrossWAM2.0 migration snapshot.
#
# The snapshot deliberately keeps the repository's .git directory and every
# ordinary working-tree file (including uncommitted work), but excludes local
# datasets, model/checkpoint payloads, run caches, and credential-shaped files.
# Those assets are catalogued next to the archives so that they can be copied
# separately when needed.
#
# Usage:
#   bash tools/acrosswam2/package_migration_bundle.sh [output-directory]
#
# The default output directory is a sibling of the repository, not a child of
# it.  This prevents the archive from recursively including itself.

set -Eeuo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
date_tag="${MIGRATION_DATE:-$(date +%Y%m%d)}"
default_out="$(dirname "${repo_root}")/AcrossWAM2.0_migration_${date_tag}"
out_dir="${1:-${default_out}}"

mkdir -p "${out_dir}"
out_dir="$(cd "${out_dir}" && pwd -P)"
stage_root="$(mktemp -d "${TMPDIR:-/tmp}/acrosswam2-migration.XXXXXX")"
trap 'rm -rf "${stage_root}"' EXIT

source_archive="${out_dir}/AcrossWAM2.0_dev_snapshot_${date_tag}.tar.gz"
evidence_archive="${out_dir}/AcrossWAM2.0_evidence_${date_tag}.tar.gz"
source_sha="${source_archive}.sha256"
evidence_sha="${evidence_archive}.sha256"
file_sha="${out_dir}/AcrossWAM2.0_dev_snapshot_${date_tag}.files.sha256"
metadata="${out_dir}/AcrossWAM2.0_dev_snapshot_${date_tag}.metadata.json"
external_assets="${out_dir}/EXTERNAL_ASSETS_TO_COPY_${date_tag}.md"
checkpoint_catalog="${out_dir}/OPTIONAL_CHECKPOINT_CATALOG_${date_tag}.tsv"
source_status="${out_dir}/SOURCE_GIT_STATUS_${date_tag}.txt"

for destination in "${source_archive}" "${evidence_archive}"; do
    if [[ -e "${destination}" ]]; then
        echo "Refusing to overwrite existing archive: ${destination}" >&2
        echo "Choose a new output directory or remove it explicitly after verification." >&2
        exit 2
    fi
done

source_head="$(git -C "${repo_root}" rev-parse HEAD)"
source_branch="$(git -C "${repo_root}" branch --show-current || true)"
snapshot_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
git -C "${repo_root}" status --porcelain=v1 > "${source_status}"
source_status_sha="$(sha256sum "${source_status}" | awk '{print $1}')"

mkdir -p "${stage_root}/AcrossWAM2.0"

# Keep the top-level .git directory on purpose: this makes the snapshot usable
# even if the target host cannot immediately reach GitHub.  The excludes are
# local/generated payloads, not source code.
tar -C "${repo_root}" \
    --exclude='./results' \
    --exclude='./runs' \
    --exclude='./logs' \
    --exclude='./wandb' \
    --exclude='./outputs' \
    --exclude='./.pytest_cache' \
    --exclude='./.cache' \
    --exclude='./.hf_cache' \
    --exclude='./.triton_cache' \
    --exclude='./tmp' \
    --exclude='./.cursor' \
    --exclude='./.codex' \
    --exclude='./.agents' \
    --exclude='./.vscode' \
    --exclude='./.idea' \
    --exclude='./__pycache__' \
    --exclude='*/__pycache__' \
    --exclude='*.pyc' \
    --exclude='*.pyo' \
    --exclude='./.env' \
    --exclude='./.env.*' \
    --exclude='./.hf_token' \
    --exclude='./.wandb_api_key' \
    --exclude='./.*_token' \
    --exclude='./.*api_key' \
    -cf - . | tar -C "${stage_root}/AcrossWAM2.0" -xf -

staged_head="$(git -C "${stage_root}/AcrossWAM2.0" rev-parse HEAD)"
if [[ "${staged_head}" != "${source_head}" ]]; then
    echo "Staged repository HEAD (${staged_head}) does not match source (${source_head})." >&2
    exit 3
fi

git -C "${stage_root}/AcrossWAM2.0" status --porcelain=v1 > "${stage_root}/staged-status.txt"
if ! cmp -s "${source_status}" "${stage_root}/staged-status.txt"; then
    echo "Working-tree status changed while staging; aborting rather than creating an ambiguous snapshot." >&2
    diff -u "${source_status}" "${stage_root}/staged-status.txt" || true
    exit 4
fi

# Git's object database is included, so verify that it remains readable before
# emitting the archive.  This is local only and never contacts a remote.
git -C "${stage_root}/AcrossWAM2.0" fsck --no-reflogs --no-dangling >/dev/null

# The archive checksum protects the complete snapshot (including .git).  The
# per-file manifest intentionally covers only the working tree: Git can update
# .git/index while a user merely runs `git status`, which would otherwise make
# a valid extracted snapshot appear corrupted.
(
    cd "${stage_root}/AcrossWAM2.0"
    find . -path './.git' -prune -o -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum
) > "${file_sha}"

tar -C "${stage_root}" -czf "${source_archive}" AcrossWAM2.0
sha256sum "${source_archive}" > "${source_sha}"

# Preserve the compact experiment evidence needed to read reports and audit
# claims without pulling the 1+ TB checkpoint/run tree.  Binary weights,
# generated media, W&B caches and checkpoint directories are intentionally out.
evidence_list="${stage_root}/evidence-files.nul"
(
    cd "${repo_root}"
    find results/acrosswam2 -type f \
        \( -iname '*.json' -o -iname '*.jsonl' -o -iname '*.csv' -o -iname '*.tsv' \
           -o -iname '*.md' -o -iname '*.txt' -o -iname '*.yaml' -o -iname '*.yml' \) \
        ! -path '*/checkpoints/*' ! -path '*/wandb/*' ! -path '*/media/*' -print0
) > "${evidence_list}"

if [[ -s "${evidence_list}" ]]; then
    tar -C "${repo_root}" --null --files-from="${evidence_list}" -czf "${evidence_archive}"
else
    # A valid, empty tar makes transfer automation deterministic.
    tar -C "${stage_root}" -czf "${evidence_archive}" --files-from=/dev/null
fi
sha256sum "${evidence_archive}" > "${evidence_sha}"

find "${repo_root}/results/acrosswam2" -type f -path '*/final_model/pytorch_model.pt' \
    -printf '%s\t%p\n' 2>/dev/null | sort -nr > "${checkpoint_catalog}" || true

cat > "${external_assets}" <<EOF
# AcrossWAM2.0 external assets to copy separately

This developer snapshot intentionally excludes datasets, model weights,
optimizer checkpoints, logs and runtime caches.  It is sufficient to inspect,
modify, test and version the code.  Copy the following assets only when the
target host needs the associated capability.

| Need | Source-host location | Notes |
|---|---|---|
| Main VLM (required for Qwen3.5 runs) | \`/9950backfile/zhangyafei/Qwen3.5-0.8B\` | About 1.7 GiB here; update \`model_path\` in training YAMLs after copy. |
| OpenCLIP target encoder (required by E2D/E2R/E2W) | \`/9950backfile/zhangyafei/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup\` | About 1.4 GiB here; YAML expects \`open_clip_pytorch_model.bin\`. |
| LIBERO / RoboTwin / DexMimicGen data | \`/9950backfile/zhangyafei/AcrossWAM/dataset\` | Large read-only training data; copy/mount selectively. |
| Optional Qwen3-VL C2 asset | \`/9950backfile/zhangyafei/AcrossWAM/results/Checkpoints/qwen3_weights\` | Needed only for the secondary Qwen3-VL compatibility line. |
| Mature model / resume state | \`/9950backfile/zhangyafei/AcrossWAM2.0/results/acrosswam2\` | Roughly 1.2 TiB; use the checkpoint catalogue rather than copying all history by default. |
| VAM2 producer/runtime | separately versioned AcrossVAM2.0 source + its published VAMInput/VAMOutput artifacts | WAM2 has fixture/provider contracts, not a vendored VAM2 runtime. |

## Recommended transfer profiles

1. **Code review / continued implementation:** transfer the two archives in
   this directory only.
2. **Re-run unit tests / configuration work:** additionally copy the Qwen and
   OpenCLIP model directories if model-loading tests are needed.
3. **Continue a completed training line:** copy one matching
   \`checkpoints/best_step_*\` or final training-state directory *with* its base
   model and exact dataset manifest.  A \`final_model/pytorch_model.pt\` supports
   inference/evaluation but normally cannot resume optimizer state.
4. **Full historical forensics:** copy/mount the whole results tree only if the
   target has more than 1.2 TiB of free space and the transfer window permits it.

The file \`$(basename "${checkpoint_catalog}")\` lists final-model candidates
and byte sizes from this source host.  It is a selection aid, not proof that a
checkpoint is compatible with a different environment.

## Path relocation

Several runnable YAMLs intentionally record source-host absolute paths under
\`/9950backfile/zhangyafei\`.  After extraction, make a *target-specific copy*
of the desired YAML and replace only its \`model_path\`, target \`checkpoint\`,
and \`data_root_dir\`.  Do not bulk-rewrite historical reports.  Set an explicit
\`HF_HOME\` on the target before training so caches do not fall back to an
unwritable shared location.
EOF

cat > "${metadata}" <<EOF
{
  "schema": "acrosswam2.migration-snapshot/v1",
  "created_utc": "${snapshot_utc}",
  "repository": "AcrossWAM2.0",
  "source_repository": "${repo_root}",
  "git_head": "${source_head}",
  "git_branch": "${source_branch}",
  "source_git_status_sha256": "${source_status_sha}",
  "source_archive": "$(basename "${source_archive}")",
  "evidence_archive": "$(basename "${evidence_archive}")",
  "preserves_git_history": true,
  "preserves_uncommitted_worktree_files": true,
  "excludes": [
    "results/", "runs/", "logs/", "wandb/", "outputs/",
    "Python/editor/runtime caches", "credential-shaped dotfiles"
  ]
}
EOF

cat <<EOF
Migration snapshot created successfully.

  Source archive:   ${source_archive}
  Source checksum:  ${source_sha}
  File manifest:    ${file_sha}
  Evidence archive: ${evidence_archive}
  Evidence checksum:${evidence_sha}
  Metadata:         ${metadata}
  External assets:  ${external_assets}
  Git status:       ${source_status}
  Checkpoints:      ${checkpoint_catalog}

On the target host:
  sha256sum -c $(basename "${source_sha}")
  tar -xzf $(basename "${source_archive}")
  cd AcrossWAM2.0 && git status --short
EOF
