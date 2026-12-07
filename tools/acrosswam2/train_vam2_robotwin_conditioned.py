#!/usr/bin/env python3
"""Run a pinned external trainer with an explicit image-conditioned objective.

The upstream project and historical runs stay byte-for-byte unchanged. The
strict hash and single-occurrence substitutions fail closed on upstream drift.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SOURCE = Path('/root/AcrossVAM2.0/scripts/train_wan22_lora_flow.py')
SOURCE_SHA256 = 'c8b1563c8146f29ce5f31831ee4bec95dbaf92aeed8a3069c622969be04e3cc7'


def patched_source(source: str) -> str:
    replacements = {
        '    parser.add_argument("--init-adapter", type=Path, help="Load this LoRA as the initial weights. Optimizer state stays fresh. Ignored once this run has its own checkpoint.")\n    args = parser.parse_args()':
            '    parser.add_argument("--init-adapter", type=Path, help="Load this LoRA as the initial weights. Optimizer state stays fresh. Ignored once this run has its own checkpoint.")\n'
            '    parser.add_argument("--context-key-field", choices=("domain", "clip_id"), default="domain",\n'
            '                        help="Select the cached UMT5 condition from each latent-index row.")\n'
            '    args = parser.parse_args()',
        '        optimizer.load_state_dict(state["optimizer"])':
            '        optimizer.load_state_dict(state["optimizer"])\n'
            '        # A resumed run must honor the explicitly requested LR; the\n'
            '        # serialized optimizer state otherwise restores the old LR.\n'
            '        for param_group in optimizer.param_groups:\n'
            '            param_group["lr"] = args.learning_rate',
        'noisy, target = make_flow_training_pair(clean, noise, sigmas)':
            'noisy, target = conditioned_pair(clean, noise, sigmas)',
        'timestep = sigmas.float() * 1000.0':
            'timestep = conditioned_timesteps(sigmas, clean.shape)',
        'loss = F.mse_loss(prediction.float(), target.float()) / args.grad_accum':
            'loss = future_flow_loss(prediction, target) / args.grad_accum',
        '    required_domains = {row["domain"] for row in dataset.rows}\n'
        '    missing_contexts = sorted(required_domains - set(contexts))\n'
        '    if missing_contexts:\n'
        '        raise RuntimeError(f"missing text contexts for domains: {missing_contexts}")':
            '    required_context_keys = {row[args.context_key_field] for row in dataset.rows}\n'
            '    missing_contexts = sorted(required_context_keys - set(contexts))\n'
            '    if missing_contexts:\n'
            '        raise RuntimeError(\n'
            '            f"missing text contexts for {args.context_key_field}: {missing_contexts[:8]}"\n'
            '        )',
        '        "text_contexts_sha256": context_hash,':
            '        "text_contexts_sha256": context_hash,\n'
            '        "context_key_field": args.context_key_field,',
        '            "gradient_accumulation", "lora_rank", "target_modules", "flow_path",':
            '            "gradient_accumulation", "lora_rank", "target_modules", "flow_path",\n'
            '            "context_key_field",',
        '            condition = [contexts[record["domain"]].to(device=device, dtype=torch.bfloat16, non_blocking=True) for record in records]':
            '            condition = [contexts[record[args.context_key_field]].to(device=device, dtype=torch.bfloat16, non_blocking=True) for record in records]',
        '"flow_path": "z_sigma=(1-sigma)*z0+sigma*epsilon",':
            '"flow_path": "future: z_sigma=(1-sigma)*z0+sigma*epsilon; first latent clamped clean",\n'
            '        "image_conditioning": "first latent clean; first-frame token t=0; loss on future only",\n'
            '        "upstream_trainer_sha256": "'+SOURCE_SHA256+'",',
    }
    for before, after in replacements.items():
        if source.count(before) != 1:
            raise ValueError(f'Upstream patch anchor is not unique: {before}')
        source = source.replace(before, after)
    return source


def main():
    source = SOURCE.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError('External VAM2 trainer changed; re-audit the conditioned adapter')
    from tools.acrosswam2.vam2_conditioned_flow import conditioned_pair, conditioned_timesteps, future_flow_loss
    namespace = {'__name__': '__main__', '__file__': str(SOURCE),
                 'conditioned_pair': conditioned_pair, 'conditioned_timesteps': conditioned_timesteps,
                 'future_flow_loss': future_flow_loss}
    exec(compile(patched_source(source.decode()), str(SOURCE), 'exec'), namespace)


if __name__ == '__main__':
    main()
