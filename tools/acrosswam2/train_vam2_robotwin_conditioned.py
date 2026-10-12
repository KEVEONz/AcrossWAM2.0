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
        'noisy, target = make_flow_training_pair(clean, noise, sigmas)':
            'noisy, target = conditioned_pair(clean, noise, sigmas)',
        'timestep = sigmas.float() * 1000.0':
            'timestep = conditioned_timesteps(sigmas, clean.shape)',
        'loss = F.mse_loss(prediction.float(), target.float()) / args.grad_accum':
            'loss = future_flow_loss(prediction, target) / args.grad_accum',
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
