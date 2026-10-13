#!/usr/bin/env python3
"""Run the audited conditioned objective with block activation recomputation."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.acrosswam2.train_vam2_robotwin_conditioned import SOURCE, SOURCE_SHA256, patched_source


def lowmem_source(source: str) -> str:
    source = patched_source(source)
    replacements = {
        'base = WanModel.from_pretrained(args.checkpoint_dir).to(dtype=torch.bfloat16, device=device)':
            'memory_cap_gib = limit_cuda_memory(device)\n'
            '    base = WanModel.from_pretrained(args.checkpoint_dir).to(dtype=torch.bfloat16, device=device)\n'
            '    checkpoint_blocks(base)',
        '"gradient_accumulation": args.grad_accum,':
            '"gradient_accumulation": args.grad_accum,\n'
            '        "activation_checkpointing": "per-block, non-reentrant, preserve_rng_state",\n'
            '        "cuda_allocator_cap_gib": memory_cap_gib,',
        '"grad_norm": float(grad_norm),':
            '"grad_norm": float(grad_norm),\n'
            '                    "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,\n'
            '                    "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,',
    }
    for before, after in replacements.items():
        if source.count(before) != 1:
            raise ValueError(f'Low-memory patch anchor is not unique: {before}')
        source = source.replace(before, after)
    return source


def main():
    source = SOURCE.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError('Upstream trainer changed; re-audit low-memory conditioned training')
    from tools.acrosswam2.vam2_activation_checkpointing import checkpoint_blocks, limit_cuda_memory
    from tools.acrosswam2.vam2_conditioned_flow import conditioned_pair, conditioned_timesteps, future_flow_loss
    namespace = {'__name__': '__main__', '__file__': str(SOURCE),
                 'conditioned_pair': conditioned_pair, 'conditioned_timesteps': conditioned_timesteps,
                 'future_flow_loss': future_flow_loss, 'checkpoint_blocks': checkpoint_blocks,
                 'limit_cuda_memory': limit_cuda_memory}
    exec(compile(lowmem_source(source.decode()), str(SOURCE), 'exec'), namespace)


if __name__ == '__main__':
    main()
