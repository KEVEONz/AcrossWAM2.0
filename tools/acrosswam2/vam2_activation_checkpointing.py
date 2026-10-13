"""Bounded-memory activation recomputation for the frozen-base LoRA trainer."""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint


def checkpoint_blocks(model: torch.nn.Module) -> int:
    blocks = model.blocks
    for block in blocks:
        if getattr(block, '_across_activation_checkpointed', False):
            continue

        def wrap(module, original):
            def forward(*args, **kwargs):
                if module.training and torch.is_grad_enabled():
                    # Non-reentrant checkpointing preserves LoRA gradients even
                    # when the frozen patch embedding produces inputs without grad.
                    return checkpoint(original, *args, use_reentrant=False,
                                      preserve_rng_state=True, **kwargs)
                return original(*args, **kwargs)
            return forward

        block.forward = wrap(block, block.forward)
        block._across_activation_checkpointed = True
    return len(blocks)


def limit_cuda_memory(device: torch.device, cap_gib: float = 15.0) -> float:
    free, total = torch.cuda.mem_get_info(device)
    cap = int(cap_gib * 1024**3)
    if free < cap + 1024**3:
        raise RuntimeError(f'VAM2 requires at least {cap_gib + 1:g} GiB free before allocation; '
                           f'currently {free / 1024**3:.2f} GiB')
    torch.cuda.set_per_process_memory_fraction(cap / total, device)
    return cap_gib
