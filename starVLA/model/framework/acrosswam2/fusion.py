from __future__ import annotations

import torch
from torch import Tensor, nn

from .types import ActionCondition, CONTEXT_DIM, PolicyContext, WorldPrediction


class GatedWorldFusion(nn.Module):
    def __init__(
        self,
        dim: int = CONTEXT_DIM,
        num_heads: int = 8,
        gate_init: float = -4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim != CONTEXT_DIM or dim % num_heads:
            raise ValueError("GatedWorldFusion requires 512-D features divisible by num_heads")
        self.query_norm = nn.LayerNorm(dim)
        self.world_norm = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.delta_norm = nn.LayerNorm(dim)
        self.gate_logit = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(
        self,
        context: PolicyContext,
        world: WorldPrediction | None,
        gate_override: float | None = None,
    ) -> ActionCondition:
        context.validate()
        if gate_override is not None and not 0.0 <= float(gate_override) <= 1.0:
            raise ValueError("gate_override must lie in [0,1]")
        if world is None or world.mode == "none" or gate_override == 0.0:
            result = ActionCondition(
                tokens=context.tokens,
                valid_mask=context.valid_mask,
                language_mask=context.language_mask,
                world_gate=torch.zeros((), device=context.tokens.device, dtype=context.tokens.dtype),
            )
            result.validate()
            return result

        world.validate()
        assert world.future_tokens is not None
        batch, targets, slots, dim = world.future_tokens.shape
        if batch != context.tokens.shape[0]:
            raise ValueError("world/context batch sizes differ")
        world_tokens = world.future_tokens.reshape(batch, targets * slots, dim)
        world_mask = world.valid_mask.reshape(batch, targets * slots)
        delta, _ = self.cross_attention(
            self.query_norm(context.tokens),
            self.world_norm(world_tokens),
            self.world_norm(world_tokens),
            key_padding_mask=~world_mask,
            need_weights=False,
        )
        delta = self.delta_norm(delta)
        gate = (
            torch.as_tensor(gate_override, device=delta.device, dtype=delta.dtype)
            if gate_override is not None
            else torch.sigmoid(self.gate_logit).to(dtype=delta.dtype)
        )
        result = ActionCondition(
            tokens=context.tokens + gate * delta,
            valid_mask=context.valid_mask,
            language_mask=context.language_mask,
            world_gate=gate,
        )
        result.validate()
        return result


__all__ = ["GatedWorldFusion"]
