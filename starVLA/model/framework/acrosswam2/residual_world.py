from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .types import CONTEXT_DIM, FutureTarget, PolicyContext, WorldPrediction


class AnchorProjector(nn.Module):
    """Predict current target-space slots from the already deployed PolicyContext."""

    def __init__(self, dim: int = CONTEXT_DIM, num_world_tokens: int = 64, num_heads: int = 8) -> None:
        super().__init__()
        if dim != CONTEXT_DIM or dim % num_heads:
            raise ValueError("AnchorProjector requires 512-D features divisible by num_heads")
        self.queries = nn.Parameter(torch.empty(1, num_world_tokens, dim))
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.output_norm = nn.LayerNorm(dim)
        nn.init.normal_(self.queries, std=dim**-0.5)

    def forward(self, context: PolicyContext) -> Tensor:
        context.validate()
        queries = self.queries.expand(context.tokens.shape[0], -1, -1)
        delta, _ = self.cross_attention(
            self.query_norm(queries),
            self.context_norm(context.tokens),
            self.context_norm(context.tokens),
            key_padding_mask=~context.valid_mask,
            need_weights=False,
        )
        queries = queries + delta
        queries = queries + self.ffn(self.ffn_norm(queries))
        return self.output_norm(queries)


class _WorldBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_ratio: float) -> None:
        super().__init__()
        hidden = int(round(dim * ffn_ratio))
        self.self_norm = nn.LayerNorm(dim)
        self.self_attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.cross_q_norm = nn.LayerNorm(dim)
        self.cross_kv_norm = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, world_tokens: Tensor, context: PolicyContext) -> Tensor:
        normalized = self.self_norm(world_tokens)
        delta, _ = self.self_attention(normalized, normalized, normalized, need_weights=False)
        world_tokens = world_tokens + delta
        delta, _ = self.cross_attention(
            self.cross_q_norm(world_tokens),
            self.cross_kv_norm(context.tokens),
            self.cross_kv_norm(context.tokens),
            key_padding_mask=~context.valid_mask,
            need_weights=False,
        )
        world_tokens = world_tokens + delta
        return world_tokens + self.ffn(self.ffn_norm(world_tokens))


class PredictiveWorldStudent(nn.Module):
    def __init__(
        self,
        dim: int = CONTEXT_DIM,
        depth: int = 4,
        num_heads: int = 8,
        ffn_ratio: float = 4.0,
        num_world_tokens: int = 64,
        max_targets: int = 4,
        mode: str = "residual",
    ) -> None:
        super().__init__()
        if dim != CONTEXT_DIM:
            raise ValueError(f"dim must be {CONTEXT_DIM}")
        if mode not in {"direct", "residual"}:
            raise ValueError("PredictiveWorldStudent mode must be direct or residual")
        if depth <= 0 or num_world_tokens <= 0 or max_targets <= 0:
            raise ValueError("depth, num_world_tokens, and max_targets must be positive")
        self.dim = int(dim)
        self.mode = mode
        self.num_world_tokens = int(num_world_tokens)
        self.max_targets = int(max_targets)
        self.anchor_projector = AnchorProjector(dim, num_world_tokens, num_heads)
        self.world_queries = nn.Parameter(torch.empty(1, 1, num_world_tokens, dim))
        self.time_projection = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(_WorldBlock(dim, num_heads, ffn_ratio) for _ in range(depth))
        self.output_norm = nn.LayerNorm(dim)
        self.output_head = nn.Linear(dim, dim)
        nn.init.normal_(self.world_queries, std=dim**-0.5)

    def forward(self, context: PolicyContext, target_times_s: Tensor) -> WorldPrediction:
        context.validate()
        batch = context.tokens.shape[0]
        if target_times_s.ndim == 1:
            target_times_s = target_times_s.unsqueeze(0).expand(batch, -1)
        if target_times_s.ndim != 2 or target_times_s.shape[0] != batch:
            raise ValueError("target_times_s must have shape [B,K] or [K]")
        target_count = target_times_s.shape[1]
        if target_count > self.max_targets:
            raise ValueError(f"received {target_count} targets, max_targets={self.max_targets}")
        if torch.any(target_times_s <= 0):
            raise ValueError("target times must be positive")

        predicted_anchor_single = self.anchor_projector(context)
        predicted_anchor = predicted_anchor_single[:, None].expand(-1, target_count, -1, -1)
        world = self.world_queries.expand(batch, target_count, -1, -1)
        world = world + self.time_projection(target_times_s[..., None])[:, :, None, :]
        flat = world.reshape(batch, target_count * self.num_world_tokens, self.dim)
        for block in self.blocks:
            flat = block(flat, context)
        raw = self.output_head(self.output_norm(flat)).reshape(
            batch, target_count, self.num_world_tokens, self.dim
        )
        if self.mode == "residual":
            residual = raw
            future = predicted_anchor + residual
        else:
            future = raw
            residual = future - predicted_anchor
        valid = context.valid_mask.any(dim=1)[:, None, None].expand(
            batch, target_count, self.num_world_tokens
        )
        result = WorldPrediction(
            future_tokens=future,
            residual_tokens=residual,
            predicted_anchor=predicted_anchor,
            valid_mask=valid,
            target_times_s=target_times_s,
            mode=self.mode,
        )
        result.validate()
        return result


def _masked_element_mse(prediction: Tensor, target: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    expanded_mask = mask.unsqueeze(-1).expand_as(prediction)
    squared = (prediction - target).square().masked_fill(~expanded_mask, 0)
    count = expanded_mask.sum().to(dtype=prediction.dtype)
    total = squared.sum()
    return total / count.clamp_min(1), total, count


def compute_future_loss(
    prediction: WorldPrediction,
    target: FutureTarget,
    loss_kind: str = "mse_cosine",
) -> dict[str, Tensor]:
    prediction.validate()
    target.validate()
    if prediction.mode == "none" or prediction.future_tokens is None or prediction.predicted_anchor is None:
        raise ValueError("future loss requires direct or residual prediction")
    if prediction.future_tokens.shape != target.tokens.shape:
        raise ValueError(
            f"prediction/target shape mismatch: {tuple(prediction.future_tokens.shape)} vs {tuple(target.tokens.shape)}"
        )
    if not torch.allclose(prediction.target_times_s, target.target_times_s, atol=1e-6, rtol=0):
        raise ValueError("prediction and target physical times differ")
    valid = prediction.valid_mask & target.valid_mask
    future_mse, future_sum, future_count = _masked_element_mse(prediction.future_tokens, target.tokens, valid)
    anchor_mse, anchor_sum, anchor_count = _masked_element_mse(
        prediction.predicted_anchor,
        target.current_anchor,
        valid,
    )
    cosine = F.cosine_similarity(prediction.future_tokens, target.tokens, dim=-1)
    cosine_sum = cosine.masked_fill(~valid, 0).sum()
    cosine_count = valid.sum().to(dtype=cosine.dtype)
    cosine_mean = cosine_sum / cosine_count.clamp_min(1)
    if loss_kind == "mse":
        future_loss = future_mse
    elif loss_kind == "mse_cosine":
        cosine_loss = (1.0 - cosine).masked_fill(~valid, 0).sum() / cosine_count.clamp_min(1)
        future_loss = future_mse + cosine_loss
    else:
        raise ValueError(f"unsupported future loss kind: {loss_kind}")
    return {
        "future_loss": future_loss,
        "future_loss_sum": future_sum,
        "future_loss_count": future_count,
        "future_mse": future_mse,
        "future_mse_sum": future_sum,
        "future_mse_count": future_count,
        "future_cosine": cosine_mean,
        "future_cosine_sum": cosine_sum,
        "future_cosine_count": cosine_count,
        "anchor_loss": anchor_mse,
        "anchor_loss_sum": anchor_sum,
        "anchor_loss_count": anchor_count,
    }


__all__ = ["AnchorProjector", "PredictiveWorldStudent", "compute_future_loss"]
