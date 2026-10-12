from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .types import CONTEXT_DIM, NativeTokenBatch, PolicyContext


LANGUAGE_TOKEN_TYPE = 1
MAX_CAMERA_ID = 31
NUM_TOKEN_TYPES = 8


class _ResamplerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_q_norm = nn.LayerNorm(dim)
        self.cross_kv_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        queries: Tensor,
        source: Tensor,
        source_valid_mask: Tensor,
        *,
        need_weights: bool,
    ) -> tuple[Tensor, Tensor | None]:
        normalized = self.self_norm(queries)
        delta, _ = self.self_attn(normalized, normalized, normalized, need_weights=False)
        queries = queries + delta
        delta, weights = self.cross_attn(
            self.cross_q_norm(queries),
            self.cross_kv_norm(source),
            self.cross_kv_norm(source),
            key_padding_mask=~source_valid_mask,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        queries = queries + delta
        queries = queries + self.ffn(self.ffn_norm(queries))
        return queries, weights


class LearnedQueryResampler(nn.Module):
    """Map family-specific tokens to the fixed AcrossWAM2 PolicyContext."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int = CONTEXT_DIM,
        num_queries: int = 64,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.0,
        num_language_tokens: int = 0,
    ) -> None:
        super().__init__()
        if output_dim != CONTEXT_DIM:
            raise ValueError(f"AcrossWAM2 v1 output_dim must be {CONTEXT_DIM}")
        if input_dim <= 0 or num_queries <= 0 or num_layers <= 0:
            raise ValueError("input_dim, num_queries, and num_layers must be positive")
        if output_dim % num_heads:
            raise ValueError("output_dim must be divisible by num_heads")
        if not 0 <= num_language_tokens < num_queries:
            raise ValueError("num_language_tokens must lie in [0, num_queries)")
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.num_queries = int(num_queries)
        self.num_language_tokens = int(num_language_tokens)
        self.num_content_queries = self.num_queries - self.num_language_tokens
        self.input_projection = nn.Linear(input_dim, output_dim)
        self.query_tokens = nn.Parameter(torch.empty(1, self.num_content_queries, output_dim))
        if self.num_language_tokens:
            self.language_query_tokens = nn.Parameter(torch.empty(1, self.num_language_tokens, output_dim))
        else:
            self.register_parameter("language_query_tokens", None)
        self.token_type_embedding = nn.Embedding(NUM_TOKEN_TYPES, output_dim)
        self.camera_embedding = nn.Embedding(MAX_CAMERA_ID + 2, output_dim)
        self.time_projection = nn.Sequential(nn.Linear(1, output_dim), nn.Tanh())
        self.blocks = nn.ModuleList(_ResamplerBlock(output_dim, num_heads, dropout) for _ in range(num_layers))
        self.output_norm = nn.LayerNorm(output_dim)
        nn.init.normal_(self.query_tokens, std=1.0 / math.sqrt(output_dim))
        if self.language_query_tokens is not None:
            nn.init.normal_(self.language_query_tokens, std=1.0 / math.sqrt(output_dim))

    def build_metadata_embeddings(
        self,
        token_type_ids: Tensor,
        camera_ids: Tensor,
        token_times_s: Tensor,
    ) -> Tensor:
        type_ids = token_type_ids.clamp(min=0, max=NUM_TOKEN_TYPES - 1)
        camera_slots = torch.where(camera_ids < 0, MAX_CAMERA_ID + 1, camera_ids.clamp(max=MAX_CAMERA_ID))
        clipped_times = token_times_s.clamp(min=-10.0, max=10.0).unsqueeze(-1)
        return (
            self.token_type_embedding(type_ids)
            + self.camera_embedding(camera_slots)
            + self.time_projection(clipped_times)
        )

    def forward(
        self,
        native_tokens: Tensor,
        native_mask: Tensor,
        token_type_ids: Tensor,
        camera_ids: Tensor,
        token_times_s: Tensor,
        *,
        family: str,
        adapter_version: str,
    ) -> PolicyContext:
        native = NativeTokenBatch(
            tokens=native_tokens,
            valid_mask=native_mask,
            token_type_ids=token_type_ids,
            camera_ids=camera_ids,
            token_times_s=token_times_s,
        )
        native.validate()
        if torch.any(~native_mask.any(dim=1)):
            raise ValueError("every sample must contain at least one valid native token")

        projection_dtype = self.input_projection.weight.dtype
        projected_tokens = native_tokens.to(dtype=projection_dtype)
        projected_times = token_times_s.to(dtype=projection_dtype)
        source = self.input_projection(projected_tokens)
        source = source + self.build_metadata_embeddings(token_type_ids, camera_ids, projected_times)
        language_source = (token_type_ids == LANGUAGE_TOKEN_TYPE) & native_mask

        def resample(query_tokens: Tensor, source_mask: Tensor) -> tuple[Tensor, Tensor]:
            if torch.any(~source_mask.any(dim=1)):
                raise ValueError("every sample must contain at least one token for each enabled context branch")
            branch_queries = query_tokens.expand(native_tokens.shape[0], -1, -1)
            branch_attention: Tensor | None = None
            for index, block in enumerate(self.blocks):
                branch_queries, branch_attention = block(
                    branch_queries,
                    source,
                    source_mask,
                    need_weights=index == len(self.blocks) - 1,
                )
            assert branch_attention is not None
            return branch_queries, branch_attention

        content_source = native_mask if self.num_language_tokens == 0 else native_mask & ~language_source
        content_queries, content_attention = resample(self.query_tokens, content_source)
        if self.language_query_tokens is not None:
            language_queries, language_attention = resample(self.language_query_tokens, language_source)
            queries = torch.cat((content_queries, language_queries), dim=1)
            attention_weights = torch.cat((content_attention, language_attention), dim=1)
        else:
            queries = content_queries
            attention_weights = content_attention
        queries = self.output_norm(queries)

        valid_mask = native_mask.any(dim=1, keepdim=True).expand(-1, self.num_queries).clone()
        if self.num_language_tokens:
            language_mask = torch.zeros_like(valid_mask)
            language_mask[:, self.num_content_queries :] = True
        else:
            language_mass = (attention_weights * language_source.unsqueeze(1)).sum(dim=-1)
            language_mask = (language_mass > 1e-6) & valid_mask
        normalized_attention = attention_weights * native_mask.unsqueeze(1)
        normalized_attention = normalized_attention / normalized_attention.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        query_times = torch.einsum("bqs,bs->bq", normalized_attention, projected_times)

        context = PolicyContext(
            tokens=queries,
            valid_mask=valid_mask,
            language_mask=language_mask,
            camera_ids=torch.full_like(token_type_ids[:, : self.num_queries], -1),
            token_times_s=query_times,
            family=str(family),
            adapter_version=str(adapter_version),
        )
        # token_type_ids can be shorter than num_queries; create the exact canonical shape.
        if context.camera_ids.shape[1] != self.num_queries:
            context = PolicyContext(
                tokens=context.tokens,
                valid_mask=context.valid_mask,
                language_mask=context.language_mask,
                camera_ids=torch.full(
                    (native_tokens.shape[0], self.num_queries),
                    -1,
                    dtype=torch.long,
                    device=native_tokens.device,
                ),
                token_times_s=context.token_times_s,
                family=context.family,
                adapter_version=context.adapter_version,
            )
        context.validate()
        return context


__all__ = ["LANGUAGE_TOKEN_TYPE", "LearnedQueryResampler"]
