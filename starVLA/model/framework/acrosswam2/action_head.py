from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .types import ActionCondition, CONTEXT_DIM


def _validate_action_inputs(
    condition: ActionCondition,
    state: Tensor,
    state_mask: Tensor,
    embodiment_id: Tensor,
    action_hz: Tensor,
) -> None:
    condition.validate()
    batch = condition.tokens.shape[0]
    if state.ndim != 2 or state.shape[0] != batch or state_mask.shape != state.shape:
        raise ValueError("state and state_mask must have shape [B,S]")
    if state_mask.dtype is not torch.bool:
        raise TypeError("state_mask must be bool")
    if embodiment_id.shape != (batch,) or action_hz.shape != (batch,):
        raise ValueError("embodiment_id and action_hz must have shape [B]")


class _ActionDecoder(nn.Module):
    def __init__(
        self,
        action_dim: int,
        state_dim: int,
        horizon: int,
        hidden_dim: int,
        depth: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        num_embodiments: int = 64,
        language_fusion: str = "none",
    ) -> None:
        super().__init__()
        if hidden_dim != CONTEXT_DIM:
            raise ValueError("AcrossWAM2 v1 action hidden_dim must be 512")
        if ffn_ratio <= 0:
            raise ValueError("action ffn_ratio must be positive")
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        self.horizon = int(horizon)
        self.hidden_dim = int(hidden_dim)
        if language_fusion not in {"none", "film"}:
            raise ValueError("language_fusion must be none or film")
        self.language_fusion = language_fusion
        self.action_queries = nn.Parameter(torch.empty(1, horizon, hidden_dim))
        self.state_projection = nn.Linear(state_dim, hidden_dim)
        self.embodiment_embedding = nn.Embedding(num_embodiments, hidden_dim)
        self.hz_projection = nn.Sequential(nn.Linear(1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=int(round(ffn_ratio * hidden_dim)),
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=depth, norm=nn.LayerNorm(hidden_dim))
        if language_fusion == "film":
            self.language_norm = nn.LayerNorm(hidden_dim)
            self.language_to_film = nn.Linear(hidden_dim, 2 * hidden_dim)
            nn.init.normal_(self.language_to_film.weight, std=0.02)
            nn.init.zeros_(self.language_to_film.bias)
        else:
            self.language_norm = None
            self.language_to_film = None
        nn.init.normal_(self.action_queries, std=hidden_dim**-0.5)

    def base_queries(
        self,
        state: Tensor,
        state_mask: Tensor,
        embodiment_id: Tensor,
        action_hz: Tensor,
    ) -> Tensor:
        masked_state = state * state_mask.to(dtype=state.dtype)
        queries = self.action_queries.expand(state.shape[0], -1, -1)
        metadata = (
            self.state_projection(masked_state)
            + self.embodiment_embedding(embodiment_id.clamp(min=0, max=self.embodiment_embedding.num_embeddings - 1))
            + self.hz_projection(action_hz.clamp_min(1e-6).log().unsqueeze(-1))
        )
        return queries + metadata[:, None, :]

    def forward(self, queries: Tensor, condition: ActionCondition) -> Tensor:
        if self.language_fusion == "film":
            if torch.any(~condition.language_mask.any(dim=1)):
                raise ValueError("language_fusion=film requires at least one valid language token per sample")
            language_weight = condition.language_mask.to(dtype=condition.tokens.dtype)
            language_summary = (condition.tokens * language_weight.unsqueeze(-1)).sum(dim=1)
            language_summary = language_summary / language_weight.sum(dim=1, keepdim=True).clamp_min(1)
            assert self.language_norm is not None and self.language_to_film is not None
            scale, shift = torch.tanh(self.language_to_film(self.language_norm(language_summary))).chunk(2, dim=-1)
            queries = queries * (1.0 + scale[:, None, :]) + shift[:, None, :]
        return self.decoder(
            tgt=queries,
            memory=condition.tokens,
            memory_key_padding_mask=~condition.valid_mask,
        )


class ActionExpertAdapter(ABC, nn.Module):
    @abstractmethod
    def compute_loss(
        self,
        condition: ActionCondition,
        state: Tensor,
        state_mask: Tensor,
        actions: Tensor,
        actions_mask: Tensor,
        embodiment_id: Tensor,
        action_hz: Tensor,
    ) -> dict[str, Tensor]:
        raise NotImplementedError

    @abstractmethod
    def predict(
        self,
        condition: ActionCondition,
        state: Tensor,
        state_mask: Tensor,
        embodiment_id: Tensor,
        action_hz: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        raise NotImplementedError


class ParallelL1ActionExpert(ActionExpertAdapter):
    def __init__(
        self,
        action_dim: int = 32,
        state_dim: int = 32,
        horizon: int = 50,
        hidden_dim: int = CONTEXT_DIM,
        depth: int = 4,
        num_heads: int = 8,
        ffn_ratio: float = 4.0,
        language_fusion: str = "none",
    ) -> None:
        super().__init__()
        self.core = _ActionDecoder(
            action_dim,
            state_dim,
            horizon,
            hidden_dim,
            depth,
            num_heads,
            ffn_ratio=ffn_ratio,
            language_fusion=language_fusion,
        )
        self.output = nn.Linear(hidden_dim, action_dim)

    def _forward(
        self,
        condition: ActionCondition,
        state: Tensor,
        state_mask: Tensor,
        embodiment_id: Tensor,
        action_hz: Tensor,
    ) -> Tensor:
        _validate_action_inputs(condition, state, state_mask, embodiment_id, action_hz)
        queries = self.core.base_queries(state, state_mask, embodiment_id, action_hz)
        return torch.tanh(self.output(self.core(queries, condition)))

    def compute_loss(
        self,
        condition: ActionCondition,
        state: Tensor,
        state_mask: Tensor,
        actions: Tensor,
        actions_mask: Tensor,
        embodiment_id: Tensor,
        action_hz: Tensor,
    ) -> dict[str, Tensor]:
        prediction = self._forward(condition, state, state_mask, embodiment_id, action_hz)
        if actions.shape != prediction.shape or actions_mask.shape != actions.shape:
            raise ValueError("actions/actions_mask must match predicted [B,H,A]")
        if actions_mask.dtype is not torch.bool:
            raise TypeError("actions_mask must be bool")
        pointwise = F.smooth_l1_loss(prediction, actions, reduction="none")
        total = pointwise.masked_fill(~actions_mask, 0).sum()
        count = actions_mask.sum().to(dtype=total.dtype)
        loss = total / count.clamp_min(1)
        absolute_sum = (prediction - actions).abs().masked_fill(~actions_mask, 0).sum()
        squared_sum = (prediction - actions).square().masked_fill(~actions_mask, 0).sum()
        return {
            "action_loss": loss,
            "action_loss_sum": total,
            "action_loss_count": count,
            "action_l1": absolute_sum / count.clamp_min(1),
            "action_mse": squared_sum / count.clamp_min(1),
            "predicted_actions": prediction,
        }

    def predict(
        self,
        condition: ActionCondition,
        state: Tensor,
        state_mask: Tensor,
        embodiment_id: Tensor,
        action_hz: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        del generator
        return self._forward(condition, state, state_mask, embodiment_id, action_hz)


class FourStepFlowActionExpert(ActionExpertAdapter):
    def __init__(
        self,
        action_dim: int = 32,
        state_dim: int = 32,
        horizon: int = 50,
        hidden_dim: int = CONTEXT_DIM,
        depth: int = 4,
        num_heads: int = 8,
        ffn_ratio: float = 4.0,
        inference_steps: int = 4,
        train_time_alpha: float = 1.5,
        train_time_beta: float = 1.5,
        language_fusion: str = "none",
    ) -> None:
        super().__init__()
        if inference_steps <= 0:
            raise ValueError("inference_steps must be positive")
        if train_time_alpha <= 0 or train_time_beta <= 0:
            raise ValueError("flow training-time Beta parameters must be positive")
        self.core = _ActionDecoder(
            action_dim,
            state_dim,
            horizon,
            hidden_dim,
            depth,
            num_heads,
            ffn_ratio=ffn_ratio,
            language_fusion=language_fusion,
        )
        self.noisy_action_projection = nn.Linear(action_dim, hidden_dim)
        self.time_projection = nn.Sequential(nn.Linear(1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.velocity_output = nn.Linear(hidden_dim, action_dim)
        self.inference_steps = int(inference_steps)
        self.train_time_alpha = float(train_time_alpha)
        self.train_time_beta = float(train_time_beta)

    def _velocity(
        self,
        noisy_actions: Tensor,
        time: Tensor,
        condition: ActionCondition,
        state: Tensor,
        state_mask: Tensor,
        embodiment_id: Tensor,
        action_hz: Tensor,
    ) -> Tensor:
        _validate_action_inputs(condition, state, state_mask, embodiment_id, action_hz)
        if noisy_actions.ndim != 3 or noisy_actions.shape[:2] != (
            state.shape[0],
            self.core.horizon,
        ):
            raise ValueError("noisy_actions must have shape [B,H,A]")
        if time.shape != (state.shape[0],):
            raise ValueError("time must have shape [B]")
        queries = self.core.base_queries(state, state_mask, embodiment_id, action_hz)
        queries = queries + self.noisy_action_projection(noisy_actions) + self.time_projection(time[:, None])[:, None]
        return self.velocity_output(self.core(queries, condition))

    def compute_loss(
        self,
        condition: ActionCondition,
        state: Tensor,
        state_mask: Tensor,
        actions: Tensor,
        actions_mask: Tensor,
        embodiment_id: Tensor,
        action_hz: Tensor,
    ) -> dict[str, Tensor]:
        if actions.shape != actions_mask.shape or actions_mask.dtype is not torch.bool:
            raise ValueError("actions and bool actions_mask must share [B,H,A]")
        noise = torch.randn_like(actions)
        # One independent time per example, drawn from the config-frozen symmetric Beta schedule.
        time = torch.distributions.Beta(self.train_time_alpha, self.train_time_beta).sample(
            (actions.shape[0],)
        ).to(
            device=actions.device, dtype=actions.dtype
        )
        noisy = (1.0 - time[:, None, None]) * noise + time[:, None, None] * actions
        target_velocity = actions - noise
        predicted_velocity = self._velocity(
            noisy,
            time,
            condition,
            state,
            state_mask,
            embodiment_id,
            action_hz,
        )
        squared = (predicted_velocity - target_velocity).square().masked_fill(~actions_mask, 0)
        total = squared.sum()
        count = actions_mask.sum().to(dtype=total.dtype)
        return {
            "action_loss": total / count.clamp_min(1),
            "action_loss_sum": total,
            "action_loss_count": count,
            "flow_time_mean": time.mean(),
        }

    def predict(
        self,
        condition: ActionCondition,
        state: Tensor,
        state_mask: Tensor,
        embodiment_id: Tensor,
        action_hz: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        device, dtype = condition.tokens.device, condition.tokens.dtype
        noisy = torch.randn(
            state.shape[0],
            self.core.horizon,
            self.core.action_dim,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        step_size = 1.0 / self.inference_steps
        for index in range(self.inference_steps):
            time = torch.full((state.shape[0],), index * step_size, device=device, dtype=dtype)
            velocity = self._velocity(
                noisy,
                time,
                condition,
                state,
                state_mask,
                embodiment_id,
                action_hz,
            )
            noisy = noisy + step_size * velocity
        return noisy.clamp(-1, 1)


def build_action_expert(
    *,
    kind: str,
    action_dim: int,
    state_dim: int,
    horizon: int,
    hidden_dim: int,
    depth: int,
    num_heads: int,
    ffn_ratio: float,
    flow_steps: int,
    flow_train_time_alpha: float = 1.5,
    flow_train_time_beta: float = 1.5,
    language_fusion: str = "none",
) -> ActionExpertAdapter:
    common = dict(
        action_dim=action_dim,
        state_dim=state_dim,
        horizon=horizon,
        hidden_dim=hidden_dim,
        depth=depth,
        num_heads=num_heads,
        ffn_ratio=ffn_ratio,
        language_fusion=language_fusion,
    )
    if kind == "l1":
        return ParallelL1ActionExpert(**common)
    if kind == "flow":
        return FourStepFlowActionExpert(
            **common,
            inference_steps=flow_steps,
            train_time_alpha=flow_train_time_alpha,
            train_time_beta=flow_train_time_beta,
        )
    raise ValueError(f"unknown action expert kind: {kind}")


__all__ = [
    "ActionExpertAdapter",
    "FourStepFlowActionExpert",
    "ParallelL1ActionExpert",
    "build_action_expert",
]
