from __future__ import annotations

import pytest
import torch

from starVLA.model.framework.acrosswam2.action_head import (
    FourStepFlowActionExpert,
    ParallelL1ActionExpert,
)
from starVLA.model.framework.acrosswam2.types import ActionCondition
from starVLA.model.framework.acrosswam2.runner import AcrossWAM2Runner


def _inputs(batch: int = 2, horizon: int = 3, action_dim: int = 4, state_dim: int = 5):
    condition = ActionCondition(
        tokens=torch.randn(batch, 6, 512),
        valid_mask=torch.ones(batch, 6, dtype=torch.bool),
        language_mask=torch.tensor([[False, False, False, False, True, True]]).expand(batch, -1).clone(),
        world_gate=torch.tensor(0.0),
    )
    state = torch.randn(batch, state_dim)
    state_mask = torch.ones(batch, state_dim, dtype=torch.bool)
    actions = torch.rand(batch, horizon, action_dim) * 2 - 1
    actions_mask = torch.ones_like(actions, dtype=torch.bool)
    actions_mask[0, -1, -1] = False
    embodiment = torch.zeros(batch, dtype=torch.long)
    hz = torch.full((batch,), 20.0)
    return condition, state, state_mask, actions, actions_mask, embodiment, hz


@pytest.mark.parametrize("kind", ["l1", "flow"])
def test_action_expert_forward_backward(kind: str) -> None:
    inputs = _inputs()
    cls = ParallelL1ActionExpert if kind == "l1" else FourStepFlowActionExpert
    kwargs = dict(action_dim=4, state_dim=5, horizon=3, depth=1, num_heads=8)
    if kind == "flow":
        kwargs["inference_steps"] = 2
    model = cls(**kwargs)
    output = model.compute_loss(*inputs)
    assert output["action_loss"].ndim == 0
    assert torch.isfinite(output["action_loss"])
    output["action_loss"].backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


@torch.no_grad()
def test_action_prediction_shapes_and_flow_seed() -> None:
    condition, state, state_mask, _, _, embodiment, hz = _inputs()
    l1 = ParallelL1ActionExpert(action_dim=4, state_dim=5, horizon=3, depth=1, num_heads=8).eval()
    assert l1.predict(condition, state, state_mask, embodiment, hz).shape == (2, 3, 4)

    flow = FourStepFlowActionExpert(
        action_dim=4, state_dim=5, horizon=3, depth=1, num_heads=8, inference_steps=2
    ).eval()
    first = flow.predict(
        condition,
        state,
        state_mask,
        embodiment,
        hz,
        generator=torch.Generator().manual_seed(9),
    )
    second = flow.predict(
        condition,
        state,
        state_mask,
        embodiment,
        hz,
        generator=torch.Generator().manual_seed(9),
    )
    assert first.shape == (2, 3, 4)
    torch.testing.assert_close(first, second)


def test_validation_runner_forwards_explicit_flow_generator() -> None:
    class NoiseBackend:
        def predict_from_train_batch(self, batch, generator=None):
            return torch.randn(batch["actions"].shape, generator=generator)

    runner = AcrossWAM2Runner(NoiseBackend())  # type: ignore[arg-type]
    batch = {
        "actions": torch.zeros(2, 3, 4),
        "actions_mask": torch.ones(2, 3, 4, dtype=torch.bool),
    }
    first, _, _ = runner.infer_step_with_aligned_targets_from_train_batch(
        batch, generator=torch.Generator().manual_seed(20261004)
    )
    second, _, _ = runner.infer_step_with_aligned_targets_from_train_batch(
        batch, generator=torch.Generator().manual_seed(20261004)
    )
    torch.testing.assert_close(first, second)


@torch.no_grad()
def test_explicit_language_film_changes_action_prediction() -> None:
    condition, state, state_mask, _, _, embodiment, hz = _inputs()
    model = ParallelL1ActionExpert(
        action_dim=4,
        state_dim=5,
        horizon=3,
        depth=1,
        num_heads=8,
        language_fusion="film",
    ).eval()
    first = model.predict(condition, state, state_mask, embodiment, hz)
    changed = ActionCondition(
        tokens=condition.tokens.clone(),
        valid_mask=condition.valid_mask,
        language_mask=condition.language_mask,
        world_gate=condition.world_gate,
    )
    changed.tokens[:, -2:] += 2.0 * torch.randn_like(changed.tokens[:, -2:])
    second = model.predict(changed, state, state_mask, embodiment, hz)
    assert not torch.allclose(first, second)


def test_e2w_action_capacity_matches_registered_target() -> None:
    model = ParallelL1ActionExpert(
        action_dim=32,
        state_dim=32,
        horizon=50,
        hidden_dim=512,
        depth=9,
        num_heads=8,
        ffn_ratio=1885 / 512,
    )
    actual = sum(parameter.numel() for parameter in model.parameters())
    target = 36_690_464
    assert actual == 36_688_997
    assert abs(actual - target) / target < 0.01
