from __future__ import annotations

import torch

from starVLA.model.framework.acrosswam2.fusion import GatedWorldFusion
from starVLA.model.framework.acrosswam2.residual_world import PredictiveWorldStudent, compute_future_loss
from starVLA.model.framework.acrosswam2.types import FutureTarget, PolicyContext, WorldPrediction


def _context(batch: int = 2, tokens: int = 4) -> PolicyContext:
    return PolicyContext(
        tokens=torch.randn(batch, tokens, 512),
        valid_mask=torch.ones(batch, tokens, dtype=torch.bool),
        language_mask=torch.tensor([[False, True, False, False]]).expand(batch, -1).clone(),
        camera_ids=torch.full((batch, tokens), -1, dtype=torch.long),
        token_times_s=torch.zeros(batch, tokens),
        family="synthetic",
        adapter_version="test",
    )


def test_direct_and_residual_have_identical_parameter_count_and_shapes() -> None:
    direct = PredictiveWorldStudent(depth=1, num_heads=8, num_world_tokens=3, max_targets=2, mode="direct")
    residual = PredictiveWorldStudent(depth=1, num_heads=8, num_world_tokens=3, max_targets=2, mode="residual")
    assert sum(p.numel() for p in direct.parameters()) == sum(p.numel() for p in residual.parameters())
    context = _context()
    times = torch.tensor([0.2, 0.4])
    for model in (direct, residual):
        prediction = model(context, times)
        assert prediction.future_tokens is not None
        assert prediction.predicted_anchor is not None
        assert prediction.future_tokens.shape == (2, 2, 3, 512)
        assert prediction.predicted_anchor.shape == (2, 2, 3, 512)


def test_gate_zero_is_exact_context_path() -> None:
    context = _context()
    world = PredictiveWorldStudent(
        depth=1, num_heads=8, num_world_tokens=3, max_targets=2, mode="residual"
    )(context, torch.tensor([0.2, 0.4]))
    fusion = GatedWorldFusion()
    no_world = fusion(context, None)
    zero_gate = fusion(context, world, gate_override=0.0)
    assert no_world.tokens.data_ptr() == context.tokens.data_ptr()
    assert zero_gate.tokens.data_ptr() == context.tokens.data_ptr()
    torch.testing.assert_close(no_world.tokens, zero_gate.tokens, rtol=0, atol=0)


def test_future_and_anchor_losses_are_masked() -> None:
    future = torch.randn(1, 2, 3, 512)
    anchor = torch.randn(1, 2, 3, 512)
    valid = torch.tensor([[[True, True, False], [True, False, False]]])
    prediction = WorldPrediction(
        future_tokens=future.clone(),
        residual_tokens=future - anchor,
        predicted_anchor=anchor.clone(),
        valid_mask=torch.ones_like(valid),
        target_times_s=torch.tensor([[0.2, 0.4]]),
        mode="residual",
    )
    target = FutureTarget(
        tokens=future,
        valid_mask=valid,
        target_times_s=torch.tensor([[0.2, 0.4]]),
        current_anchor=anchor,
    )
    losses = compute_future_loss(prediction, target)
    torch.testing.assert_close(losses["future_mse"], torch.zeros_like(losses["future_mse"]))
    torch.testing.assert_close(losses["anchor_loss"], torch.zeros_like(losses["anchor_loss"]))
    assert losses["future_loss_count"].item() == valid.sum().item() * 512


def test_all_missing_future_frames_have_zero_loss_and_gradient() -> None:
    future = torch.randn(1, 2, 3, 512, requires_grad=True)
    anchor = torch.randn(1, 2, 3, 512, requires_grad=True)
    valid = torch.zeros(1, 2, 3, dtype=torch.bool)
    times = torch.tensor([[0.2, 0.4]])
    prediction = WorldPrediction(
        future_tokens=future, residual_tokens=None, predicted_anchor=anchor,
        valid_mask=torch.ones_like(valid), target_times_s=times, mode="direct",
    )
    target = FutureTarget(
        tokens=torch.randn_like(future), valid_mask=valid, target_times_s=times,
        current_anchor=torch.randn_like(anchor),
    )
    losses = compute_future_loss(prediction, target, loss_kind="mse_cosine")
    assert losses["future_loss"].item() == losses["anchor_loss"].item() == 0.0
    assert losses["future_loss_count"].item() == losses["future_cosine_count"].item() == 0
    (losses["future_loss"] + losses["anchor_loss"]).backward()
    assert torch.count_nonzero(future.grad).item() == torch.count_nonzero(anchor.grad).item() == 0
