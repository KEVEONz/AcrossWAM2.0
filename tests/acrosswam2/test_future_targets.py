from __future__ import annotations

import pytest
import torch

from starVLA.model.framework.acrosswam2.targets import (
    FrozenFutureTargetEncoder,
    SyntheticPatchEncoder,
    build_world_target,
    select_future_frame_indices,
)


def test_physical_time_selection_at_20hz() -> None:
    times = torch.arange(9, dtype=torch.float32).unsqueeze(0) / 20.0
    valid = torch.ones_like(times, dtype=torch.bool)
    target_times = torch.tensor([[0.2, 0.4]])
    indices, selected = select_future_frame_indices(times, valid, target_times, tolerance_s=0.026)
    assert indices.tolist() == [[4, 8]]
    assert selected.all()


def test_physical_time_selection_at_10hz_and_tail_mask() -> None:
    times = torch.tensor([[0.0, 0.1, 0.2, 0.3, 0.4], [0.0, 0.1, 0.2, 0.3, 0.4]])
    valid = torch.tensor([[True] * 5, [True, True, True, False, False]])
    targets = torch.tensor([[0.2, 0.4], [0.2, 0.4]])
    indices, selected = select_future_frame_indices(times, valid, targets, tolerance_s=0.051)
    assert indices[0].tolist() == [2, 4]
    assert selected.tolist() == [[True, True], [True, False]]


def test_target_encoder_shapes_and_residual_identity() -> None:
    encoder = FrozenFutureTargetEncoder(
        encoder_name="synthetic_patch",
        num_slots=4,
        max_time_error_s=0.051,
    )
    video = torch.rand(2, 5, 3, 32, 32)
    times = torch.arange(5, dtype=torch.float32).unsqueeze(0).expand(2, -1) / 10.0
    valid = torch.ones(2, 5, dtype=torch.bool)
    targets = torch.tensor([[0.2, 0.4], [0.2, 0.4]])
    target = encoder(video, times, valid, targets)
    assert target.tokens.shape == (2, 2, 4, 512)
    residual = build_world_target(target, "residual")
    reconstructed = target.current_anchor + residual
    torch.testing.assert_close(reconstructed, build_world_target(target, "direct"))


def test_non_monotonic_video_time_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-decreasing"):
        select_future_frame_indices(
            torch.tensor([[0.0, 0.2, 0.1]]),
            torch.ones(1, 3, dtype=torch.bool),
            torch.tensor([[0.2]]),
            tolerance_s=0.1,
        )


def test_projection_is_deterministic_and_does_not_change_global_rng() -> None:
    class WiderSynthetic(SyntheticPatchEncoder):
        def __init__(self) -> None:
            super().__init__(output_dim=768, patch_size=16)

    encoder_one = WiderSynthetic()
    encoder_two = WiderSynthetic()
    torch.manual_seed(17)
    expected = torch.rand(3)
    torch.manual_seed(17)
    first = FrozenFutureTargetEncoder(
        encoder_name="test_wide",
        encoder=encoder_one,
        encoder_dim=768,
        num_slots=4,
    )
    actual = torch.rand(3)
    second = FrozenFutureTargetEncoder(
        encoder_name="test_wide",
        encoder=encoder_two,
        encoder_dim=768,
        num_slots=4,
    )
    torch.testing.assert_close(expected, actual)
    torch.testing.assert_close(first.output_projection.weight, second.output_projection.weight)
    assert not first.output_projection.weight.requires_grad


def test_configured_encoder_dim_must_match_native_dim() -> None:
    with pytest.raises(ValueError, match="does not match native_dim"):
        FrozenFutureTargetEncoder(
            encoder_name="test",
            encoder=SyntheticPatchEncoder(output_dim=512),
            encoder_dim=768,
            num_slots=4,
        )
