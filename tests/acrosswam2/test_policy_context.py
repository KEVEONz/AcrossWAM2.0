from __future__ import annotations

import pytest
import torch

from starVLA.model.framework.acrosswam2.policy_context import LANGUAGE_TOKEN_TYPE, LearnedQueryResampler


@pytest.mark.parametrize("input_dim", [64, 1024, 1536])
def test_different_native_widths_map_to_canonical_contract(input_dim: int) -> None:
    torch.manual_seed(7)
    model = LearnedQueryResampler(input_dim, num_queries=8, num_layers=1, num_heads=8)
    tokens = torch.randn(2, 11, input_dim)
    valid = torch.tensor([[True] * 9 + [False] * 2, [True] * 11])
    token_types = torch.zeros(2, 11, dtype=torch.long)
    token_types[:, 5:8] = LANGUAGE_TOKEN_TYPE
    camera_ids = torch.zeros(2, 11, dtype=torch.long)
    camera_ids[:, 5:8] = -1
    times = torch.zeros(2, 11)
    context = model(
        tokens,
        valid,
        token_types,
        camera_ids,
        times,
        family=f"synthetic-{input_dim}",
        adapter_version="test-v1",
    )
    assert context.tokens.shape == (2, 8, 512)
    assert context.valid_mask.shape == (2, 8)
    assert context.language_mask.any()
    context.validate()


def test_padding_values_do_not_change_output_in_eval_mode() -> None:
    torch.manual_seed(11)
    model = LearnedQueryResampler(32, num_queries=4, num_layers=1, num_heads=8).eval()
    tokens = torch.randn(1, 6, 32)
    valid = torch.tensor([[True, True, True, False, False, False]])
    token_types = torch.zeros(1, 6, dtype=torch.long)
    cameras = torch.zeros(1, 6, dtype=torch.long)
    times = torch.zeros(1, 6)
    first = model(tokens, valid, token_types, cameras, times, family="x", adapter_version="1")
    changed = tokens.clone()
    changed[:, 3:] = torch.randn_like(changed[:, 3:]) * 1000
    second = model(changed, valid, token_types, cameras, times, family="x", adapter_version="1")
    torch.testing.assert_close(first.tokens, second.tokens, atol=1e-5, rtol=1e-5)


def test_empty_source_is_rejected() -> None:
    model = LearnedQueryResampler(16, num_queries=4, num_layers=1, num_heads=8)
    with pytest.raises(ValueError, match="at least one"):
        model(
            torch.zeros(1, 3, 16),
            torch.zeros(1, 3, dtype=torch.bool),
            torch.zeros(1, 3, dtype=torch.long),
            torch.zeros(1, 3, dtype=torch.long),
            torch.zeros(1, 3),
            family="x",
            adapter_version="1",
        )


def test_explicit_language_slots_are_isolated_and_typed() -> None:
    torch.manual_seed(19)
    model = LearnedQueryResampler(
        32,
        num_queries=8,
        num_layers=1,
        num_heads=8,
        num_language_tokens=2,
    ).eval()
    tokens = torch.randn(1, 9, 32)
    valid = torch.ones(1, 9, dtype=torch.bool)
    token_types = torch.zeros(1, 9, dtype=torch.long)
    token_types[:, -3:] = LANGUAGE_TOKEN_TYPE
    cameras = torch.zeros(1, 9, dtype=torch.long)
    cameras[:, -3:] = -1
    times = torch.zeros(1, 9)
    first = model(tokens, valid, token_types, cameras, times, family="x", adapter_version="2")
    changed_tokens = tokens.clone()
    changed_tokens[:, -3:] += 5.0
    second = model(changed_tokens, valid, token_types, cameras, times, family="x", adapter_version="2")

    expected_language_mask = torch.tensor([[False] * 6 + [True] * 2])
    assert torch.equal(first.language_mask, expected_language_mask)
    torch.testing.assert_close(first.tokens[:, :6], second.tokens[:, :6], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(first.tokens[:, 6:], second.tokens[:, 6:])
