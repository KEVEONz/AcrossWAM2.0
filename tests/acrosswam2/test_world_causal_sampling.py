from dataclasses import dataclass
from types import SimpleNamespace

import torch

from tools.acrosswam2.evaluate_world_causal_gates import _predict_modes


@dataclass
class FakeWorld:
    future_tokens: torch.Tensor
    valid_mask: torch.Tensor


def test_counterfactual_arms_share_flow_noise_without_consuming_training_rng():
    context = SimpleNamespace(tokens=torch.zeros(2, 1, 3))
    world = FakeWorld(torch.ones(2, 2, 1, 3), torch.ones(2, 2, 1, dtype=torch.bool))
    backend = SimpleNamespace(
        adapter=SimpleNamespace(encode_train=lambda batch: context),
        _target_times=lambda *args: torch.tensor([.2, .4]),
        world=lambda *args: world,
        fusion=lambda *args, **kwargs: context,
        action_expert=SimpleNamespace(predict=lambda *args, generator: torch.randn(2, 3, generator=generator)),
    )
    batch = {key: torch.zeros(2, 1) for key in ['state', 'state_mask', 'embodiment_id', 'action_hz']}
    before = torch.random.get_rng_state().clone()
    predictions = _predict_modes(SimpleNamespace(policy_backend=backend), batch, sampling_seed=19)
    assert torch.equal(before, torch.random.get_rng_state())
    for prediction in predictions.values():
        torch.testing.assert_close(prediction, predictions['default'], rtol=0, atol=0)
    again = _predict_modes(SimpleNamespace(policy_backend=backend), batch, sampling_seed=20)
    assert not torch.equal(again['default'], predictions['default'])
