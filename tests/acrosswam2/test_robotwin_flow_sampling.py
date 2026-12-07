from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples.Robotwin.eval_files.model2robotwin_interface import ModelClient, _SlotState
from starVLA.model.framework.acrosswam2_framework import AcrossWAM2Framework


class _FakeRunner:
    def predict_action(self, examples, *, generator=None):
        del examples
        return {"normalized_actions": torch.randn(4, generator=generator)}


def test_flow_seed_is_scoped_to_one_request():
    policy = AcrossWAM2Framework.__new__(AcrossWAM2Framework)
    torch.nn.Module.__init__(policy)
    policy.policy_cfg = SimpleNamespace(action=SimpleNamespace(kind="flow"))
    policy.policy_backend = torch.nn.Linear(1, 1)
    policy.policy_runner = _FakeRunner()
    policy._flow_sampling_seed = 7
    policy._flow_sampling_generator = None
    policy._flow_sampling_generator_device = None

    first = policy.predict_action([], flow_sample_seed=123)["normalized_actions"]
    second = policy.predict_action([], flow_sample_seed=123)["normalized_actions"]
    third = policy.predict_action([], flow_sample_seed=124)["normalized_actions"]
    assert torch.equal(first, second)
    assert not torch.equal(first, third)
    with pytest.raises(ValueError, match="flow_sample_seed"):
        policy.predict_action([], flow_sample_seed=-1)


class _FakeServer:
    def __init__(self):
        self.seeds = []

    def predict_action(self, request):
        self.seeds.append(request["flow_sample_seed"])
        return {"data": {"normalized_actions": np.zeros((1, 2, 1), dtype=np.float32)}}


def test_robotwin_flow_seed_resets_per_episode(monkeypatch):
    client = ModelClient.__new__(ModelClient)
    client.deterministic_flow_sampling = True
    client.client = _FakeServer()
    client._slot_states = {}
    client.action_ensemble = False
    client.replan_steps = 2
    client.action_norm_stats = {}
    client.action_binary_indices = ()
    client.passthrough_indices = ()
    client.action_invert_indices = ()
    monkeypatch.setattr(client, "_prepare_example", lambda example: example)
    monkeypatch.setattr(client, "_build_infer_example", lambda example: example)
    monkeypatch.setattr(client, "unnormalize_actions", lambda **kwargs: kwargs["normalized_actions"])
    monkeypatch.setattr(client, "_remap_action_for_robotwin_env", lambda action: action)

    client.reset(slot_id=0, episode_seed=123)
    for _ in range(3):
        client.step_batch([{"lang": "task"}], slot_ids=[0])
    assert client.client.seeds == [123_000_000, 123_000_001]
    client.reset(slot_id=0, episode_seed=123)
    client.step_batch([{"lang": "task"}], slot_ids=[0])
    assert client.client.seeds[-1] == 123_000_000
    assert client._get_slot_state(0).query_count == 1
    with pytest.raises(ValueError, match="episode seed"):
        client.reset(slot_id=0)
