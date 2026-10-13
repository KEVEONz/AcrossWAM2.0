from __future__ import annotations

import copy

import torch
from torch import nn

from tools.acrosswam2.vam2_activation_checkpointing import checkpoint_blocks
from tools.acrosswam2.train_vam2_robotwin_conditioned_lowmem import lowmem_source, SOURCE


class AdapterBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = nn.Linear(8, 8).requires_grad_(False)
        self.adapter = nn.Linear(8, 8, bias=False)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x, *, conditioning):
        return x + self.dropout(self.adapter(self.frozen(x) + conditioning)).tanh()


class FrozenInputModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(8, 8).requires_grad_(False)
        self.blocks = nn.ModuleList([AdapterBlock(), AdapterBlock()])

    def forward(self, x, conditioning):
        x = self.embedding(x)
        assert not x.requires_grad
        for block in self.blocks:
            x = block(x, conditioning=conditioning)
        return x


def test_checkpointed_lora_gradients_and_rng_match_frozen_input_baseline():
    torch.manual_seed(123)
    baseline = FrozenInputModel().train()
    recomputed = copy.deepcopy(baseline)
    keys = tuple(recomputed.state_dict())
    assert checkpoint_blocks(recomputed) == 2
    assert checkpoint_blocks(recomputed) == 2
    assert tuple(recomputed.state_dict()) == keys
    x, context = torch.randn(3, 8), torch.randn(3, 8)
    outputs, gradients, rng = [], [], []
    for model in [baseline, recomputed]:
        torch.manual_seed(456)
        output = model(x, context)
        output.square().mean().backward()
        outputs.append(output.detach())
        gradients.append([p.grad.clone() for p in model.parameters() if p.requires_grad])
        rng.append(torch.get_rng_state())
    assert torch.equal(outputs[0], outputs[1])
    assert all(torch.equal(a, b) and a.abs().sum() > 0 for a, b in zip(*gradients))
    assert torch.equal(rng[0], rng[1])
    assert all(p.grad is None for p in recomputed.embedding.parameters())


def test_checkpointing_keeps_inference_identical():
    baseline = FrozenInputModel().eval()
    recomputed = copy.deepcopy(baseline)
    checkpoint_blocks(recomputed)
    with torch.no_grad():
        x, context = torch.randn(2, 8), torch.randn(2, 8)
        assert torch.equal(baseline(x, context), recomputed(x, context))


def test_pinned_lowmem_trainer_keeps_conditioning_and_future_only_loss():
    source = lowmem_source(SOURCE.read_text())
    compile(source, str(SOURCE), 'exec')
    assert 'conditioned_pair(clean, noise, sigmas)' in source
    assert 'conditioned_timesteps(sigmas, clean.shape)' in source
    assert 'future_flow_loss(prediction, target)' in source
    assert 'memory_cap_gib = limit_cuda_memory(device)' in source
    assert 'checkpoint_blocks(base)' in source
