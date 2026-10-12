from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from starVLA.model.framework.acrosswam2.adapters import build_vlm_family_adapter
from starVLA.model.framework.acrosswam2.adapters.qwen3vl import Qwen3VLPolicyAdapter
from starVLA.model.framework.acrosswam2.config import ContextConfig


IMAGE_TOKEN_ID = 99


class _FakeBackbone(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.visual = nn.Linear(1, 1)
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList(nn.Linear(hidden_size, hidden_size) for _ in range(2))
        self.embedding = nn.Embedding(128, hidden_size)

    def forward(
        self,
        input_ids,
        attention_mask,
        pixel_values,
        image_grid_thw=None,
        use_cache=False,
        return_dict=True,
    ):
        del attention_mask, image_grid_thw, use_cache, return_dict
        hidden = self.embedding(input_ids)
        hidden = self.language_model.layers[0](hidden)
        hidden = self.language_model.layers[1](hidden)
        return SimpleNamespace(last_hidden_state=hidden + pixel_values.mean() * 0.0)


class _FakeModel(nn.Module):
    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(hidden_size=hidden_size),
            image_token_id=IMAGE_TOKEN_ID,
        )
        self.model = _FakeBackbone(hidden_size)
        self.gradient_checkpointing_was_enabled = False

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing_was_enabled = True


class _FakeTokenizer:
    padding_side = "right"


class _FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = _FakeTokenizer()

    def apply_chat_template(self, messages, **kwargs):
        del kwargs
        assert len(messages) == 1
        image_count = sum(item["type"] == "image" for item in messages[0][0]["content"])
        assert image_count == 2
        return {
            "input_ids": torch.tensor([[1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2, IMAGE_TOKEN_ID, 3, 4]]),
            "attention_mask": torch.ones(1, 7, dtype=torch.long),
            "pixel_values": torch.zeros(2, 3, 2, 2),
            "image_grid_thw": torch.tensor([[1, 2, 2], [1, 1, 1]]),
        }


def _adapter(**kwargs) -> Qwen3VLPolicyAdapter:
    return Qwen3VLPolicyAdapter(
        model_path="synthetic-qwen3vl",
        context_cfg=ContextConfig(num_tokens=8, num_layers=1, num_heads=8, num_language_tokens=2),
        model=_FakeModel(),
        processor=_FakeProcessor(),
        **kwargs,
    )


def _batch():
    return {
        "input_ids": torch.tensor(
            [
                [1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2, IMAGE_TOKEN_ID, 3, 4],
                [5, IMAGE_TOKEN_ID, 6, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 7, 0],
            ]
        ),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0]]),
        "pixel_values": torch.zeros(4, 3, 2, 2),
        "image_grid_thw": torch.ones(4, 3, dtype=torch.long),
        "camera_ids": torch.tensor([[0, 1], [0, 1]]),
    }


def test_qwen3vl_train_forward_backward_uses_canonical_context() -> None:
    adapter = _adapter()
    context = adapter.encode_train(_batch())
    assert context.tokens.shape == (2, 8, 512)
    assert context.valid_mask.all()
    assert torch.equal(context.language_mask[:, -2:], torch.ones(2, 2, dtype=torch.bool))
    assert not context.language_mask[:, :-2].any()
    assert context.family == "qwen3vl"
    assert context.adapter_version.endswith("language-slots")
    context.tokens.square().mean().backward()
    assert adapter.model.model.embedding.weight.grad is not None
    assert adapter.resampler.input_projection.weight.grad is not None


def test_qwen3vl_camera_runs_are_mapped_and_mismatch_fails_closed() -> None:
    adapter = _adapter()
    ids = _batch()["input_ids"]
    cameras = adapter._native_camera_ids(ids, torch.tensor([[4, 7], [2, 9]]))
    assert cameras[0].tolist() == [-1, 4, 4, -1, 7, -1, -1]
    assert cameras[1].tolist() == [-1, 2, -1, 9, 9, -1, -1]
    with pytest.raises(ValueError, match="run count"):
        adapter._native_camera_ids(ids, torch.tensor([[0, -1], [0, 1]]))


def test_qwen3vl_inference_uses_same_processor_and_camera_contract() -> None:
    adapter = _adapter()
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    context = adapter.encode_inference(
        [
            {
                "primary_image": [image],
                "wrist_image": [image],
                "lang": "move the red block",
                "embodiment_id": 0,
                "action_hz": 20.0,
            }
        ]
    )
    assert context.tokens.shape == (1, 8, 512)
    assert adapter.processor.tokenizer.padding_side == "left"


def test_qwen3vl_freeze_and_last_k_policy() -> None:
    adapter = _adapter(freeze_vision=True, freeze_text=True)
    assert not any(parameter.requires_grad for parameter in adapter.model.parameters())
    adapter.set_trainable_policy("last-1")
    assert all(parameter.requires_grad for parameter in adapter.resampler.parameters())
    assert not any(parameter.requires_grad for parameter in adapter.model.model.language_model.layers[0].parameters())
    assert all(parameter.requires_grad for parameter in adapter.model.model.language_model.layers[1].parameters())


def test_adapter_factory_rejects_unknown_family_without_core_special_case() -> None:
    with pytest.raises(ValueError, match="unsupported VLM family"):
        build_vlm_family_adapter(
            "unknown",
            model_path="unused",
            context_cfg=ContextConfig(),
            freeze_vision=False,
            freeze_text=False,
            gradient_checkpointing=False,
        )
