from __future__ import annotations

from types import SimpleNamespace

import torch
from safetensors import safe_open
from accelerate import Accelerator

from starVLA.training.train_starvla import VLATrainer


class _CompactExternalModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.deploy = torch.nn.Linear(3, 2)
        self.deploy_alias = torch.nn.Linear(3, 2, bias=False)
        self.deploy_alias.weight = self.deploy.weight
        self.target_encoder = torch.nn.Linear(3, 2)
        self.target_encoder.requires_grad_(False)

    def forward(self, value):
        return self.deploy(value)

    def allowed_checkpoint_missing_prefixes(self):
        return ("target_encoder.",)

    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)
        for key in tuple(state):
            if key.startswith("target_encoder."):
                state.pop(key)
        return state

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if strict:
            state_dict = dict(state_dict)
            for key, value in self.target_encoder.state_dict().items():
                state_dict.setdefault(f"target_encoder.{key}", value)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


def _cfg(tmp_path):
    return SimpleNamespace(
        output_dir=str(tmp_path),
        seed=7,
        trackers=[],
        trainer=SimpleNamespace(
            selection_metric="val/action_mse",
            selection_mode="min",
            selection_min_delta=0.0,
            resume_from_checkpoint=None,
            pretrained_checkpoint=None,
            load_pretrained_policy_flow=False,
        ),
        datasets=SimpleNamespace(vla_data=SimpleNamespace(per_device_batch_size=1)),
    )


def _trainer(tmp_path):
    accelerator = Accelerator(cpu=True)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model, optimizer = accelerator.prepare(model, optimizer)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    trainer = VLATrainer(
        cfg=_cfg(tmp_path),
        model=model,
        vla_train_dataloader=[torch.zeros(1)],
        optimizer=optimizer,
        lr_scheduler=scheduler,
        accelerator=accelerator,
    )
    trainer.checkpoint_dir = str(tmp_path / "checkpoints")
    (tmp_path / "checkpoints").mkdir()
    return trainer


def test_best_metric_selection_direction(tmp_path) -> None:
    trainer = _trainer(tmp_path)
    trainer.completed_steps = 1
    assert trainer._is_better_checkpoint({"val/action_mse": 0.5})
    assert not trainer._is_better_checkpoint({"val/action_mse": 0.6})
    assert trainer._is_better_checkpoint({"val/action_mse": 0.4})
    assert trainer.best_metric == 0.4
    assert trainer.best_metric_step == 1


def test_checkpoint_marker_and_model_state_restore(tmp_path) -> None:
    trainer = _trainer(tmp_path)
    trainer.completed_steps = 7
    trainer.best_metric = 0.25
    trainer.best_metric_step = 6
    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    expected = {name: value.detach().clone() for name, value in unwrapped.state_dict().items()}
    checkpoint = trainer._save_checkpoint(kind="periodic", metrics={"val/action_mse": 0.3})
    assert (checkpoint / "checkpoint_complete.json").exists()
    assert (checkpoint / "trainer_state.json").exists()
    assert (checkpoint / "model.safetensors").exists()
    assert not (checkpoint / "pytorch_model.pt").exists()
    with torch.no_grad():
        for parameter in unwrapped.parameters():
            parameter.add_(10)
    trainer._pending_resume_checkpoint = str(checkpoint)
    trainer.completed_steps = 0
    trainer._resume_training_state_if_requested()
    assert trainer.completed_steps == 7
    assert trainer.best_metric == 0.25
    for name, value in unwrapped.state_dict().items():
        torch.testing.assert_close(value, expected[name])


def test_compact_external_model_resume_restores_deployable_state_strictly(tmp_path) -> None:
    accelerator = Accelerator(cpu=True)
    model = _CompactExternalModel()
    optimizer = torch.optim.AdamW(model.deploy.parameters(), lr=1e-3)
    model, optimizer = accelerator.prepare(model, optimizer)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    trainer = VLATrainer(
        cfg=_cfg(tmp_path),
        model=model,
        vla_train_dataloader=[torch.zeros(1)],
        optimizer=optimizer,
        lr_scheduler=scheduler,
        accelerator=accelerator,
    )
    trainer.checkpoint_dir = str(tmp_path / "checkpoints")
    (tmp_path / "checkpoints").mkdir()
    unwrapped = accelerator.unwrap_model(model)
    expected = {name: value.detach().clone() for name, value in unwrapped.deploy.state_dict().items()}
    trainer.completed_steps = 3
    checkpoint = trainer._save_checkpoint(kind="periodic")
    with safe_open(str(checkpoint / "model.safetensors"), framework="pt", device="cpu") as reader:
        assert not any(key.startswith("target_encoder.") for key in reader.keys())
    with torch.no_grad():
        for parameter in unwrapped.deploy.parameters():
            parameter.add_(5)
    trainer._pending_resume_checkpoint = str(checkpoint)
    trainer._resume_training_state_if_requested()
    for name, value in unwrapped.deploy.state_dict().items():
        torch.testing.assert_close(value, expected[name])


def test_new_best_prunes_superseded_best_snapshot(tmp_path) -> None:
    trainer = _trainer(tmp_path)
    trainer.completed_steps = 1
    trainer.best_metric = 0.5
    first = trainer._save_checkpoint(kind="best", metrics={"val/action_mse": 0.5})
    trainer.completed_steps = 2
    trainer.best_metric = 0.4
    second = trainer._save_checkpoint(kind="best", metrics={"val/action_mse": 0.4})
    assert not first.exists()
    assert second.exists()
    periodic = trainer._save_checkpoint(kind="periodic", metrics={"val/action_mse": 0.4})
    state = torch.load(periodic / "custom_checkpoint_0.pkl", weights_only=False)
    del state  # Accelerator custom scheduler payload is present and readable.
    import json

    trainer_state = json.loads((periodic / "trainer_state.json").read_text(encoding="utf-8"))
    assert trainer_state["best_checkpoint_path"] == str(second.resolve())
