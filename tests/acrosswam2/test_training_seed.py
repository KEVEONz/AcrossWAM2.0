from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from starVLA.training import train_starvla


def _run_training(monkeypatch, *, seed, rank, prior_seed):
    random.seed(prior_seed)
    np.random.seed(prior_seed)
    torch.manual_seed(prior_seed)
    initialized = {}
    runtime = {}
    prepare_training = train_starvla.VLATrainer.prepare_training

    def build_model(cfg):
        model = torch.nn.Linear(3, 2)
        initialized.update({key: value.detach().clone() for key, value in model.state_dict().items()})
        initialized["python"] = random.random()
        initialized["numpy"] = np.random.rand()
        return model

    def train():
        runtime.update(python=random.random(), numpy=np.random.rand(), torch=torch.rand(3))

    def make_trainer(**kwargs):
        trainer = SimpleNamespace(
            config=kwargs["cfg"], model=kwargs["model"], optimizer=None,
            vla_train_dataloader=[], vla_val_dataloader=None, accelerator=kwargs["accelerator"],
            _init_checkpointing=lambda: None, print_trainable_parameters=lambda model: None,
            setup_distributed_training=lambda accelerator, *items: items,
            _resume_training_state_if_requested=lambda: None, _init_wandb=lambda: None,
            train=train,
        )
        trainer.prepare_training = lambda: prepare_training(trainer)
        return trainer

    with monkeypatch.context() as patch:
        patch.setattr(train_starvla, "logger", SimpleNamespace(info=lambda *args: None))
        patch.setattr(train_starvla, "build_accelerator", lambda cfg: SimpleNamespace())
        patch.setattr(train_starvla, "setup_directories", lambda **kwargs: None)
        patch.setattr(train_starvla, "build_framework", build_model)
        patch.setattr(train_starvla, "apply_training_freeze_policy", lambda model, cfg: model)
        patch.setattr(train_starvla, "prepare_data", lambda **kwargs: ([], None))
        patch.setattr(train_starvla, "setup_optimizer_and_scheduler", lambda **kwargs: (None, None))
        patch.setattr(train_starvla, "VLATrainer", make_trainer)
        patch.setattr(train_starvla.dist, "is_initialized", lambda: rank is not None)
        patch.setattr(train_starvla.dist, "get_rank", lambda: rank)
        patch.setattr(train_starvla.dist, "barrier", lambda: None)
        patch.setattr(train_starvla.dist, "destroy_process_group", lambda: None)
        train_starvla.main(OmegaConf.create({} if seed is None else {"seed": seed}))
    return initialized, runtime


def test_training_entry_seeds_initialization_before_model_construction(monkeypatch):
    first, _ = _run_training(monkeypatch, seed=7, rank=None, prior_seed=11)
    second, _ = _run_training(monkeypatch, seed=7, rank=None, prior_seed=29)
    for key in ("weight", "bias"):
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    assert first["python"] == second["python"] == random.Random(7).random()
    assert first["numpy"] == second["numpy"] == np.random.RandomState(7).rand()
    different, _ = _run_training(monkeypatch, seed=8, rank=None, prior_seed=11)
    assert not torch.equal(first["weight"], different["weight"])


def test_ranks_share_initial_weights_and_use_distinct_training_rng(monkeypatch):
    first, runtime_zero = _run_training(monkeypatch, seed=7, rank=0, prior_seed=11)
    second, runtime_one = _run_training(monkeypatch, seed=7, rank=1, prior_seed=29)
    for key in ("weight", "bias"):
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    for rank, runtime in enumerate((runtime_zero, runtime_one)):
        assert runtime["python"] == random.Random(7 + rank).random()
        assert runtime["numpy"] == np.random.RandomState(7 + rank).rand()
        torch.testing.assert_close(runtime["torch"], torch.rand(3, generator=torch.Generator().manual_seed(7 + rank)))


def test_training_entry_uses_reproducible_default_seed(monkeypatch):
    default, _ = _run_training(monkeypatch, seed=None, rank=None, prior_seed=11)
    explicit, _ = _run_training(monkeypatch, seed=3047, rank=None, prior_seed=29)
    torch.testing.assert_close(default["weight"], explicit["weight"], rtol=0, atol=0)
