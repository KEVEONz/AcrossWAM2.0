from __future__ import annotations

import torch

from starVLA.dataloader.acrosswam2_train_collator import AcrossWAM2TrainCollator
from starVLA.model.framework.acrosswam2.config import AcrossWAM2Config


class FakeProcessor:
    def apply_chat_template(self, messages, **kwargs):
        del kwargs
        batch = len(messages)
        return {
            "pixel_values": torch.zeros(batch, 3, 8, 8),
            "input_ids": torch.ones(batch, 6, dtype=torch.long),
            "attention_mask": torch.ones(batch, 6, dtype=torch.long),
        }


def _sample():
    return {
        "primary_videos": torch.randint(0, 256, (2, 3, 3, 16, 16), dtype=torch.uint8),
        "wrist_images": torch.empty(0, 3, 16, 16, dtype=torch.uint8),
        "lang": "fold the towel",
        "state": torch.randn(2, 3),
        "action": torch.randn(2, 4),
        "embodiment_id": 1,
        "action_hz": 20.0,
    }


def test_collator_separates_camera_and_time_axes_and_pads_actions() -> None:
    cfg = AcrossWAM2Config.from_omegaconf(
        {
            "framework": {
                "acrosswam2": {
                    "action": {"state_dim": 5, "action_dim": 6, "horizon": 4},
                }
            }
        }
    )
    collator = AcrossWAM2TrainCollator(
        policy_cfg=cfg,
        model_path="unused",
        video_window_sec=0.4,
        processor=FakeProcessor(),
    ).eval()
    batch = collator([_sample(), _sample()])
    assert batch["primary_video"].shape == (2, 3, 3, 16, 16)
    assert batch["camera_ids"].shape == (2, 2)
    torch.testing.assert_close(batch["video_times_s"][0], torch.tensor([0.0, 0.2, 0.4]))
    assert batch["actions"].shape == (2, 4, 6)
    assert batch["actions_mask"][:, :2, :4].all()
    assert not batch["actions_mask"][:, 2:, :].any()


def test_text_dropout_is_train_only() -> None:
    cfg = AcrossWAM2Config()
    collator = AcrossWAM2TrainCollator(
        policy_cfg=cfg,
        model_path="unused",
        video_window_sec=0.4,
        lang_dropout_prob=1.0,
        uncond_instruction="default behavior",
        processor=FakeProcessor(),
    )
    assert collator.train()([_sample()])["instructions"] == ["default behavior"]
    assert collator.eval()([_sample()])["instructions"] == ["fold the towel"]


def test_hard_negative_text_is_train_only_and_masks_dropout() -> None:
    cfg = AcrossWAM2Config()
    collator = AcrossWAM2TrainCollator(
        policy_cfg=cfg,
        model_path="unused",
        video_window_sec=0.4,
        lang_hard_negative=True,
        processor=FakeProcessor(),
    )
    first, second = _sample(), _sample()
    second["lang"] = "open the drawer"
    train_batch = collator.train()([first, second])
    assert train_batch["negative_instructions"] == ["open the drawer", "fold the towel"]
    assert train_batch["language_rank_mask"].tolist() == [True, True]
    assert "negative_input_ids" in train_batch
    assert "negative_input_ids" not in collator.eval()([first, second])

    dropped = AcrossWAM2TrainCollator(
        policy_cfg=cfg,
        model_path="unused",
        video_window_sec=0.4,
        lang_dropout_prob=1.0,
        lang_hard_negative=True,
        processor=FakeProcessor(),
    ).train()([first, second])
    assert dropped["language_rank_mask"].tolist() == [False, False]
