from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from datasets import Dataset

from starVLA.dataloader import lerobot_datasets
from starVLA.dataloader.acrosswam2_train_collator import AcrossWAM2TrainCollator
from starVLA.dataloader.gr00t_lerobot import datasets as dataset_module
from starVLA.dataloader.gr00t_lerobot.datasets import (
    CachedLeRobotSingleDataset,
    LeRobotMixtureDataset,
    LeRobotSingleDataset,
)
from starVLA.model.framework.acrosswam2.config import AcrossWAM2Config
from starVLA.model.framework.acrosswam2.targets import select_future_frame_indices


class _Processor:
    def apply_chat_template(self, messages, **kwargs):
        return {
            "pixel_values": torch.zeros(len(messages), 3, 16, 16),
            "input_ids": torch.ones(len(messages), 2, dtype=torch.long),
            "attention_mask": torch.ones(len(messages), 2, dtype=torch.long),
        }


@pytest.mark.parametrize("fps", [20, 30])
@pytest.mark.parametrize("framework", ["acrosswam2", "lawam"])
def test_dataset_factory_samples_window_end_only_for_wam2(tmp_path, monkeypatch, fps, framework):
    (tmp_path / "fixture/meta").mkdir(parents=True)
    (tmp_path / "fixture/meta/info.json").write_text(json.dumps({"fps": fps}))
    monkeypatch.setattr(lerobot_datasets, "LeRobotSingleDataset", lambda **kwargs: SimpleNamespace(**kwargs))
    dataset = lerobot_datasets.make_LeRobotSingleDataset(
        tmp_path, "fixture", "libero_franka", mode="val",
        data_cfg={"sec_chunk": 0.4, "num_frames": 3}, framework_name=framework,
    )
    action_count = int(0.4 * fps)
    assert dataset.modality_configs["action"].delta_indices == list(range(action_count))
    last_frame = action_count if framework == "acrosswam2" else action_count - 1
    assert dataset.modality_configs["video"].delta_indices == [0, int(round(last_frame / 2)), last_frame]


def _dataset(monkeypatch, fps, cached):
    cls = CachedLeRobotSingleDataset if cached else LeRobotSingleDataset
    dataset = cls.__new__(cls)
    length = int(0.6 * fps)
    offsets = [0, int(0.2 * fps), int(0.4 * fps)]
    keys = ["video.wrist", "video.cam"]
    dataset._dataset_name = "fixture"
    dataset._delta_indices = {key: np.asarray(offsets) for key in keys}
    dataset._modality_keys = {"video": keys, "language": ["language.task"]}
    dataset._action_hz = fps
    dataset.embodiment_id = 0
    dataset._curr_episode_id = None
    dataset._episode_index_to_row = {7: 0}
    dataset.episodes_hf = [{
        "dataset_from_index": 3, "dataset_to_index": 3 + length, "length": length,
        "videos/cam/from_timestamp": 100.0, "videos/wrist/from_timestamp": 100.0,
    }]
    timestamps = 10.0 + np.arange(length, dtype=np.float64) / fps
    dataset.hf_dataset = Dataset.from_dict({"timestamp": np.concatenate([np.zeros(3), timestamps])})
    frames = np.broadcast_to(np.arange(length, dtype=np.uint8)[:, None, None, None], (length, 16, 16, 3)).copy()
    if cached:
        dataset._cache_traj_id_to_index_all = {7: 0}
        dataset._cache_start_indices_all = np.asarray([2])
        dataset._video_cache_manifest = {"trajectory_lengths_all": [length]}
        dataset._ensure_video_memmap_open = lambda key: np.concatenate([frames[:2], frames])
    else:
        dataset._lerobot_modality_meta = SimpleNamespace(video={key: SimpleNamespace(original_key=key) for key in ("cam", "wrist")})
        dataset._metadata = SimpleNamespace(modalities=SimpleNamespace(video={}))
        dataset.video_backend = "pyav"
        dataset.video_backend_kwargs = {}
        dataset.get_video_path = lambda trajectory, key: Path("fixture.mp4")

        def decode(path, video_times, **kwargs):
            indices = np.abs(video_times[:, None] - (timestamps + 100.0)[None, :]).argmin(axis=1)
            return frames[indices]

        monkeypatch.setattr(dataset_module, "get_frames_by_timestamps", decode)

    def get_step_data(trajectory, base, modality_keys_override):
        return {
            **{key: torch.from_numpy(dataset.get_video(trajectory, key, base)).permute(0, 3, 1, 2)
               for key in modality_keys_override["video"]},
            "state": torch.zeros(1, 2), "action": torch.zeros(int(0.4 * fps), 2),
            "language.task": ["move"],
        }

    dataset.get_step_data = get_step_data
    dataset.transforms = lambda data: data
    return dataset, length, keys


@pytest.mark.parametrize("fps", [20, 30])
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("position", ["start", "partial_tail", "last"])
def test_decoded_frames_timing_and_tail_masks_reach_world_targets(monkeypatch, fps, cached, position):
    dataset, length, keys = _dataset(monkeypatch, fps, cached)
    base = {"start": 0, "partial_tail": length - 1 - int(0.2 * fps), "last": length - 1}[position]
    mixture = LeRobotMixtureDataset.__new__(LeRobotMixtureDataset)
    mixture._sample_candidate = lambda index, **kwargs: (dataset, 7, base, keys)
    sample = mixture[0]
    indices = np.minimum(base + np.array([0, int(0.2 * fps), int(0.4 * fps)]), length - 1)
    np.testing.assert_array_equal(sample["primary_videos"][0, :, 0, 0, 0], indices)
    assert sample["wrist_images"].shape[0] == 1
    assert sample["wrist_images"][0, 0, 0, 0].item() == base
    np.testing.assert_allclose(sample["video_times_s"], (indices - base) / fps, atol=1e-6)

    batch = AcrossWAM2TrainCollator(
        policy_cfg=AcrossWAM2Config(), model_path="unused", video_window_sec=0.4, processor=_Processor(),
    ).eval()([sample])
    expected_masks = {"start": [True, True, True], "partial_tail": [True, True, False], "last": [True, False, False]}
    assert batch["video_valid_mask"].tolist() == [expected_masks[position]]
    _, valid = select_future_frame_indices(
        batch["video_times_s"], batch["video_valid_mask"], torch.tensor([[0.2, 0.4]]), tolerance_s=0.026,
    )
    assert valid.tolist() == [expected_masks[position][1:]]


def test_irregular_timestamps_are_preserved_and_short_window_is_not_relabelled(monkeypatch):
    dataset, _, _ = _dataset(monkeypatch, fps=20, cached=False)
    dataset._delta_indices["video.cam"] = np.array([0, 4, 7])
    timing = dataset.get_video_timing(7, "video.cam", 0)
    np.testing.assert_allclose(timing["video_times_s"], [0.0, 0.2, 0.35], atol=1e-6)
    _, valid = select_future_frame_indices(
        torch.from_numpy(timing["video_times_s"])[None], torch.from_numpy(timing["video_valid_mask"])[None],
        torch.tensor([[0.2, 0.4]]), tolerance_s=0.026,
    )
    assert valid.tolist() == [[True, False]]
    times = np.arange(12, dtype=np.float64) / 20.0
    times[4] += 0.007
    dataset.hf_dataset = Dataset.from_dict({"timestamp": np.concatenate([np.zeros(3), 10.0 + times])})
    np.testing.assert_allclose(dataset.get_video_timing(7, "video.cam", 0)["video_times_s"], [0.0, 0.207, 0.35], atol=1e-6)


def test_stale_cache_length_is_rejected(monkeypatch):
    dataset, length, _ = _dataset(monkeypatch, fps=20, cached=True)
    dataset._video_cache_manifest["trajectory_lengths_all"] = [length - 1]
    with pytest.raises(ValueError, match="rebuild the frame cache"):
        dataset.get_video(7, "video.cam", 0)
