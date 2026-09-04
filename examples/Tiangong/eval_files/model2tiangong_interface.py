"""Tiangong eval client: websocket policy -> MuJoCo env actions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EMBODIMENT_TAG_MAPPING
from starVLA.model.tools import read_mode_config


@dataclass(frozen=True)
class TiangongControlSpec:
    task: str
    data_mix: str
    action_hz: float
    embodiment_id: int
    state_dim: int
    action_dim: int
    unnorm_key: str


_TASK_SPECS = {
    "gripper": TiangongControlSpec(
        task="gripper",
        data_mix="tiangong_gripper",
        action_hz=20.0,
        embodiment_id=EMBODIMENT_TAG_MAPPING["tiangong_gripper"],
        state_dim=8,
        action_dim=7,
        unnorm_key="tiangong_gripper_v0",
    ),
    "blocks": TiangongControlSpec(
        task="blocks",
        data_mix="tiangong_blocks",
        action_hz=20.0,
        embodiment_id=EMBODIMENT_TAG_MAPPING["tiangong_dex"],
        state_dim=12,
        action_dim=12,
        unnorm_key="tiangong_blocks_v0",
    ),
    "weigh": TiangongControlSpec(
        task="weigh",
        data_mix="tiangong_weigh",
        action_hz=20.0,
        embodiment_id=EMBODIMENT_TAG_MAPPING["tiangong_dex"],
        state_dim=13,
        action_dim=12,
        unnorm_key="tiangong_weigh_v0",
    ),
}


def resolve_tiangong_spec(task: str) -> TiangongControlSpec:
    key = str(task).strip().lower()
    if key not in _TASK_SPECS:
        raise ValueError(f"Unknown Tiangong task {task!r}; expected {sorted(_TASK_SPECS)}")
    return _TASK_SPECS[key]


def _maybe_unnormalize(action: np.ndarray, stats: Optional[dict], key: str) -> np.ndarray:
    if stats is None or key not in stats:
        return action
    action_stats = stats[key].get("action", None)
    if action_stats is None:
        return action
    # Prefer q01/q99 min-max when present (matches StateActionTransform min_max).
    lo = np.asarray(action_stats.get("q01", action_stats.get("min")), dtype=np.float32)
    hi = np.asarray(action_stats.get("q99", action_stats.get("max")), dtype=np.float32)
    flat = np.asarray(action, dtype=np.float32)
    dim = min(flat.shape[-1], lo.shape[0], hi.shape[0])
    out = flat.copy()
    # Model outputs are typically in [-1, 1] after min_max normalization.
    out[..., :dim] = 0.5 * (out[..., :dim] + 1.0) * (hi[:dim] - lo[:dim]) + lo[:dim]
    return out


class TiangongModelClient:
    def __init__(
        self,
        policy_ckpt_path: str | Path,
        *,
        task: str = "gripper",
        host: str = "127.0.0.1",
        port: int = 10095,
        unnorm_key: Optional[str] = None,
    ) -> None:
        self.policy_ckpt_path = Path(policy_ckpt_path).expanduser().resolve()
        self.spec = resolve_tiangong_spec(task)
        self.model_config, self.norm_stats = read_mode_config(self.policy_ckpt_path)
        self.unnorm_key = unnorm_key or self.spec.unnorm_key
        self.client = WebsocketClientPolicy(host, port)
        self._action_queue: list[np.ndarray] = []

    def reset(self) -> None:
        self._action_queue.clear()

    def close(self) -> None:
        self.client.close()

    def step(
        self,
        *,
        primary_image: np.ndarray,
        wrist_image: np.ndarray,
        state: np.ndarray,
        language: str,
    ) -> np.ndarray:
        if not self._action_queue:
            example = {
                "primary_image": [np.asarray(primary_image)],
                "wrist_image": [np.asarray(wrist_image)],
                "lang": language,
                "state": np.asarray(state, dtype=np.float32),
                "action_hz": float(self.spec.action_hz),
                "embodiment_id": int(self.spec.embodiment_id),
            }
            response = self.client.predict_action(
                {
                    "examples": [example],
                    "return_intermediates": False,
                }
            )
            if not bool(response.get("ok", False)):
                error = response.get("error", {})
                raise RuntimeError(
                    f"Inference server error: {error.get('message', response)}"
                )
            data = response.get("data", {})
            actions = data.get("normalized_actions")
            if actions is None:
                actions = data.get("actions") or data.get("action")
            actions = np.asarray(actions, dtype=np.float32)
            if actions.ndim == 3:
                actions = actions[0]
            if actions.ndim == 1:
                actions = actions[None, :]
            for row in actions:
                self._action_queue.append(
                    _maybe_unnormalize(row[: self.spec.action_dim], self.norm_stats, self.unnorm_key)
                )
            if not self._action_queue:
                raise RuntimeError(f"Empty action chunk from server: keys={list(data.keys())}")
        return self._action_queue.pop(0)
