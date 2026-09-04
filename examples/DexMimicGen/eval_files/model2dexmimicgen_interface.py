"""Websocket policy client for DexMimicGen PandaDex eval."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy

# This module runs inside the robosuite/MuJoCo env, which deliberately has no
# torch: inference lives in the policy server process. Importing
# `starVLA.dataloader...` normally would pull torch in through that package's
# __init__, so load the tag table straight from its file, and read the
# normalization stats from the JSON that sits beside the checkpoint rather than
# via `read_mode_config` (which loads torch to reach the same numbers).
_TAGS_PATH = (
    Path(__file__).resolve().parents[3] / "starVLA/dataloader/gr00t_lerobot/embodiment_tags.py"
)
_spec = importlib.util.spec_from_file_location("_lawam_embodiment_tags", _TAGS_PATH)
_tags = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tags)
EMBODIMENT_TAG_MAPPING = _tags.EMBODIMENT_TAG_MAPPING


def _load_norm_stats(ckpt_path: Path) -> dict:
    """Read `dataset_statistics.json` from the checkpoint's run directory."""
    stats_json = ckpt_path.parents[1] / "dataset_statistics.json"
    if not stats_json.exists():
        raise FileNotFoundError(f"missing normalization stats: {stats_json}")
    return json.loads(stats_json.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class DexMimicGenControlSpec:
    env_name: str
    data_mix: str
    action_hz: float
    embodiment_id: int
    state_dim: int
    action_dim: int
    unnorm_key: str
    language: str


_ENV_SPECS = {
    "TwoArmBoxCleanup": DexMimicGenControlSpec(
        env_name="TwoArmBoxCleanup",
        data_mix="dexmimicgen_pandadex",
        action_hz=20.0,
        embodiment_id=EMBODIMENT_TAG_MAPPING["dexmimicgen_pandadex"],
        state_dim=24,
        action_dim=24,
        unnorm_key="dexmimicgen_pandadex",
        language="put the lid on the box using both arms",
    ),
    "TwoArmDrawerCleanup": DexMimicGenControlSpec(
        env_name="TwoArmDrawerCleanup",
        data_mix="dexmimicgen_pandadex",
        action_hz=20.0,
        embodiment_id=EMBODIMENT_TAG_MAPPING["dexmimicgen_pandadex"],
        state_dim=24,
        action_dim=24,
        unnorm_key="dexmimicgen_pandadex",
        language="put the objects into the drawer and close it",
    ),
    "TwoArmLiftTray": DexMimicGenControlSpec(
        env_name="TwoArmLiftTray",
        data_mix="dexmimicgen_pandadex",
        action_hz=20.0,
        embodiment_id=EMBODIMENT_TAG_MAPPING["dexmimicgen_pandadex"],
        state_dim=24,
        action_dim=24,
        unnorm_key="dexmimicgen_pandadex",
        language="lift the tray with both dexterous hands",
    ),
}


def resolve_spec(env_name: str) -> DexMimicGenControlSpec:
    if env_name not in _ENV_SPECS:
        raise ValueError(f"Unknown env {env_name!r}; expected {sorted(_ENV_SPECS)}")
    return _ENV_SPECS[env_name]


def _unnormalize(action: np.ndarray, stats: Optional[dict], key: str) -> np.ndarray:
    """Map a normalized action back to joint units using the checkpoint's stats.

    A missing key must not fall through silently: the policy emits actions in
    [-1, 1], so returning them unchanged sends near-zero-scale commands to the
    robot and looks like a policy that simply fails the task. Fail loudly
    instead -- this masked a stats-key typo once already.
    """
    if stats is None:
        raise RuntimeError("checkpoint carries no normalization stats; cannot unnormalize actions")
    if key not in stats:
        raise RuntimeError(f"unnorm_key {key!r} not in checkpoint stats (have {sorted(stats)})")
    action_stats = stats[key].get("action")
    if action_stats is None:
        raise RuntimeError(f"stats[{key!r}] has no 'action' entry (have {sorted(stats[key])})")
    # Must invert exactly the normalization used in training. All action keys of
    # DexMimicGenPandaDexDataConfig use `min_max`, i.e. x_norm = 2(x-min)/(max-min) - 1,
    # so min/max are the right bounds -- not q01/q99. Using the quantiles shrinks
    # the eef-orientation dims to 34-70% of their true range, which silently
    # produces a policy that under-rotates its wrists on every step.
    lo = np.asarray(action_stats["min"], dtype=np.float32)
    hi = np.asarray(action_stats["max"], dtype=np.float32)
    flat = np.asarray(action, dtype=np.float32)
    dim = min(flat.shape[-1], lo.shape[0], hi.shape[0])
    out = flat.copy()
    out[..., :dim] = 0.5 * (out[..., :dim] + 1.0) * (hi[:dim] - lo[:dim]) + lo[:dim]
    return out


class DexMimicGenModelClient:
    def __init__(
        self,
        policy_ckpt_path: str | Path,
        *,
        env_name: str = "TwoArmBoxCleanup",
        host: str = "127.0.0.1",
        port: int = 10095,
        unnorm_key: Optional[str] = None,
    ) -> None:
        self.policy_ckpt_path = Path(policy_ckpt_path).expanduser().resolve()
        self.spec = resolve_spec(env_name)
        self.norm_stats = _load_norm_stats(self.policy_ckpt_path)
        self.unnorm_key = unnorm_key or self.spec.unnorm_key
        self.client = WebsocketClientPolicy(host, port)
        self._action_queue: list[np.ndarray] = []

    def reset(self) -> None:
        self._action_queue.clear()

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()

    def step(
        self,
        *,
        primary_image: np.ndarray,
        wrist_right: np.ndarray,
        wrist_left: np.ndarray,
        state: np.ndarray,
        language: str | None = None,
    ) -> np.ndarray:
        if not self._action_queue:
            example: dict[str, Any] = {
                "primary_image": [np.asarray(primary_image)],
                # Server accepts a list of wrist views (right, left).
                "wrist_image": [np.asarray(wrist_right), np.asarray(wrist_left)],
                "lang": language or self.spec.language,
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
                raise RuntimeError(f"Inference server error: {error.get('message', response)}")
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
                act = _unnormalize(row[: self.spec.action_dim], self.norm_stats, self.unnorm_key)
                if act.shape[0] < self.spec.action_dim:
                    act = np.pad(act, (0, self.spec.action_dim - act.shape[0]))
                self._action_queue.append(act.astype(np.float32))
            if not self._action_queue:
                raise RuntimeError(f"Empty action chunk from server: keys={list(data.keys())}")
        return self._action_queue.pop(0)
