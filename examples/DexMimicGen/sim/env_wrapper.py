"""Thin robosuite wrappers for DexMimicGen PandaDex eval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

ENV_ROBOTS = {
    "TwoArmBoxCleanup": ["PandaDexRH", "PandaDexLH"],
    "TwoArmDrawerCleanup": ["PandaDexRH", "PandaDexLH"],
    "TwoArmLiftTray": ["PandaDexRH", "PandaDexLH"],
}

TASK_LANGUAGE = {
    "TwoArmBoxCleanup": "put the lid on the box using both arms",
    "TwoArmDrawerCleanup": "put the objects into the drawer and close it",
    "TwoArmLiftTray": "lift the tray with both dexterous hands",
}


@dataclass
class DexObs:
    primary_image: np.ndarray  # RGB uint8 HxWx3
    wrist_right: np.ndarray
    wrist_left: np.ndarray
    state: np.ndarray  # (24,)
    language: str
    raw: dict[str, Any]


def _quat_xyzw_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(q)
    q = q / max(norm, 1e-8)
    xyz, w = q[:3], float(np.clip(q[3], -1.0, 1.0))
    angle = 2.0 * np.arccos(w)
    sin_half = np.sqrt(max(1.0 - w * w, 1e-8))
    axis = xyz / sin_half
    return (axis * angle).astype(np.float32)


def _to_hwc_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = (arr * 255.0).clip(0, 255)
        arr = arr.astype(np.uint8)
    return arr


def obs_to_state(obs: dict[str, Any]) -> np.ndarray:
    r_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
    r_aa = _quat_xyzw_to_axis_angle(np.asarray(obs["robot0_eef_quat"], dtype=np.float32))
    r_hand = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)[:6]
    l_pos = np.asarray(obs["robot1_eef_pos"], dtype=np.float32)
    l_aa = _quat_xyzw_to_axis_angle(np.asarray(obs["robot1_eef_quat"], dtype=np.float32))
    l_hand = np.asarray(obs["robot1_gripper_qpos"], dtype=np.float32)[:6]
    return np.concatenate([r_pos, r_aa, r_hand, l_pos, l_aa, l_hand], axis=0)


def _camera_obs(obs: dict[str, Any], key: str) -> np.ndarray:
    """Fetch a camera observation in the same orientation as the training data.

    robosuite returns camera images with the origin at the bottom-left, i.e.
    vertically flipped relative to normal image convention. The HDF5 demos that
    `convert_hdf5_to_lerobot.py` ingests were written by robomimic, which flips
    on write, so the LeRobot dataset -- and therefore the policy -- expects
    upright frames. Feeding raw robosuite output here puts every eval frame
    upside down relative to training; measured pixel MAE against the demo
    frames is 55-79 raw vs 3-6 flipped for all three cameras.
    """
    return _to_hwc_uint8(obs[key])[::-1].copy()


def pack_obs(obs: dict[str, Any], language: str) -> DexObs:
    return DexObs(
        primary_image=_camera_obs(obs, "agentview_image"),
        wrist_right=_camera_obs(obs, "robot0_eye_in_hand_image"),
        wrist_left=_camera_obs(obs, "robot1_eye_in_hand_image"),
        state=obs_to_state(obs),
        language=language,
        raw=obs,
    )


def make_env(
    env_name: str,
    *,
    camera_heights: int = 84,
    camera_widths: int = 84,
    control_freq: int = 20,
    render: bool = False,
    seed: int | None = None,
):
    """Create a DexMimicGen robosuite env. Requires `dexmimicgen` import side-effects."""
    if env_name not in ENV_ROBOTS:
        raise ValueError(f"Unsupported env {env_name}; expected {sorted(ENV_ROBOTS)}")

    import robosuite
    from robosuite import load_composite_controller_config

    import dexmimicgen  # noqa: F401  # registers envs

    robots = ENV_ROBOTS[env_name]
    env = robosuite.make(
        env_name=env_name,
        robots=robots,
        controller_configs=load_composite_controller_config(robot=robots[0]),
        # Must match the `env_args` recorded in the DexMimicGen HDF5 demos. The
        # robosuite default for two-arm envs places the bases differently, which
        # silently yields a scene the policy never trained on -- ground-truth
        # action replay fails there, so any success rate measured on it is noise.
        env_configuration="parallel",
        translucent_robot=False,
        has_renderer=render,
        has_offscreen_renderer=True,
        ignore_done=True,
        use_camera_obs=True,
        use_object_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand", "robot1_eye_in_hand"],
        camera_heights=camera_heights,
        camera_widths=camera_widths,
        control_freq=control_freq,
        reward_shaping=False,
        seed=seed,
    )
    return env


def seed_episode(env, seed: int) -> None:
    """Pin the next `env.reset()` to a specific initial scene layout.

    Object placement draws from `env.rng` (robosuite >=1.5) via a placement
    sampler that captured that generator at construction time, so both have to
    be replaced to actually control the layout. Without this, two checkpoints
    being compared face different scenes and the comparison loses its pairing --
    which is most of the statistical power when success rates are low.
    """
    rng = np.random.RandomState(seed)
    env.rng = np.random.default_rng(seed)
    sampler = getattr(env, "placement_initializer", None)
    if sampler is not None:
        for s in [sampler, *getattr(sampler, "samplers", {}).values()]:
            s.rng = np.random.default_rng(seed)
    np.random.seed(seed)
    return rng
