"""Lightweight MuJoCo env wrappers for Tiangong month-1 MVP tasks.

Falls back to a numpy FakeEnv when MuJoCo/OpenGL is unavailable (common on
headless login nodes). Full physics requires `pip install mujoco` plus a working
`MUJOCO_GL` backend (osmesa/egl/glfw) on the eval machine.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

SIM_DIR = Path(__file__).resolve().parent

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "osmesa"

_MUJOCO_IMPORT_ERROR: Optional[BaseException] = None
try:
    import mujoco as mujoco
except Exception as _exc:  # noqa: BLE001
    mujoco = None  # type: ignore
    _MUJOCO_IMPORT_ERROR = _exc


@dataclass
class TiangongObs:
    primary_image: np.ndarray  # HWC uint8
    wrist_image: np.ndarray
    state: np.ndarray
    language: str
    info: dict[str, Any]


def _placeholder_image(h: int = 256, w: int = 256, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (40, 44, 52)
    img[160:, :] = (90, 80, 70)
    cy, cx = 90 + int(rng.integers(-10, 10)), 120 + int(rng.integers(-20, 20))
    img[max(0, cy - 12) : cy + 12, max(0, cx - 12) : cx + 12] = (200, 80, 60)
    return img


class _FakeTiangongEnv:
    """Interface-compatible stand-in used when MuJoCo GL is missing."""

    def __init__(self, task: str, state_dim: int, action_dim: int, language: str):
        self.task = task
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.language = language
        self.max_steps = 400
        self._step_count = 0
        self._success_at = 25
        self.image_hw = (256, 256)

    def reset(self, *, language: Optional[str] = None, seed: Optional[int] = None) -> TiangongObs:
        if seed is not None:
            np.random.seed(seed)
        self._step_count = 0
        if language is not None:
            self.language = language
        return self.get_obs()

    def get_obs(self) -> TiangongObs:
        state = np.zeros(self.state_dim, dtype=np.float32)
        state[0] = 0.4
        state[2] = 0.2
        info: dict[str, Any] = {"task": self.task, "backend": "fake"}
        if self.task == "weigh":
            state[-1] = min(50.0, self._step_count * 2.0)
            info["scale_reading"] = float(state[-1])
            info["target_grams"] = 50.0
        return TiangongObs(
            primary_image=_placeholder_image(seed=self._step_count),
            wrist_image=_placeholder_image(seed=self._step_count + 7),
            state=state,
            language=self.language,
            info=info,
        )

    def step(self, action: np.ndarray) -> tuple[TiangongObs, float, bool, dict[str, Any]]:
        del action
        self._step_count += 1
        obs = self.get_obs()
        success = self._step_count >= self._success_at
        if self.task == "weigh":
            reading = float(obs.info["scale_reading"])
            success = abs(reading - 50.0) / 50.0 <= 0.1 and reading > 0
        done = success or self._step_count >= self.max_steps
        info = dict(obs.info)
        info["success"] = success
        return obs, float(success), done, info

    def close(self) -> None:
        return None


class _BaseTiangongEnv:
    def __init__(self, xml_path: Path, *, image_hw: tuple[int, int] = (256, 256)):
        if mujoco is None:
            raise RuntimeError(f"mujoco unavailable: {_MUJOCO_IMPORT_ERROR}")
        self.xml_path = Path(xml_path)
        self.image_hw = image_hw
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        try:
            self.renderer = mujoco.Renderer(self.model, height=image_hw[0], width=image_hw[1])
        except Exception as err:  # noqa: BLE001
            print(f"[tiangong_envs] warning: renderer unavailable ({err}); using placeholder images")
            self.renderer = None
        self._primary_cam = self._resolve_camera("primary")
        self._wrist_cam = self._resolve_camera("wrist_cam")
        self.language = ""
        self._step_count = 0
        self.max_steps = 400

    def _resolve_camera(self, name: str) -> int:
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if cam_id < 0:
            raise ValueError(f"Camera {name!r} not found in {self.xml_path}")
        return int(cam_id)

    def _render(self, cam_id: int) -> np.ndarray:
        if self.renderer is None:
            return _placeholder_image(self.image_hw[0], self.image_hw[1], seed=self._step_count + cam_id)
        self.renderer.update_scene(self.data, camera=cam_id)
        return np.asarray(self.renderer.render(), dtype=np.uint8)

    def _ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        pos = self.data.sensor("ee_pos").data.copy()
        quat = self.data.sensor("ee_quat").data.copy()
        rpy = np.array(
            [
                float(np.arctan2(2 * (quat[0] * quat[1] + quat[2] * quat[3]), 1 - 2 * (quat[1] ** 2 + quat[2] ** 2))),
                float(np.arcsin(np.clip(2 * (quat[0] * quat[2] - quat[3] * quat[1]), -1, 1))),
                float(np.arctan2(2 * (quat[0] * quat[3] + quat[1] * quat[2]), 1 - 2 * (quat[2] ** 2 + quat[3] ** 2))),
            ],
            dtype=np.float32,
        )
        return pos.astype(np.float32), rpy

    def reset(self, *, language: Optional[str] = None, seed: Optional[int] = None) -> TiangongObs:
        if seed is not None:
            np.random.seed(seed)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        if language is not None:
            self.language = language
        return self.get_obs()

    def get_obs(self) -> TiangongObs:
        raise NotImplementedError

    def step(self, action: np.ndarray) -> tuple[TiangongObs, float, bool, dict[str, Any]]:
        raise NotImplementedError

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()


class TiangongGripperEnv(_BaseTiangongEnv):
    def __init__(self, xml_path: Optional[Path] = None):
        super().__init__(xml_path or (SIM_DIR / "tiangong_gripper_tabletop.xml"))
        self.language = "pick up the red cube and place it in the bin"
        self.success_z_thresh = 0.55

    def get_obs(self) -> TiangongObs:
        pos, rpy = self._ee_pose()
        gripper = float(self.data.ctrl[3]) if self.model.nu > 3 else 0.0
        state = np.zeros(8, dtype=np.float32)
        state[:3] = pos
        state[3:6] = rpy
        state[7] = gripper
        return TiangongObs(
            primary_image=self._render(self._primary_cam),
            wrist_image=self._render(self._wrist_cam),
            state=state,
            language=self.language,
            info={"task": "gripper", "backend": "mujoco"},
        )

    def step(self, action: np.ndarray) -> tuple[TiangongObs, float, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        ctrl = np.zeros(self.model.nu, dtype=np.float64)
        ctrl[0] = float(np.clip(action[0] * 2.0 - 1.0, -2.0, 2.0)) if action.size > 0 else 0.0
        ctrl[1] = float(np.clip(action[2] * 2.0 - 1.0, -2.0, 0.0)) if action.size > 2 else 0.0
        ctrl[2] = float(np.clip(action[5], -1.5, 1.5)) if action.size > 5 else 0.0
        ctrl[3] = float(np.clip(action[6] * 0.04, 0.0, 0.04)) if action.size > 6 else 0.0
        self.data.ctrl[:] = ctrl
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1
        obs = self.get_obs()
        obj_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obj_red")
        obj_z = float(self.data.xpos[obj_id][2]) if obj_id >= 0 else 0.0
        success = obj_z > self.success_z_thresh
        done = success or self._step_count >= self.max_steps
        return obs, float(success), done, {"success": success, "obj_z": obj_z, "backend": "mujoco"}


class TiangongBlocksEnv(_BaseTiangongEnv):
    def __init__(self, xml_path: Optional[Path] = None):
        super().__init__(xml_path or (SIM_DIR / "tiangong_dex_tabletop.xml"))
        self.language = "stack the red block on the blue block"

    def get_obs(self) -> TiangongObs:
        pos, rpy = self._ee_pose()
        hand = np.array(self.data.ctrl[3:9], dtype=np.float32) if self.model.nu >= 9 else np.zeros(6, np.float32)
        if hand.size < 6:
            hand = np.pad(hand, (0, 6 - hand.size))
        state = np.concatenate([pos, rpy, hand[:6]]).astype(np.float32)
        return TiangongObs(
            primary_image=self._render(self._primary_cam),
            wrist_image=self._render(self._wrist_cam),
            state=state,
            language=self.language,
            info={"task": "blocks", "backend": "mujoco"},
        )

    def step(self, action: np.ndarray) -> tuple[TiangongObs, float, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        ctrl = np.zeros(self.model.nu, dtype=np.float64)
        ctrl[0] = float(np.clip(action[0] * 2.0 - 1.0, -2.0, 2.0)) if action.size > 0 else 0.0
        ctrl[1] = float(np.clip(action[2] * 2.0 - 1.0, -2.0, 0.0)) if action.size > 2 else 0.0
        ctrl[2] = float(np.clip(action[5], -1.2, 1.2)) if action.size > 5 else 0.0
        hand = action[6:12] if action.size >= 12 else np.zeros(6, np.float32)
        for i in range(min(6, self.model.nu - 3)):
            ctrl[3 + i] = float(np.clip(hand[i], 0.0, 1.4))
        self.data.ctrl[:] = ctrl
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1
        obs = self.get_obs()
        red_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "block_red")
        blue_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "block_blue")
        success = False
        if red_id >= 0 and blue_id >= 0:
            red = self.data.xpos[red_id]
            blue = self.data.xpos[blue_id]
            xy_ok = np.linalg.norm(red[:2] - blue[:2]) < 0.05
            z_ok = red[2] > blue[2] + 0.04
            success = bool(xy_ok and z_ok)
        done = success or self._step_count >= self.max_steps
        return obs, float(success), done, {"success": success, "backend": "mujoco"}


class TiangongWeighEnv(_BaseTiangongEnv):
    def __init__(self, xml_path: Optional[Path] = None, *, target_grams: float = 50.0, tol_ratio: float = 0.1):
        super().__init__(xml_path or (SIM_DIR / "tiangong_dex_tabletop.xml"))
        self.target_grams = float(target_grams)
        self.tol_ratio = float(tol_ratio)
        self.language = f"pour until the scale reads {int(self.target_grams)} grams"
        self._poured = 0.0

    def _scale_reading(self) -> float:
        content_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "scoop_content")
        if content_id < 0:
            return self._poured
        scale = self.data.sensor("scale_pos").data
        content = self.data.xpos[content_id]
        dist = float(np.linalg.norm(content - scale))
        if dist < 0.12:
            self._poured = min(self.target_grams * 1.2, self._poured + 1.5)
        return float(self._poured)

    def get_obs(self) -> TiangongObs:
        pos, rpy = self._ee_pose()
        hand = np.array(self.data.ctrl[3:9], dtype=np.float32) if self.model.nu >= 9 else np.zeros(6, np.float32)
        if hand.size < 6:
            hand = np.pad(hand, (0, 6 - hand.size))
        scale = np.array([self._scale_reading()], dtype=np.float32)
        state = np.concatenate([pos, rpy, hand[:6], scale]).astype(np.float32)
        return TiangongObs(
            primary_image=self._render(self._primary_cam),
            wrist_image=self._render(self._wrist_cam),
            state=state,
            language=self.language,
            info={
                "task": "weigh",
                "scale_reading": float(scale[0]),
                "target_grams": self.target_grams,
                "backend": "mujoco",
            },
        )

    def step(self, action: np.ndarray) -> tuple[TiangongObs, float, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        ctrl = np.zeros(self.model.nu, dtype=np.float64)
        ctrl[0] = float(np.clip(action[0] * 2.0 - 1.0, -2.0, 2.0)) if action.size > 0 else 0.0
        ctrl[1] = float(np.clip(action[2] * 2.0 - 1.0, -2.0, 0.0)) if action.size > 2 else 0.0
        ctrl[2] = float(np.clip(action[5], -1.2, 1.2)) if action.size > 5 else 0.0
        hand = action[6:12] if action.size >= 12 else np.zeros(6, np.float32)
        for i in range(min(6, self.model.nu - 3)):
            ctrl[3 + i] = float(np.clip(hand[i], 0.0, 1.4))
        self.data.ctrl[:] = ctrl
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1
        obs = self.get_obs()
        reading = float(obs.info["scale_reading"])
        err = abs(reading - self.target_grams) / max(self.target_grams, 1e-3)
        success = err <= self.tol_ratio and reading > 0
        done = success or self._step_count >= self.max_steps
        return obs, float(success), done, {
            "success": success,
            "scale_reading": reading,
            "error_ratio": err,
            "backend": "mujoco",
        }


def make_env(task: str):
    task = task.lower().strip()
    if mujoco is None:
        print(f"[tiangong_envs] using FakeEnv ({_MUJOCO_IMPORT_ERROR})")
        if task == "gripper":
            return _FakeTiangongEnv("gripper", 8, 7, "pick up the red cube and place it in the bin")
        if task == "blocks":
            return _FakeTiangongEnv("blocks", 12, 12, "stack the red block on the blue block")
        if task == "weigh":
            return _FakeTiangongEnv("weigh", 13, 12, "pour until the scale reads 50 grams")
        raise ValueError(f"Unknown task {task!r}")
    if task == "gripper":
        return TiangongGripperEnv()
    if task == "blocks":
        return TiangongBlocksEnv()
    if task == "weigh":
        return TiangongWeighEnv()
    raise ValueError(f"Unknown task {task!r}")
