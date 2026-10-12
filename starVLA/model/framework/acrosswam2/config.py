from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping


def _plain(value: Any) -> Any:
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return _plain(OmegaConf.to_container(value, resolve=True))
    except ImportError:
        pass
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "items"):
        return {str(key): _plain(item) for key, item in value.items()}
    if hasattr(value, "__dict__"):
        return {str(key): _plain(item) for key, item in vars(value).items() if not key.startswith("_")}
    return value


def _section(mapping: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = mapping.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        value = _plain(value)
    if not isinstance(value, Mapping):
        raise TypeError(f"configuration section {key!r} must be a mapping")
    return value


@dataclass(frozen=True)
class ContextConfig:
    dim: int = 512
    num_tokens: int = 64
    num_layers: int = 2
    num_heads: int = 8
    dropout: float = 0.0
    num_language_tokens: int = 0


@dataclass(frozen=True)
class WorldConfig:
    mode: Literal["none", "direct", "residual"] = "none"
    depth: int = 4
    num_heads: int = 8
    ffn_ratio: float = 4.0
    num_tokens: int = 64
    target_times_s: tuple[float, ...] = (0.2, 0.4)
    gate_init: float = -4.0


@dataclass(frozen=True)
class ActionConfig:
    kind: Literal["l1", "flow"] = "l1"
    action_dim: int = 32
    state_dim: int = 32
    horizon: int = 50
    hidden_dim: int = 512
    depth: int = 4
    num_heads: int = 8
    ffn_ratio: float = 4.0
    flow_steps: int = 4
    flow_train_time_alpha: float = 1.5
    flow_train_time_beta: float = 1.5
    flow_validation_seed: int = 20261004
    language_fusion: Literal["none", "film"] = "none"
    capacity_match_target_params: int | None = None
    capacity_match_tolerance: float = 0.01


@dataclass(frozen=True)
class LossConfig:
    future_weight: float = 0.0
    anchor_weight: float = 0.0
    teacher_weight: float = 0.0
    gate_weight: float = 0.0
    future_kind: Literal["mse", "mse_cosine"] = "mse_cosine"
    language_rank_weight: float = 0.0
    language_rank_margin: float = 0.0


@dataclass(frozen=True)
class VAM2Config:
    enabled: bool = False
    mode: Literal["disabled", "mock", "offline", "online"] = "disabled"
    schema_version: str = "across-vam/2.0"
    endpoint: str | None = None
    cache_manifest: str | None = None
    timeout_s: float = 10.0


@dataclass(frozen=True)
class VLMConfig:
    family: str = "qwen35"
    model_path: str = "/9950backfile/zhangyafei/Qwen3.5-0.8B"
    freeze_vision: bool = False
    freeze_text: bool = False
    gradient_checkpointing: bool = True


@dataclass(frozen=True)
class TargetConfig:
    encoder_name: str = "synthetic_patch"
    checkpoint: str | None = None
    encoder_dim: int = 512
    num_slots: int = 64
    max_time_error_s: float = 0.026


@dataclass(frozen=True)
class AcrossWAM2Config:
    experiment_id: str = "E0"
    comparison_group: str = "acrosswam2_e0"
    formal_run: bool = False
    deployment_parameter_budget: int = 1_200_000_000
    dataset_manifest: str | None = None
    context: ContextConfig = field(default_factory=ContextConfig)
    world: WorldConfig = field(default_factory=WorldConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    vam2: VAM2Config = field(default_factory=VAM2Config)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    target: TargetConfig = field(default_factory=TargetConfig)

    @classmethod
    def from_omegaconf(cls, cfg: Any) -> "AcrossWAM2Config":
        root = _plain(cfg)
        if not isinstance(root, Mapping):
            raise TypeError("AcrossWAM2 configuration must be mapping-like")
        framework = _section(root, "framework") or root
        wam = _section(framework, "acrosswam2") or framework

        context_raw = _section(wam, "context")
        world_raw = _section(wam, "world")
        action_raw = _section(wam, "action")
        loss_raw = _section(wam, "loss")
        vam2_raw = _section(wam, "vam2")
        vlm_raw = _section(wam, "vlm")
        target_raw = _section(wam, "target")

        if "target_times_s" in world_raw:
            world_raw = dict(world_raw)
            world_raw["target_times_s"] = tuple(float(x) for x in world_raw["target_times_s"])

        result = cls(
            experiment_id=str(wam.get("experiment_id", "E0")),
            comparison_group=str(wam.get("comparison_group", "acrosswam2_e0")),
            formal_run=bool(wam.get("formal_run", False)),
            deployment_parameter_budget=int(wam.get("deployment_parameter_budget", 1_200_000_000)),
            dataset_manifest=wam.get("dataset_manifest"),
            context=ContextConfig(**context_raw),
            world=WorldConfig(**world_raw),
            action=ActionConfig(**action_raw),
            loss=LossConfig(**loss_raw),
            vam2=VAM2Config(**vam2_raw),
            vlm=VLMConfig(**vlm_raw),
            target=TargetConfig(**target_raw),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if self.context.dim != 512:
            raise ValueError("AcrossWAM2 v1 canonical context dim must be 512")
        if self.context.num_tokens <= 0 or self.context.num_layers <= 0:
            raise ValueError("context token/layer counts must be positive")
        if not 0 <= self.context.num_language_tokens < self.context.num_tokens:
            raise ValueError("context.num_language_tokens must lie in [0, num_tokens)")
        if self.context.dim % self.context.num_heads:
            raise ValueError("context dim must be divisible by number of heads")
        if self.world.mode not in {"none", "direct", "residual"}:
            raise ValueError(f"unsupported world mode: {self.world.mode}")
        if not self.world.target_times_s or any(t <= 0 for t in self.world.target_times_s):
            raise ValueError("world target times must be non-empty and positive")
        if any(b <= a for a, b in zip(self.world.target_times_s, self.world.target_times_s[1:])):
            raise ValueError("world target times must be strictly increasing")
        if self.world.mode == "none" and (self.loss.future_weight != 0 or self.loss.anchor_weight != 0):
            raise ValueError("world_mode=none requires future_weight=0 and anchor_weight=0")
        if self.world.mode != "none" and self.loss.future_weight < 0:
            raise ValueError("future_weight must be non-negative")
        if self.action.horizon <= 0 or self.action.action_dim <= 0:
            raise ValueError("action horizon and action dim must be positive")
        if self.action.depth <= 0 or self.action.ffn_ratio <= 0:
            raise ValueError("action depth and ffn_ratio must be positive")
        if not 0 <= self.action.capacity_match_tolerance < 1:
            raise ValueError("action capacity_match_tolerance must lie in [0,1)")
        if self.action.capacity_match_target_params is not None:
            if self.action.capacity_match_target_params <= 0:
                raise ValueError("action capacity_match_target_params must be positive")
            if self.world.mode != "none":
                raise ValueError("action capacity matching is reserved for the no-world E2W control")
        if self.action.kind == "flow" and self.action.flow_steps <= 0:
            raise ValueError("flow_steps must be positive")
        if self.action.kind == "flow" and min(
            self.action.flow_train_time_alpha, self.action.flow_train_time_beta
        ) <= 0:
            raise ValueError("flow training-time Beta parameters must be positive")
        if self.action.kind == "flow" and self.action.flow_validation_seed < 0:
            raise ValueError("flow_validation_seed must be non-negative")
        if self.action.language_fusion not in {"none", "film"}:
            raise ValueError(f"unsupported action language fusion: {self.action.language_fusion}")
        if self.action.language_fusion != "none" and self.context.num_language_tokens == 0:
            raise ValueError("explicit action language fusion requires context.num_language_tokens > 0")
        if min(
            self.loss.future_weight,
            self.loss.anchor_weight,
            self.loss.teacher_weight,
            self.loss.gate_weight,
            self.loss.language_rank_weight,
            self.loss.language_rank_margin,
        ) < 0:
            raise ValueError("loss weights must be non-negative")
        if self.loss.language_rank_weight > 0:
            if self.action.kind != "l1":
                raise ValueError("language hard-negative ranking currently requires action.kind=l1")
            if self.context.num_language_tokens == 0:
                raise ValueError("language hard-negative ranking requires explicit language tokens")
        if self.deployment_parameter_budget <= 0:
            raise ValueError("deployment parameter budget must be positive")
        if self.target.num_slots != self.world.num_tokens:
            raise ValueError("target.num_slots must equal world.num_tokens for slot-aligned loss")
        if self.target.max_time_error_s < 0:
            raise ValueError("target max_time_error_s must be non-negative")
        if self.formal_run and self.world.mode != "none" and self.target.encoder_name == "synthetic_patch":
            raise ValueError("formal world experiments require a pretrained target encoder")
        if self.formal_run:
            if not self.dataset_manifest:
                raise ValueError("formal runs require a frozen dataset_manifest")
            manifest_path = Path(str(self.dataset_manifest)).expanduser()
            if not manifest_path.is_file():
                raise FileNotFoundError(f"formal dataset manifest not found: {manifest_path}")
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            recorded_hash = payload.pop("manifest_sha256", None)
            calculated_hash = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            ).hexdigest()
            if payload.get("schema_version") != "acrosswam2-dataset-manifest/1.0":
                raise ValueError("formal dataset manifest has unsupported schema_version")
            if recorded_hash != calculated_hash:
                raise ValueError("formal dataset manifest self-hash mismatch")
        if self.vam2.enabled and self.vam2.mode == "disabled":
            raise ValueError("VAM2 enabled=true requires a non-disabled mode")
        if self.formal_run and self.vam2.enabled:
            if self.vam2.mode == "mock":
                raise ValueError("formal E3 runs cannot use a mock VAM2 provider")
            if not (self.vam2.endpoint or self.vam2.cache_manifest):
                raise ValueError("formal VAM2 runs require endpoint or cache manifest")

    def config_fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_experiment_contract(cfg: AcrossWAM2Config) -> None:
    cfg.validate()
    experiment = cfg.experiment_id.upper()
    expected_mode = {"E1": "none", "E2D": "direct", "E2R": "residual", "E2W": "none"}
    for prefix, mode in expected_mode.items():
        if experiment.startswith(prefix) and cfg.world.mode != mode:
            raise ValueError(f"{experiment} requires world.mode={mode}, got {cfg.world.mode}")
    if experiment.startswith("E2W") and cfg.action.capacity_match_target_params is None:
        raise ValueError("E2W requires action.capacity_match_target_params")
    if experiment.startswith("E3") and not cfg.vam2.enabled:
        raise ValueError("E3 requires VAM2 teacher to be enabled")


__all__ = [
    "ActionConfig",
    "AcrossWAM2Config",
    "ContextConfig",
    "LossConfig",
    "TargetConfig",
    "VAM2Config",
    "VLMConfig",
    "WorldConfig",
    "validate_experiment_contract",
]
