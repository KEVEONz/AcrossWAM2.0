from .base import VLMFamilyAdapter
from .qwen35 import Qwen35PolicyAdapter
from .qwen3vl import Qwen3VLPolicyAdapter


def build_vlm_family_adapter(
    family: str,
    *,
    model_path: str,
    context_cfg,
    freeze_vision: bool,
    freeze_text: bool,
    gradient_checkpointing: bool,
) -> VLMFamilyAdapter:
    builders = {
        "qwen35": Qwen35PolicyAdapter,
        "qwen3vl": Qwen3VLPolicyAdapter,
        "qwen3_vl": Qwen3VLPolicyAdapter,
    }
    try:
        adapter_cls = builders[family]
    except KeyError as exc:
        raise ValueError(f"unsupported VLM family: {family}") from exc
    return adapter_cls(
        model_path=model_path,
        context_cfg=context_cfg,
        freeze_vision=freeze_vision,
        freeze_text=freeze_text,
        gradient_checkpointing=gradient_checkpointing,
    )


__all__ = [
    "Qwen35PolicyAdapter",
    "Qwen3VLPolicyAdapter",
    "VLMFamilyAdapter",
    "build_vlm_family_adapter",
]
