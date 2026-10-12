from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor

from .backend import AcrossWAM2Backend
from .types import AcrossWAM2InferExample, AcrossWAM2TrainBatch


class AcrossWAM2Runner:
    def __init__(self, backend: AcrossWAM2Backend) -> None:
        self.backend = backend

    def train_step(self, batch: AcrossWAM2TrainBatch) -> dict[str, Tensor]:
        return self.backend(batch)

    @torch.inference_mode()
    def predict_action(
        self,
        examples: Sequence[AcrossWAM2InferExample],
        generator: torch.Generator | None = None,
        return_intermediates: bool = False,
    ) -> dict[str, np.ndarray]:
        # The shared websocket client always sends this flag. AcrossWAM2 does
        # not yet expose the legacy LaWAM similarity tensors, but false/true
        # requests must remain protocol-compatible and return actions safely.
        del return_intermediates
        actions = self.backend.predict_actions(examples, generator=generator)
        return {"normalized_actions": actions.detach().float().cpu().numpy()}

    @torch.inference_mode()
    def infer_step_with_aligned_targets_from_train_batch(
        self,
        batch: AcrossWAM2TrainBatch,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        predicted = self.backend.predict_from_train_batch(batch, generator=generator)
        return predicted, batch["actions"], batch["actions_mask"]

    @staticmethod
    def build_text_gate_examples(
        examples: Sequence[AcrossWAM2InferExample],
        mode: str,
        permutation: Tensor | None = None,
        uncond_instruction: str = "Perform the default behavior.",
    ) -> list[AcrossWAM2InferExample]:
        if mode not in {"correct", "shuffled", "zero"}:
            raise ValueError("text gate mode must be correct, shuffled, or zero")
        result: list[AcrossWAM2InferExample] = [dict(example) for example in examples]  # type: ignore[list-item]
        if mode == "correct":
            return result
        if mode == "zero":
            for example in result:
                example["lang"] = uncond_instruction
            return result
        if permutation is None or permutation.shape != (len(result),):
            raise ValueError("shuffled gate requires a batch-sized permutation")
        if len(result) > 1 and torch.any(permutation.cpu() == torch.arange(len(result))):
            raise ValueError("shuffled permutation must have no self matches")
        instructions = [str(example["lang"]) for example in result]
        for index, source in enumerate(permutation.tolist()):
            result[index]["lang"] = instructions[int(source)]
        return result


__all__ = ["AcrossWAM2Runner"]
