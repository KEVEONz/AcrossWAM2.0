from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from torch import nn

from ..types import AcrossWAM2InferExample, AcrossWAM2TrainBatch, PolicyContext


class VLMFamilyAdapter(ABC, nn.Module):
    @abstractmethod
    def encode_train(self, batch: AcrossWAM2TrainBatch) -> PolicyContext:
        raise NotImplementedError

    @abstractmethod
    def encode_inference(self, examples: Sequence[AcrossWAM2InferExample]) -> PolicyContext:
        raise NotImplementedError

    @abstractmethod
    def native_hidden_size(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def family_metadata(self) -> dict[str, str]:
        raise NotImplementedError


__all__ = ["VLMFamilyAdapter"]
