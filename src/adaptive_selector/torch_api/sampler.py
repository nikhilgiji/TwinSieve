"""Drop-in PyTorch BatchSampler driven by RecursiveSelectionEngine."""

from __future__ import annotations

from typing import Iterator, List
from torch.utils.data import Sampler

from adaptive_selector.core.engine import RecursiveSelectionEngine


class RecursiveBatchSampler(Sampler[List[int]]):
    """Yields dynamically selected batches of indices without pre-materializing epochs."""

    def __init__(
        self,
        engine: RecursiveSelectionEngine,
        batch_size: int,
        num_steps: int,
    ) -> None:
        self.engine = engine
        self.batch_size = batch_size
        self.num_steps = num_steps

    def __iter__(self) -> Iterator[List[int]]:
        for _ in range(self.num_steps):
            ids = self.engine.sample_batch_indices(self.batch_size)
            yield ids.tolist()

    def __len__(self) -> int:
        return self.num_steps
