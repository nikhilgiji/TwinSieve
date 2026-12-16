"""Modality-agnostic adapter protocol (2D patches -> 3D point patches -> LLM token spans)."""

from __future__ import annotations

from typing import Protocol, Tuple
import torch


class ModalityAdapter(Protocol):
    """Contract turning raw modality batches into lightweight token/patch descriptors.

    Designing around this protocol decouples the core two-tier selection engine from raw input
    representations, enabling verified 2D image patch selection (``Vision2DPatchAdapter``) and
    clean extension to 3D point clouds / RGB-D superpoints or token-span language models.
    """

    @property
    def descriptor_dim(self) -> int:
        """Dimensionality d_p of per-unit lightweight descriptors."""
        ...

    def extract_unit_descriptors(self, batch: torch.Tensor) -> torch.Tensor:
        """Extract cheap per-token/per-patch descriptors u_{i,j}.

        Args:
            batch: Modality-specific input tensor (e.g., [B, C, H, W] for 2D images,
                   or [B, N_pts, D] for 3D point clouds).

        Returns:
            Tensor of shape [B, N_units, d_p] in float32 on batch.device.
        """
        ...

    def build_scaffold_indices(
        self,
        batch_size: int,
        num_units: int,
        num_scaffold: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Select a spatially/structurally well-distributed global scaffold.

        Returns:
            LongTensor of shape [B, num_scaffold] containing unique indices in [0, num_units).
        """
        ...
