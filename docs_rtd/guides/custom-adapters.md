# Custom Modality Adapters

While all empirical benchmarks in TwinSieve v1 evaluate **2D Computer Vision** (`Vision2DPatchAdapter`), the core `RecursiveSelectionEngine` and `MicroPatchSelector` never assume 2D images directly. Instead, they communicate through the [`ModalityAdapter`](../reference/config-adapters.md#adaptive_selector.adapters.base.ModalityAdapter) protocol.

---

## The `ModalityAdapter` Contract

Any custom modality class only needs one property and two methods:

```python
from typing import Protocol
import torch

class ModalityAdapter(Protocol):
    @property
    def descriptor_dim(self) -> int:
        """Dimensionality d_p of per-unit lightweight descriptors."""
        ...

    def extract_unit_descriptors(self, batch: torch.Tensor) -> torch.Tensor:
        """Return [B, N_units, d_p] float32 descriptors on batch.device."""
        ...

    def build_scaffold_indices(
        self,
        batch_size: int,
        num_units: int,
        num_scaffold: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Return [B, num_scaffold] unique LongTensor indices in [0, num_units)."""
        ...
```

---

## Skeleton Example: 3D Point-Cloud Superpoint Adapter

For 3D point clouds or RGB-D scenes (e.g., `[B, N_superpoints, 9]` carrying `(x, y, z)` centroids, surface curvature, normal variance, point density, and RGB mean), swap only the adapter:

```python
import torch

class PointCloud3DAdapter:
    """Example ModalityAdapter skeleton for 3D superpoint token bags."""

    @property
    def descriptor_dim(self) -> int:
        return 6  # [curvature, normal_var, density, x, y, z]

    @torch.no_grad()
    def extract_unit_descriptors(self, batch: torch.Tensor) -> torch.Tensor:
        # batch: [B, N_superpoints, 6] -> standardize the 3 geometric signal channels
        sig = batch[..., :3].float()
        sig = (sig - sig.mean(dim=1, keepdim=True)) / (sig.std(dim=1, keepdim=True, unbiased=False) + 1e-5)
        coords = batch[..., 3:6].float()
        return torch.cat([sig, coords], dim=-1)

    @torch.no_grad()
    def build_scaffold_indices(
        self,
        batch_size: int,
        num_units: int,
        num_scaffold: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        # Stratified sampling over spatially ordered superpoints (e.g., Morton / Z-order curve)
        edges = torch.linspace(0, num_units, steps=num_scaffold + 1, device="cpu")
        starts = edges[:-1].floor().long()
        ends = torch.maximum(edges[1:].floor().long(), starts + 1).clamp(max=num_units)
        widths = (ends - starts).clamp(min=1)
        u = torch.rand((batch_size, num_scaffold), generator=generator, device="cpu")
        return (starts.unsqueeze(0) + (u * widths.unsqueeze(0).float()).floor().long()).clamp(max=num_units - 1).to(device)
```

Plug it straight into the unmodified engine:

```python
from adaptive_selector import EngineConfig, RecursiveSelectionEngine

engine = RecursiveSelectionEngine(
    index=scene_embedding_index,
    adapter=PointCloud3DAdapter(),
    config=EngineConfig(),
)
```

!!! info "Experimental Text Prototype"
    An unbenchmarked prototype text adapter also exists in `src/adaptive_selector/adapters/text_llm.py` (`TextLLMAdapter`) to illustrate how lexical-diversity span descriptors fit the same contract. Empirical LLM and 3D benchmarks remain future work.
