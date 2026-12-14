"""2D Vision ModalityAdapter: ultra-fast vectorized patch descriptors & spatial scaffold."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


class Vision2DPatchAdapter:
    """Extracts cheap per-patch visual descriptors for 2D ViT / MAE / DINO pipelines.

    Computes 7 lightweight, gradient-free features per spatial patch in <0.1 ms:
      0. Mean luminance
      1. Local intensity standard deviation (texture energy)
      2. Sobel horizontal/vertical gradient magnitude mean (edge density)
      3. Sobel gradient magnitude std (edge complexity)
      4. Color channel dispersion (chromatic richness)
      5. Normalized vertical coordinate y in [-1, 1]
      6. Normalized horizontal coordinate x in [-1, 1]
    """

    def __init__(self, patch_size: int = 16) -> None:
        self.patch_size = patch_size
        self._sobel_x: torch.Tensor | None = None
        self._sobel_y: torch.Tensor | None = None

    @property
    def descriptor_dim(self) -> int:
        return 7

    def _get_sobel_kernels(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._sobel_x is None or self._sobel_x.device != device:
            kx = torch.tensor(
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                dtype=torch.float32,
                device=device,
            ).view(1, 1, 3, 3)
            ky = kx.transpose(-1, -2).contiguous()
            self._sobel_x = kx
            self._sobel_y = ky
        return self._sobel_x, self._sobel_y

    @torch.no_grad()
    def extract_unit_descriptors(self, batch: torch.Tensor) -> torch.Tensor:
        """Extract [B, N_patches, 7] descriptors from images [B, C, H, W]."""
        x = batch.float()
        b, c, h, w = x.shape
        p = self.patch_size
        if h % p != 0 or w % p != 0:
            raise ValueError(f"Image size ({h}, {w}) must be divisible by patch_size={p}.")
        gh, gw = h // p, w // p
        n_patches = gh * gw

        # Luminance [B, 1, H, W]
        lum = x.mean(dim=1, keepdim=True)

        # Edge magnitude via Sobel filters
        kx, ky = self._get_sobel_kernels(x.device)
        gx = F.conv2d(lum, kx, padding=1)
        gy = F.conv2d(lum, ky, padding=1)
        edge = torch.sqrt(gx * gx + gy * gy + 1e-8)

        # Unfold into patches: [B, gh, gw, p*p]
        lum_p = lum.squeeze(1).unfold(1, p, p).unfold(2, p, p).reshape(b, n_patches, p * p)
        edge_p = edge.squeeze(1).unfold(1, p, p).unfold(2, p, p).reshape(b, n_patches, p * p)

        lum_mean = lum_p.mean(dim=-1)
        lum_std = lum_p.std(dim=-1, unbiased=False)
        edge_mean = edge_p.mean(dim=-1)
        edge_std = edge_p.std(dim=-1, unbiased=False)

        # Color dispersion across channels per patch
        if c > 1:
            # [B, C, n_patches, p*p] -> mean per channel per patch -> std across channels
            ch_p = x.unfold(2, p, p).unfold(3, p, p).reshape(b, c, n_patches, p * p).mean(dim=-1)
            color_disp = ch_p.std(dim=1, unbiased=False)
        else:
            color_disp = torch.zeros_like(lum_mean)

        # Normalized 2D coordinates
        ys = torch.linspace(-1.0, 1.0, steps=gh, device=x.device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, steps=gw, device=x.device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coord_y = grid_y.reshape(1, n_patches).expand(b, -1)
        coord_x = grid_x.reshape(1, n_patches).expand(b, -1)

        desc = torch.stack(
            [lum_mean, lum_std, edge_mean, edge_std, color_disp, coord_y, coord_x],
            dim=-1,
        )
        # Per-image feature standardization on the 5 signal channels (keep coords intact)
        sig = desc[..., :5]
        sig = (sig - sig.mean(dim=1, keepdim=True)) / (sig.std(dim=1, keepdim=True, unbiased=False) + 1e-5)
        return torch.cat([sig, desc[..., 5:]], dim=-1)

    @torch.no_grad()
    def build_scaffold_indices(
        self,
        batch_size: int,
        num_units: int,
        num_scaffold: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Stratified jittered spatial scaffold ensuring uniform global layout coverage."""
        if num_scaffold <= 0:
            return torch.empty((batch_size, 0), dtype=torch.long, device=device)
        if num_scaffold >= num_units:
            return torch.arange(num_units, device=device).unsqueeze(0).expand(batch_size, -1)

        # Divide [0, num_units) into num_scaffold equal strata and sample 1 index per stratum
        # Guarantees spatial spread while remaining fully stochastic across steps.
        edges = torch.linspace(0, num_units, steps=num_scaffold + 1, device="cpu")
        starts = edges[:-1].floor().long()
        ends = torch.maximum(edges[1:].floor().long(), starts + 1).clamp(max=num_units)
        widths = (ends - starts).clamp(min=1)  # [num_scaffold]

        rand_u = torch.rand((batch_size, num_scaffold), generator=generator, device="cpu")
        offsets = (rand_u * widths.unsqueeze(0).float()).floor().long()
        indices = (starts.unsqueeze(0) + offsets).clamp(max=num_units - 1)
        return indices.to(device)

    @staticmethod
    @torch.no_grad()
    def extract_base_image_descriptor(images: torch.Tensor, grid: int = 4) -> torch.Tensor:
        """Compute an ultra-cheap, model-free base image descriptor z_i^(0) for initial indexing.

        Uses pooled spatial color moments + Sobel edge histograms (no pretrained model required,
        strictly honoring the oracle-free setup for From-Scratch Regime A).
        Returns [B, d_0] normalized float32 tensor.
        """
        x = images.float()
        b, c, _, _ = x.shape
        # Coarse spatial color mean & std on a grid x grid pooling layout
        pooled_mean = F.adaptive_avg_pool2d(x, (grid, grid)).reshape(b, -1)
        pooled_sq = F.adaptive_avg_pool2d(x * x, (grid, grid)).reshape(b, -1)
        pooled_std = torch.sqrt((pooled_sq - pooled_mean * pooled_mean).clamp(min=1e-8))

        # Spatial edge energy map
        lum = x.mean(dim=1, keepdim=True)
        kx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=x.device,
        ).view(1, 1, 3, 3)
        ky = kx.transpose(-1, -2).contiguous()
        edge = torch.sqrt(F.conv2d(lum, kx, padding=1) ** 2 + F.conv2d(lum, ky, padding=1) ** 2 + 1e-8)
        pooled_edge = F.adaptive_avg_pool2d(edge, (grid, grid)).reshape(b, -1)

        # Global color stats
        glob_mean = x.mean(dim=(2, 3))
        glob_std = x.std(dim=(2, 3), unbiased=False)

        feat = torch.cat([pooled_mean, pooled_std, pooled_edge, glob_mean, glob_std], dim=-1)
        return F.normalize(feat, dim=-1, eps=1e-6)
