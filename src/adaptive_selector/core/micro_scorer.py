"""Tier 2: Micro Co-Evolving Scaffolded Patch/Token Selector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from adaptive_selector.adapters.base import ModalityAdapter
from adaptive_selector.config import MicroSelectorConfig


@dataclass
class MicroSelectionResult:
    """Output of Tier 2 intra-sample token/patch selection."""

    keep_indices: torch.Tensor       # [B, K_keep] sorted LongTensor of active unit indices
    keep_mask: torch.Tensor          # [B, N_units] bool mask (True = active/kept)
    scaffold_mask: torch.Tensor      # [B, N_units] bool mask (True = part of global scaffold)
    unit_descriptors: torch.Tensor   # [B, N_units, d_p] cached for online scorer update
    predicted_scores: torch.Tensor   # [B, N_units] predicted reducible utility logits


class PatchUtilityMLP(nn.Module):
    """Lightweight state-conditioned scorer g_{omega_t}(u_{i,j}, s_t) -> scalar utility.

    Combines a zero-shot structural energy residual prior (mean of standardized local variance /
    edge / lexical-diversity signal channels, eliminating cold-start foreground dropping) with
    a co-evolving MLP residual initialized near zero that adapts to realized reducible surprise.
    """

    def __init__(self, descriptor_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        # +1 for normalized training progress s_t
        self.net = nn.Sequential(
            nn.Linear(descriptor_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Initialize final layer small so step-0 starts from the structural prior cleanly
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.prior_scale = nn.Parameter(torch.tensor(0.6))

    def forward(self, unit_desc: torch.Tensor, step_progress: float) -> torch.Tensor:
        b, n, d = unit_desc.shape
        # Structural complexity prior from non-coordinate signal channels (e.g., std/edge in 2D,
        # lexical diversity in LLM spans)
        sig_end = max(1, d - 2)
        if sig_end >= 3:
            # Indices 1, 2 (local std + edge energy in 2D; rarity + std in text)
            prior = 0.5 * (unit_desc[..., 1] + unit_desc[..., 2])
        else:
            prior = unit_desc[..., :sig_end].mean(dim=-1)
        prog = torch.full((b, n, 1), float(step_progress), device=unit_desc.device, dtype=unit_desc.dtype)
        inp = torch.cat([unit_desc, prog], dim=-1)
        return self.prior_scale * prior + self.net(inp).squeeze(-1)


class MicroPatchSelector:
    """Selects a global structural scaffold + recursively prioritized active patches/tokens.

    Works identically across 2D image patches, 3D point-cloud superpoints, and LLM spans
    via the ModalityAdapter contract.
    """

    def __init__(
        self,
        adapter: ModalityAdapter,
        config: MicroSelectorConfig,
        device: torch.device,
        seed: int = 42,
    ) -> None:
        self.adapter = adapter
        self.cfg = config
        self.device = device
        self.step: int = 0

        self._seed: int = int(seed)
        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(self._seed)
        self._dev_gens: Dict[str, Optional[torch.Generator]] = {}

        self.scorer = PatchUtilityMLP(
            descriptor_dim=adapter.descriptor_dim,
            hidden_dim=config.scorer_hidden_dim,
        ).to(device)
        self.optimizer = torch.optim.AdamW(
            self.scorer.parameters(),
            lr=config.scorer_lr,
            weight_decay=1e-4,
        )

    def _rand_on_device(self, shape: Tuple[int, ...], device: torch.device) -> torch.Tensor:
        """Generate uniform [0, 1) noise directly on ``device`` (zero CPU->GPU transfer on CUDA/MPS)."""
        if device.type == "cpu":
            return torch.rand(shape, generator=self.gen, device="cpu")
        dev_key = str(device)
        if dev_key not in self._dev_gens:
            try:
                g = torch.Generator(device=device)
                g.manual_seed(self._seed)
                # Verify backend supports torch.rand with this device generator
                _ = torch.rand((1,), generator=g, device=device)
                g.manual_seed(self._seed)
                self._dev_gens[dev_key] = g
            except (RuntimeError, NotImplementedError):
                self._dev_gens[dev_key] = None
        dev_gen = self._dev_gens[dev_key]
        if dev_gen is not None:
            return torch.rand(shape, generator=dev_gen, device=device)
        return torch.rand(shape, generator=self.gen, device="cpu").to(device)

    @torch.no_grad()
    def select(self, batch: torch.Tensor, step_progress: float = 0.0) -> MicroSelectionResult:
        """Select active patch/token indices [B, K_keep] using configured mode (learned, static_sobel, random)."""
        mode = self.cfg.selection_mode
        dev = batch.device
        b = batch.shape[0]

        # Fast-path PatchDropout control: pure uniform random patch dropping with ZERO Sobel overhead
        if mode == "random":
            if hasattr(self.adapter, "patch_size") and batch.ndim == 4:
                p = int(self.adapter.patch_size)
                n = (batch.shape[2] // p) * (batch.shape[3] // p)
            else:
                desc_tmp = self.adapter.extract_unit_descriptors(batch)
                n = desc_tmp.shape[1]
            k_keep = max(1, min(n, int(round(n * self.cfg.keep_ratio))))
            empty_desc = torch.empty((b, n, 0), dtype=torch.float32, device=dev)
            zero_scores = torch.zeros((b, n), dtype=torch.float32, device=dev)
            if not self.cfg.enabled or k_keep >= n:
                all_idx = torch.arange(n, device=dev).unsqueeze(0).expand(b, -1)
                all_mask = torch.ones((b, n), dtype=torch.bool, device=dev)
                return MicroSelectionResult(all_idx, all_mask, all_mask.clone(), empty_desc, zero_scores)

            rand_keys = self._rand_on_device((b, n), dev)
            keep_indices = torch.topk(rand_keys, k=k_keep, dim=1, sorted=False).indices
            keep_indices, _ = torch.sort(keep_indices, dim=1)
            keep_mask = torch.zeros((b, n), dtype=torch.bool, device=dev)
            keep_mask.scatter_(1, keep_indices, True)
            scaffold_mask = torch.zeros((b, n), dtype=torch.bool, device=dev)
            return MicroSelectionResult(
                keep_indices=keep_indices,
                keep_mask=keep_mask,
                scaffold_mask=scaffold_mask,
                unit_descriptors=empty_desc,
                predicted_scores=zero_scores,
            )

        desc = self.adapter.extract_unit_descriptors(batch)  # [B, N, d_p]
        b, n, d = desc.shape
        dev = desc.device

        k_keep = max(1, min(n, int(round(n * self.cfg.keep_ratio))))
        if not self.cfg.enabled or k_keep >= n:
            all_idx = torch.arange(n, device=dev).unsqueeze(0).expand(b, -1)
            all_mask = torch.ones((b, n), dtype=torch.bool, device=dev)
            scores = torch.zeros((b, n), dtype=torch.float32, device=dev)
            return MicroSelectionResult(all_idx, all_mask, all_mask.clone(), desc, scores)

        # 1. Global structural scaffold (supports 1d_linear [V1], 2d_grid [Prop 3], random, or none)
        scaf_mode = self.cfg.scaffold_mode
        if scaf_mode == "none" or self.cfg.scaffold_ratio <= 0.0:
            k_scaf = 0
            scaf_idx = torch.empty((b, 0), dtype=torch.long, device=dev)
        else:
            k_scaf = max(1, min(k_keep, int(round(k_keep * self.cfg.scaffold_ratio))))
            if scaf_mode == "2d_grid" and hasattr(self.adapter, "build_2d_grid_scaffold_indices") and batch.ndim == 4:
                p = int(self.adapter.patch_size)
                scaf_idx = self.adapter.build_2d_grid_scaffold_indices(
                    batch_size=b,
                    grid_h=batch.shape[2] // p,
                    grid_w=batch.shape[3] // p,
                    num_scaffold=k_scaf,
                    device=dev,
                    generator=self.gen,
                )
            elif scaf_mode == "random":
                rk = self._rand_on_device((b, n), dev)
                scaf_idx = torch.topk(rk, k=k_scaf, dim=1, sorted=False).indices
            else:
                scaf_idx = self.adapter.build_scaffold_indices(
                    batch_size=b,
                    num_units=n,
                    num_scaffold=k_scaf,
                    device=dev,
                    generator=self.gen,
                )
        scaffold_mask = torch.zeros((b, n), dtype=torch.bool, device=dev)
        if k_scaf > 0:
            scaffold_mask.scatter_(1, scaf_idx, True)

        # 2. Score patches via static structural energy prior OR co-evolving MLP g_{omega_t}
        if mode == "static_sobel":
            sig_end = max(1, d - 2)
            if sig_end >= 3:
                scores = 0.5 * (desc[..., 1] + desc[..., 2])
            else:
                scores = desc[..., :sig_end].mean(dim=-1)
        else:
            self.scorer.eval()
            scores = self.scorer(desc.to(self.device), step_progress=step_progress).to(dev)
            self.scorer.train()

        # 3. Sample remaining (k_keep - k_scaf) patches without replacement via Gumbel-Top-K
        k_adapt = k_keep - k_scaf
        if k_adapt > 0:
            if mode == "static_sobel":
                # Deterministic top-K structural energy (no stochastic noise confounding static prior)
                masked_scores = scores.masked_fill(scaffold_mask, -1e9)
                adapt_idx = torch.topk(masked_scores, k=k_adapt, dim=1).indices
            else:
                u = self._rand_on_device((b, n), dev).clamp_(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u))
                norm_scores = (scores - scores.mean(dim=1, keepdim=True)) / (
                    scores.std(dim=1, keepdim=True, unbiased=False) + 1e-5
                )
                eff_temp = max(self.cfg.temperature * (1.8 if self.step < self.cfg.warmup_steps else 1.0), 1e-3)
                noisy_logits = norm_scores / eff_temp + gumbel

                # Mask out already-chosen scaffold slots so adaptive indices are strictly disjoint
                noisy_logits = noisy_logits.masked_fill(scaffold_mask, -1e9)
                adapt_idx = torch.topk(noisy_logits, k=k_adapt, dim=1).indices
            keep_indices = torch.cat([scaf_idx, adapt_idx], dim=1) if k_scaf > 0 else adapt_idx
        else:
            keep_indices = scaf_idx

        keep_indices, _ = torch.sort(keep_indices, dim=1)
        keep_mask = torch.zeros((b, n), dtype=torch.bool, device=dev)
        keep_mask.scatter_(1, keep_indices, True)

        return MicroSelectionResult(
            keep_indices=keep_indices,
            keep_mask=keep_mask,
            scaffold_mask=scaffold_mask,
            unit_descriptors=desc,
            predicted_scores=scores,
        )

    def observe(
        self,
        unit_descriptors: torch.Tensor,
        patch_reducible_errors: torch.Tensor,
        active_patch_indices: Optional[torch.Tensor] = None,
        step_progress: float = 0.0,
    ) -> Dict[str, float]:
        """Recursively update micro scorer omega_t to predict per-patch reducible surprise."""
        if self.cfg.selection_mode != "learned":
            return {"micro_scorer_loss": 0.0}
        self.step += 1
        if not self.cfg.enabled or (self.step % self.cfg.update_every != 0):
            return {"micro_scorer_loss": 0.0}

        desc = unit_descriptors.detach().to(self.device)
        targets = patch_reducible_errors.detach().float().to(self.device)

        if active_patch_indices is not None:
            idx = active_patch_indices.to(self.device)
            idx_exp = idx.unsqueeze(-1).expand(-1, -1, desc.shape[-1])
            desc = torch.gather(desc, dim=1, index=idx_exp)

        # Standardize per-sample target surprise so regression stays well-conditioned across epochs
        t_mean = targets.mean(dim=1, keepdim=True)
        t_std = targets.std(dim=1, keepdim=True, unbiased=False) + 1e-5
        targets_norm = ((targets - t_mean) / t_std).clamp(-3.0, 3.0)

        preds = self.scorer(desc, step_progress=step_progress)
        loss = F.smooth_l1_loss(preds, targets_norm)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.scorer.parameters(), max_norm=1.0)
        self.optimizer.step()

        return {"micro_scorer_loss": float(loss.item())}
