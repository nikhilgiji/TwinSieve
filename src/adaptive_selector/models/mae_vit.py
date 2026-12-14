"""Masked Autoencoder (ViT-MAE) with native ReSel Tier-2 Informative Token Budgeting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn


@dataclass
class MAEOutput:
    """Structured forward output of AdaptiveMAE carrying ReSel telemetry tensors."""

    loss: torch.Tensor                        # Scalar mean loss
    sample_losses: torch.Tensor               # [B] per-sample reconstruction MSE
    embeddings: torch.Tensor                  # [B, D_enc] mean-pooled encoder features
    masked_patch_errors: torch.Tensor         # [B, K_mask] per-masked-patch MSE
    masked_patch_indices: torch.Tensor        # [B, K_mask] original patch indices in [0, N)


class AdaptiveMAE(nn.Module):
    """ViT-based Masked Autoencoder supporting Tier 2 active token budgeting.

    When `active_indices` [B, K_active] is provided by ReSel's MicroPatchSelector,
    redundant background patches are excluded from BOTH encoder and decoder self-attention,
    producing true quadratic attention FLOP reductions while focusing reconstruction
    gradients on the global scaffold + recursively selected frontier patches.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 384,       # ViT-Small default
        depth: int = 12,
        num_heads: int = 6,
        decoder_embed_dim: int = 192,
        decoder_depth: int = 4,
        decoder_num_heads: int = 6,
        mlp_ratio: float = 4.0,
        norm_pix_loss: bool = True,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size={img_size} must be divisible by patch_size={patch_size}")
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.embed_dim = embed_dim
        self.decoder_embed_dim = decoder_embed_dim
        self.norm_pix_loss = norm_pix_loss

        # Encoder
        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, embed_dim) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth, enable_nested_tensor=False)
        self.encoder_norm = nn.LayerNorm(embed_dim)

        # Lightweight Decoder
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.randn(1, self.num_patches, decoder_embed_dim) * 0.02)

        dec_layer = nn.TransformerEncoderLayer(
            d_model=decoder_embed_dim,
            nhead=decoder_num_heads,
            dim_feedforward=int(decoder_embed_dim * mlp_ratio),
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=decoder_depth, enable_nested_tensor=False)
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size * patch_size * in_chans)

        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        b, c, h, w = imgs.shape
        p = self.patch_size
        gh, gw = h // p, w // p
        return imgs.reshape(b, c, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, c * p * p)

    @torch.no_grad()
    def encode_features(self, imgs: torch.Tensor) -> torch.Tensor:
        """Full-image evaluation feature extractor (for k-NN / linear probe evaluation)."""
        b = imgs.shape[0]
        tokens = self.patch_embed(imgs).flatten(2).transpose(1, 2) + self.pos_embed
        cls = self.cls_token.expand(b, -1, -1)
        seq = self.encoder_norm(self.encoder(torch.cat([cls, tokens], dim=1)))
        return seq[:, 1:].mean(dim=1)

    def forward(
        self,
        imgs: torch.Tensor,
        mask_ratio: float = 0.75,
        active_indices: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
        mask_noise: Optional[torch.Tensor] = None,
    ) -> MAEOutput:
        """Forward pass supporting optional Tier-2 active_indices [B, K_active].

        Passing a deterministic `mask_noise` [B, K_active] lets the EMA teacher evaluate
        the EXACT same visible/masked partition for zero-variance reducible error estimation.
        """
        b = imgs.shape[0]
        device = imgs.device

        # Patchify embeddings: [B, N, D_enc]
        tokens = self.patch_embed(imgs).flatten(2).transpose(1, 2) + self.pos_embed

        if active_indices is None:
            active_indices = torch.arange(self.num_patches, device=device).unsqueeze(0).expand(b, -1)
        k_active = active_indices.shape[1]

        # Restrict tokens to active subset
        idx_enc = active_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)
        active_tokens = torch.gather(tokens, dim=1, index=idx_enc)  # [B, K_active, D_enc]

        # Split active_tokens into visible vs. masked subsets
        k_vis = max(1, int(round(k_active * (1.0 - mask_ratio))))
        k_mask = k_active - k_vis
        if k_mask <= 0:
            k_vis = max(1, k_active - 1)
            k_mask = k_active - k_vis

        if mask_noise is None:
            mask_noise = torch.rand((b, k_active), device=device)
        perm = torch.argsort(mask_noise, dim=1)
        vis_local = perm[:, :k_vis]
        mask_local = perm[:, k_vis:]

        vis_orig_idx = torch.gather(active_indices, dim=1, index=vis_local)
        mask_orig_idx = torch.gather(active_indices, dim=1, index=mask_local)

        # Encode ONLY visible active patches
        vis_tokens = torch.gather(
            active_tokens,
            dim=1,
            index=vis_local.unsqueeze(-1).expand(-1, -1, self.embed_dim),
        )
        cls = self.cls_token.expand(b, -1, -1)
        enc_seq = self.encoder_norm(self.encoder(torch.cat([cls, vis_tokens], dim=1)))
        enc_vis = enc_seq[:, 1:]
        pooled_emb = enc_vis.mean(dim=1)  # [B, D_enc]

        # Decode ONLY active patches (visible + masked targets)
        dec_vis = self.decoder_embed(enc_vis)
        dec_pos = self.decoder_pos_embed.expand(b, -1, -1)
        vis_dec_pos = torch.gather(dec_pos, dim=1, index=vis_orig_idx.unsqueeze(-1).expand(-1, -1, self.decoder_embed_dim))
        mask_dec_pos = torch.gather(dec_pos, dim=1, index=mask_orig_idx.unsqueeze(-1).expand(-1, -1, self.decoder_embed_dim))

        dec_vis = dec_vis + vis_dec_pos
        dec_mask = self.mask_token.expand(b, k_mask, -1) + mask_dec_pos

        dec_seq = self.decoder_norm(self.decoder(torch.cat([dec_vis, dec_mask], dim=1)))
        pred_masked = self.decoder_pred(dec_seq[:, k_vis:])  # [B, K_mask, C*P*P]

        # Compute per-masked-patch MSE target
        target_all = self.patchify(imgs)  # [B, N, C*P*P]
        if self.norm_pix_loss:
            mean = target_all.mean(dim=-1, keepdim=True)
            var = target_all.var(dim=-1, keepdim=True, unbiased=False)
            target_all = (target_all - mean) / (var + 1e-6).sqrt()

        target_masked = torch.gather(
            target_all,
            dim=1,
            index=mask_orig_idx.unsqueeze(-1).expand(-1, -1, target_all.shape[-1]),
        )
        patch_mse = ((pred_masked - target_masked) ** 2).mean(dim=-1)  # [B, K_mask]
        sample_losses = patch_mse.mean(dim=-1)  # [B]

        if sample_weights is not None:
            loss = (sample_losses * sample_weights).mean()
        else:
            loss = sample_losses.mean()

        return MAEOutput(
            loss=loss,
            sample_losses=sample_losses,
            embeddings=pooled_emb,
            masked_patch_errors=patch_mse,
            masked_patch_indices=mask_orig_idx,
        )
