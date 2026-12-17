"""Shared-Stem Fast EMA wrapper for frozen-stem Vision Transformer adaptation.

During foundation-model domain adaptation (e.g., ViT-B/16 with the first 8 of 12
Transformer blocks frozen), a naive ``copy.deepcopy(model)`` EMA probe recomputes
all frozen prefix blocks redundantly and stores duplicate weights for frozen layers.

``SharedStemEMAWrapper`` detects the maximal frozen prefix of a ViT adapter,
deep-copies **only** the unfrozen tail blocks, final LayerNorm, classification head,
and optional patch projection head, and reuses the detached intermediate token
sequence from the student's frozen stem forward pass. When the frozen prefix has
no stochastic layers (standard in ``torchvision`` ViT-B/16 where dropout is 0.0),
the EMA logits are mathematically identical to a full-model EMA copy while cutting
EMA parameter memory and EMA probe FLOPs by ~67% (for 4/12 unfrozen blocks).
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn


def _module_has_trainable_params(mod: nn.Module) -> bool:
    return any(p.requires_grad for p in mod.parameters())


def _module_has_stochastic_layers(mod: nn.Module) -> bool:
    for m in mod.modules():
        if isinstance(m, nn.Dropout) and getattr(m, "p", 0.0) > 0.0:
            return True
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
            return True
    return False


class SharedStemEMAWrapper(nn.Module):
    """Memory- and compute-efficient EMA probe sharing a frozen ViT stem.

    Compatible with :class:`TokenBudgetedViTAdapter` and any ViT module exposing
    ``conv_proj``, ``class_token``, ``pos_embedding``, ``dropout``, ``layers``,
    ``ln``, ``head``, ``hidden_dim``, ``patch_size``, and optional ``patch_proj``.

    Args:
        student: The trainable Vision Transformer module to shadow.
        split_idx: Optional explicit index into ``student.layers`` separating the
            shared frozen stem ``layers[:split_idx]`` from the EMA-tracked tail
            ``layers[split_idx:]``. When ``None`` (default), automatically detects
            the largest contiguous frozen prefix starting from input embeddings.
        include_patch_proj: Whether to also track ``student.patch_proj`` when present.
    """

    def __init__(
        self,
        student: nn.Module,
        split_idx: Optional[int] = None,
        include_patch_proj: bool = True,
    ) -> None:
        super().__init__()
        self._validate_student(student)
        # Keep non-submodule reference so ema.eval()/state_dict()/parameters() never mutate or duplicate student
        object.__setattr__(self, "_student_ref", student)

        layers: nn.ModuleList = student.layers  # type: ignore[assignment]
        num_layers = len(layers)
        detected_split = self._detect_frozen_prefix(student)

        if split_idx is None:
            self.split_idx = detected_split
        else:
            if not (0 <= split_idx <= num_layers):
                raise ValueError(f"split_idx must be in [0, {num_layers}], got {split_idx}.")
            if split_idx > detected_split:
                raise ValueError(
                    f"Requested split_idx={split_idx} exceeds maximal frozen prefix "
                    f"({detected_split}); unfrozen prefix layers cannot be shared safely."
                )
            self.split_idx = int(split_idx)

        self.num_layers = num_layers
        self.stem_is_frozen: bool = self.split_idx > 0 or not (
            _module_has_trainable_params(student.conv_proj)  # type: ignore[arg-type]
            or student.class_token.requires_grad  # type: ignore[union-attr]
            or student.pos_embedding.requires_grad  # type: ignore[union-attr]
        )

        # Check whether stem contains any train-mode stochasticity (e.g., Dropout p>0)
        self.stem_has_stochasticity: bool = _module_has_stochastic_layers(
            student.dropout  # type: ignore[arg-type]
        ) or any(
            _module_has_stochastic_layers(layers[i]) for i in range(self.split_idx)
        )

        # Deep-copy ONLY the unfrozen tail modules for the EMA model
        self.ema_tail_layers = nn.ModuleList(
            [copy.deepcopy(layers[i]) for i in range(self.split_idx, num_layers)]
        )
        self.ema_ln = copy.deepcopy(student.ln)  # type: ignore[arg-type]
        self.ema_head = copy.deepcopy(student.head)  # type: ignore[arg-type]
        self.ema_patch_proj: Optional[nn.Module] = (
            copy.deepcopy(student.patch_proj)  # type: ignore[arg-type]
            if (include_patch_proj and hasattr(student, "patch_proj") and student.patch_proj is not None)
            else None
        )

        # Set all EMA tail modules to eval mode with requires_grad=False
        for mod in self._ema_submodules():
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)

        # Pre-pair source and EMA parameter tensors for fused foreach EMA updates
        self._ema_params: List[torch.Tensor] = []
        self._src_params: List[torch.Tensor] = []
        self._anchor_pos: int = 0
        self._bind_param_pairs()

    @property
    def student(self) -> nn.Module:
        """Return the shadowed student ViT module (stored without submodule registration)."""
        return self._student_ref  # type: ignore[return-value]

    @staticmethod
    def _validate_student(student: nn.Module) -> None:
        required = (
            "conv_proj",
            "class_token",
            "pos_embedding",
            "dropout",
            "layers",
            "ln",
            "head",
            "hidden_dim",
            "patch_size",
        )
        missing = [attr for attr in required if not hasattr(student, attr)]
        if missing:
            raise TypeError(
                f"Student module {type(student).__name__} is missing required ViT attributes: {missing}"
            )

    @staticmethod
    def _detect_frozen_prefix(student: nn.Module) -> int:
        """Return maximal layer index ``k`` such that embeddings and ``layers[:k]`` are frozen."""
        if (
            _module_has_trainable_params(student.conv_proj)  # type: ignore[arg-type]
            or student.class_token.requires_grad  # type: ignore[union-attr]
            or student.pos_embedding.requires_grad  # type: ignore[union-attr]
        ):
            return 0
        layers: nn.ModuleList = student.layers  # type: ignore[assignment]
        split = 0
        for blk in layers:
            if _module_has_trainable_params(blk):
                break
            split += 1
        return split

    def _ema_submodules(self) -> List[nn.Module]:
        mods: List[nn.Module] = [self.ema_tail_layers, self.ema_ln, self.ema_head]
        if self.ema_patch_proj is not None:
            mods.append(self.ema_patch_proj)
        return mods

    def _bind_param_pairs(self) -> None:
        src_layers: nn.ModuleList = self.student.layers  # type: ignore[assignment]
        pairs: List[Tuple[nn.Module, nn.Module]] = [
            (self.ema_tail_layers[idx], src_layers[self.split_idx + idx])
            for idx in range(len(self.ema_tail_layers))
        ]
        pairs.append((self.ema_ln, self.student.ln))  # type: ignore[arg-type]
        pairs.append((self.ema_head, self.student.head))  # type: ignore[arg-type]
        if self.ema_patch_proj is not None:
            pairs.append((self.ema_patch_proj, self.student.patch_proj))  # type: ignore[arg-type]

        self._ema_params.clear()
        self._src_params.clear()
        self._anchor_pos = 0
        for ema_mod, src_mod in pairs:
            if ema_mod is self.ema_head:
                self._anchor_pos = len(self._ema_params)
            for p_ema, p_src in zip(ema_mod.parameters(), src_mod.parameters()):
                self._ema_params.append(p_ema.data)
                self._src_params.append(p_src.data)

    @torch.no_grad()
    def update_ema(self, alpha: float = 0.995) -> None:
        """Apply fused exponential moving average update over unfrozen tail weights only.

        Args:
            alpha: Decay factor in ``[0, 1]``. Higher values yield a slower-moving
                EMA probe (e.g., ``0.995``).
        """
        if not self._ema_params:
            return
        # Re-bind transparently if either student or EMA moved device/dtype via .to()
        head_ema_p = next(self.ema_head.parameters())
        head_src_p = next(self.student.head.parameters())  # type: ignore[union-attr]
        if (
            self._ema_params[self._anchor_pos].data_ptr() != head_ema_p.data_ptr()
            or self._src_params[self._anchor_pos].data_ptr() != head_src_p.data_ptr()
        ):
            self._bind_param_pairs()
        alpha_f = float(alpha)
        torch._foreach_mul_(self._ema_params, alpha_f)
        torch._foreach_add_(self._ema_params, self._src_params, alpha=1.0 - alpha_f)

    def _run_stem(
        self,
        x: torch.Tensor,
        keep_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run patch embedding, token gathering, and frozen prefix ``layers[:split_idx]``."""
        s = self.student
        b = x.shape[0]
        tokens = s.conv_proj(x).flatten(2).transpose(1, 2)  # type: ignore[operator]
        patch_pos = s.pos_embedding[:, 1:, :]  # type: ignore[index]
        cls_pos = s.pos_embedding[:, :1, :]  # type: ignore[index]

        tokens = tokens + patch_pos
        if keep_indices is not None:
            idx_exp = keep_indices.unsqueeze(-1).expand(-1, -1, int(s.hidden_dim))  # type: ignore[arg-type]
            tokens = torch.gather(tokens, dim=1, index=idx_exp)

        cls = s.class_token.expand(b, -1, -1) + cls_pos  # type: ignore[union-attr]
        seq = s.dropout(torch.cat([cls, tokens], dim=1))  # type: ignore[operator]
        for i in range(self.split_idx):
            seq = s.layers[i](seq)  # type: ignore[index]
        return seq

    @staticmethod
    def _compute_patch_mse(
        x: torch.Tensor,
        seq_tokens: torch.Tensor,
        patch_proj: nn.Module,
        patch_size: int,
        keep_indices: Optional[torch.Tensor],
    ) -> torch.Tensor:
        b = x.shape[0]
        p = int(patch_size)
        gh, gw = x.shape[2] // p, x.shape[3] // p
        target_p = (
            x.reshape(b, 3, gh, p, gw, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(b, gh * gw, 3 * p * p)
        )
        if keep_indices is not None:
            t_exp = keep_indices.unsqueeze(-1).expand(-1, -1, target_p.shape[-1])
            target_p = torch.gather(target_p, dim=1, index=t_exp)
        pred_p = patch_proj(seq_tokens)
        return ((pred_p - target_p) ** 2).mean(dim=-1)

    def forward_student(
        self,
        x: torch.Tensor,
        keep_indices: Optional[torch.Tensor] = None,
        return_patch_errors: bool = False,
        detach_patch_head: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Run student forward pass and return detached stem activations for EMA reuse.

        Args:
            x: Input image batch ``[B, 3, H, W]``.
            keep_indices: Optional active token indices ``[B, K_keep]``.
            return_patch_errors: Whether to compute per-patch reconstruction MSE.
            detach_patch_head: If ``True``, detach token representations before
                ``patch_proj`` so no auxiliary reconstruction gradient enters the backbone.

        Returns:
            Tuple ``(logits, cls_emb, patch_errs, stem_seq_detached)``.
        """
        s = self.student
        use_no_grad_stem = self.stem_is_frozen and (not x.requires_grad)
        if use_no_grad_stem:
            with torch.no_grad():
                stem_seq = self._run_stem(x, keep_indices=keep_indices)
        else:
            stem_seq = self._run_stem(x, keep_indices=keep_indices)

        seq = stem_seq
        for i in range(self.split_idx, self.num_layers):
            seq = s.layers[i](seq)  # type: ignore[index]
        seq = s.ln(seq)  # type: ignore[operator]

        cls_emb = seq[:, 0]
        logits = s.head(cls_emb)  # type: ignore[operator]

        patch_errs: Optional[torch.Tensor] = None
        if return_patch_errors and hasattr(s, "patch_proj") and s.patch_proj is not None:
            tok_repr = seq[:, 1:].detach() if detach_patch_head else seq[:, 1:]
            patch_errs = self._compute_patch_mse(
                x=x,
                seq_tokens=tok_repr,
                patch_proj=s.patch_proj,  # type: ignore[arg-type]
                patch_size=int(s.patch_size),  # type: ignore[arg-type]
                keep_indices=keep_indices,
            )

        return logits, cls_emb, patch_errs, stem_seq.detach()

    @torch.no_grad()
    def forward_ema_from_stem(
        self,
        stem_seq: torch.Tensor,
        x: Optional[torch.Tensor] = None,
        keep_indices: Optional[torch.Tensor] = None,
        return_patch_errors: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Run the EMA probe exclusively through unfrozen tail layers from ``stem_seq``.

        Args:
            stem_seq: Detached intermediate token sequence from :meth:`forward_student`.
            x: Original image batch (required only when ``return_patch_errors=True``).
            keep_indices: Optional active token indices (required only if
                ``return_patch_errors=True`` and tokens were dropped).
            return_patch_errors: Whether to compute EMA per-patch MSE.

        Returns:
            Tuple ``(ema_logits, ema_cls_emb, ema_patch_errs)``.
        """
        if self.ema_tail_layers.training:
            for mod in self._ema_submodules():
                mod.eval()
        seq = stem_seq
        for blk in self.ema_tail_layers:
            seq = blk(seq)
        seq = self.ema_ln(seq)

        cls_emb = seq[:, 0]
        logits = self.ema_head(cls_emb)

        patch_errs: Optional[torch.Tensor] = None
        if return_patch_errors and self.ema_patch_proj is not None:
            if x is None:
                raise ValueError("x must be provided when return_patch_errors=True.")
            patch_errs = self._compute_patch_mse(
                x=x,
                seq_tokens=seq[:, 1:],
                patch_proj=self.ema_patch_proj,
                patch_size=int(self.student.patch_size),  # type: ignore[arg-type]
                keep_indices=keep_indices,
            )

        return logits, cls_emb, patch_errs

    def param_savings_stats(self) -> Dict[str, float]:
        """Report parameter count and estimated FLOP savings relative to a full EMA copy.

        Returns:
            Dictionary containing total student parameters, EMA tail parameters,
            frozen/trainable layer counts, and percentage reductions.
        """
        student_params = sum(p.numel() for p in self.student.parameters())
        ema_params = sum(p.numel() for p in self.parameters())
        reduction_pct = 100.0 * (1.0 - (ema_params / max(student_params, 1)))
        block_flop_reduction_pct = 100.0 * (self.split_idx / max(self.num_layers, 1))
        return {
            "student_total_params": float(student_params),
            "ema_tail_params": float(ema_params),
            "frozen_stem_layers": float(self.split_idx),
            "trainable_tail_layers": float(self.num_layers - self.split_idx),
            "param_reduction_pct": float(reduction_pct),
            "estimated_block_flop_reduction_pct": float(block_flop_reduction_pct),
        }
