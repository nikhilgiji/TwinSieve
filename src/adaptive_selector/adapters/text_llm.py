"""Text / LLM ModalityAdapter: oracle-free document descriptors & token-span selection."""

from __future__ import annotations

from typing import Sequence
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
import torch


class TextLLMAdapter:
    """ModalityAdapter for LLM fine-tuning / SFT corpora (demonstrates Vision -> LLM generality).

    - Base sample descriptors z_i^(0): fast, model-free signed random projection of word + char
      n-grams (runs in seconds on 100K+ prompts without calling any embedding API).
    - Unit descriptors u_{i,j}: per-token-span cheap lexical/positional statistics for optional
      Tier 2 selective token-span loss weighting (analogous to Rho-1).
    """

    def __init__(self, span_size: int = 16, base_dim: int = 128) -> None:
        self.span_size = span_size
        self.base_dim = base_dim

    @property
    def descriptor_dim(self) -> int:
        return 5

    @staticmethod
    def extract_base_text_descriptors(
        texts: Sequence[str],
        dim: int = 128,
        seed: int = 42,
    ) -> np.ndarray:
        """Compute L2-normalized oracle-free dense descriptors [M, dim] for text/instruction corpora.

        Combines fast signed random projections of char n-grams (semantic & near-duplicate structure)
        with 8 universal model-free lexical-structure features (character entropy, vowel/whitespace
        ratios, digit/alnum density, word-length stats, log-length) so corrupted/garbled outputs
        separate cleanly into their own manifold clusters for reducible-velocity noise rejection.
        """
        n_struct = 8
        sem_dim = max(8, dim - n_struct)

        vec = HashingVectorizer(
            n_features=4096,
            analyzer="char_wb",
            ngram_range=(3, 5),
            alternate_sign=True,
            norm="l2",
            dtype=np.float32,
        )
        sparse_x = vec.transform(texts)
        rng = np.random.default_rng(seed)
        proj = rng.normal(0.0, 1.0 / np.sqrt(sem_dim), size=(4096, sem_dim)).astype(np.float32)
        sem = np.asarray(sparse_x @ proj, dtype=np.float32)
        sem /= np.maximum(np.linalg.norm(sem, axis=-1, keepdims=True), 1e-8)

        # Universal model-free lexical structure features (fast pure-Python/NumPy pass)
        vowels = set("aeiouAEIOU")
        struct = np.zeros((len(texts), n_struct), dtype=np.float32)
        for i, txt in enumerate(texts):
            # Focus structural stats on the response portion when formatted with "### Response:"
            resp = txt.split("### Response:")[-1] if "### Response:" in txt else txt
            s = resp.strip() or txt
            n_ch = max(len(s), 1)
            n_alpha = sum(c.isalpha() for c in s)
            n_vowel = sum(c in vowels for c in s)
            n_digit = sum(c.isdigit() for c in s)
            n_space = sum(c.isspace() for c in s)
            words = s.split()
            n_words = max(len(words), 1)
            avg_wlen = sum(len(w) for w in words) / float(n_words)
            uniq_word_ratio = len(set(w.lower() for w in words)) / float(n_words)

            # Shannon character entropy
            counts: dict[str, int] = {}
            for ch in s:
                counts[ch] = counts.get(ch, 0) + 1
            probs = np.fromiter(counts.values(), dtype=np.float32) / float(n_ch)
            ch_ent = float(-np.sum(probs * np.log(probs + 1e-8)))

            struct[i] = [
                n_vowel / max(float(n_alpha), 1.0),
                n_digit / float(n_ch),
                n_space / float(n_ch),
                n_alpha / float(n_ch),
                min(avg_wlen, 25.0) / 10.0,
                uniq_word_ratio,
                ch_ent / 4.0,
                np.log1p(float(n_ch)) / 6.0,
            ]

        # Standardize structural block and balance energy with semantic block
        s_mean = struct.mean(axis=0, keepdims=True)
        s_std = struct.std(axis=0, keepdims=True) + 1e-5
        struct_z = np.clip((struct - s_mean) / s_std, -4.0, 4.0)
        struct_z /= np.maximum(np.linalg.norm(struct_z, axis=-1, keepdims=True), 1e-8)

        # Combine semantic (0.75) + structural (0.65) onto the unit sphere
        combined = np.concatenate([0.75 * sem, 0.65 * struct_z], axis=-1).astype(np.float32)
        norms = np.linalg.norm(combined, axis=-1, keepdims=True)
        return combined / np.maximum(norms, 1e-8)

    @torch.no_grad()
    def extract_unit_descriptors(self, batch: torch.Tensor) -> torch.Tensor:
        """Extract [B, N_spans, 5] lightweight descriptors from token ID tensor [B, SeqLen].

        Features per span:
          0. Unique-token ratio (lexical diversity; detects boilerplate/repetition spans)
          1. Log mean token ID proxy (rarity proxy in BPE vocabularies where higher IDs are rarer)
          2. Token ID std (structural heterogeneity)
          3. Non-padding density
          4. Normalized sequence position in [-1, 1]
        """
        ids = batch.long()
        b, seq_len = ids.shape
        s = self.span_size
        n_spans = seq_len // s
        if n_spans == 0:
            raise ValueError(f"Sequence length {seq_len} must be >= span_size={s}.")
        trimmed = ids[:, : n_spans * s].reshape(b, n_spans, s)

        # Unique token ratio per span (vectorized via sorting adjacent diffs)
        sorted_ids, _ = torch.sort(trimmed, dim=-1)
        is_new = torch.ones_like(sorted_ids, dtype=torch.float32)
        is_new[..., 1:] = (sorted_ids[..., 1:] != sorted_ids[..., :-1]).float()
        uniq_ratio = is_new.mean(dim=-1)

        ids_f = trimmed.float()
        rarity_proxy = torch.log1p(ids_f.clamp(min=0.0)).mean(dim=-1)
        id_std = torch.log1p(ids_f.clamp(min=0.0)).std(dim=-1, unbiased=False)
        non_pad = (trimmed != 0).float().mean(dim=-1)

        pos = torch.linspace(-1.0, 1.0, steps=n_spans, device=ids.device, dtype=torch.float32)
        pos_b = pos.unsqueeze(0).expand(b, -1)

        desc = torch.stack([uniq_ratio, rarity_proxy, id_std, non_pad, pos_b], dim=-1)
        sig = desc[..., :4]
        sig = (sig - sig.mean(dim=1, keepdim=True)) / (sig.std(dim=1, keepdim=True, unbiased=False) + 1e-5)
        return torch.cat([sig, desc[..., 4:]], dim=-1)

    @torch.no_grad()
    def build_scaffold_indices(
        self,
        batch_size: int,
        num_units: int,
        num_scaffold: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if num_scaffold <= 0:
            return torch.empty((batch_size, 0), dtype=torch.long, device=device)
        if num_scaffold >= num_units:
            return torch.arange(num_units, device=device).unsqueeze(0).expand(batch_size, -1)
        edges = torch.linspace(0, num_units, steps=num_scaffold + 1, device="cpu")
        starts = edges[:-1].floor().long()
        ends = torch.maximum(edges[1:].floor().long(), starts + 1).clamp(max=num_units)
        widths = (ends - starts).clamp(min=1)
        rand_u = torch.rand((batch_size, num_scaffold), generator=generator, device="cpu")
        offsets = (rand_u * widths.unsqueeze(0).float()).floor().long()
        return (starts.unsqueeze(0) + offsets).clamp(max=num_units - 1).to(device)
