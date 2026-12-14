"""Cross-Modal Transfer Runner: LLM LoRA Fine-Tuning (SFT) with ReSel Macro Selection.

Uses a clean, zero-dependency native PyTorch LoRA wrapper (immune to `peft`/`torchao`
version mismatches on Kaggle containers) and demonstrates that the EXACT SAME
`RecursiveSelectionEngine` built for 2D Vision transfers zero-change to noisy/redundant
LLM instruction fine-tuning.

Requirements on Kaggle (pre-installed):
    transformers, datasets, torch
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from adaptive_selector import (
    EmbeddingIndex,
    EngineConfig,
    MacroSelectorConfig,
    MicroSelectorConfig,
    RecursiveSelectionEngine,
    StepTelemetry,
    resolve_device,
)
from adaptive_selector.adapters.text_llm import TextLLMAdapter
from adaptive_selector.torch_api.baselines import (
    InfoBatchSelector,
    RawLossMiningSelector,
    StaticSemDeDupSelector,
    UniformSelector,
)


class NativeLoRALinear(nn.Module):
    """Lightweight zero-dependency LoRA adapter around any frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / float(r)
        self.drop = nn.Dropout(dropout)
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        dx = F.linear(F.linear(self.drop(x.float()), self.lora_a), self.lora_b) * self.scale
        return out + dx.to(out.dtype)


def inject_native_lora(
    model: nn.Module,
    target_suffixes: Tuple[str, ...] = ("q_proj", "v_proj"),
    r: int = 8,
    alpha: float = 16.0,
) -> int:
    """Freeze base LLM weights and wrap matching Linear projections with NativeLoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)
    replaced = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and any(name.endswith(sfx) for sfx in target_suffixes):
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, NativeLoRALinear(module, r=r, alpha=alpha))
            replaced += 1
    if replaced == 0:
        raise RuntimeError(f"No Linear modules matched target_suffixes={target_suffixes}")
    return replaced


def inject_sft_stress(
    prompts: List[str],
    responses: List[str],
    dup_fraction: float = 0.30,
    noise_fraction: float = 0.25,
    seed: int = 42,
) -> Tuple[List[str], List[str], np.ndarray, np.ndarray]:
    """Inject realistic enterprise SFT data issues: near-duplicate tickets & corrupted outputs."""
    rng = np.random.default_rng(seed)
    n = len(prompts)
    p_out = list(prompts)
    r_out = list(responses)
    is_noise = [False] * n
    is_dup = [False] * n

    n_dup = int(round(n * dup_fraction))
    dup_seeds = rng.choice(n, size=min(40, n), replace=False)
    for _ in range(n_dup):
        idx = int(rng.choice(dup_seeds))
        p_out.append(prompts[idx] + " ")
        r_out.append(responses[idx])
        is_noise.append(False)
        is_dup.append(True)

    n_noise = int(round(n * noise_fraction))
    for _ in range(n_noise):
        p_idx = int(rng.integers(0, n))
        gibberish = " ".join(
            "".join(rng.choice(list("xqzvjkwp091827"), size=int(rng.integers(4, 10))))
            for _ in range(25)
        )
        p_out.append(prompts[p_idx])
        r_out.append(gibberish)
        is_noise.append(True)
        is_dup.append(False)

    perm = rng.permutation(len(p_out))
    return (
        [p_out[i] for i in perm],
        [r_out[i] for i in perm],
        np.array(is_noise, dtype=bool)[perm],
        np.array(is_dup, dtype=bool)[perm],
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Cross-Modal LLM LoRA SFT Benchmark with ReSel")
    p.add_argument("--model", type=str, default="HuggingFaceTB/SmolLM2-360M")
    p.add_argument("--dataset", type=str, default="tatsu-lab/alpaca")
    p.add_argument("--max-train", type=int, default=4000)
    p.add_argument("--max-val", type=int, default=400)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--method", choices=["uniform", "raw_loss", "infobatch", "static_semdedup", "resel_macro"], default="resel_macro")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--budget-sec", type=float, default=180.0)
    p.add_argument("--clusters", type=int, default=32)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()

    try:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "LLM SFT runner requires transformers & datasets: pip install transformers datasets"
        ) from exc

    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ds = load_dataset(args.dataset, split="train").shuffle(seed=args.seed)
    val_slice = ds.select(range(args.max_val))
    tr_slice = ds.select(range(args.max_val, args.max_val + args.max_train))

    def fmt(row) -> Tuple[str, str]:
        inst = row.get("instruction", "")
        inp = row.get("input", "")
        prompt = f"### Instruction:\n{inst}\n" + (f"### Input:\n{inp}\n" if inp else "") + "### Response:\n"
        return prompt, row.get("output", "")

    tr_prompts, tr_resps = zip(*[fmt(r) for r in tr_slice])
    val_prompts, val_resps = zip(*[fmt(r) for r in val_slice])
    tr_prompts_s, tr_resps_s, is_noise, is_dup = inject_sft_stress(list(tr_prompts), list(tr_resps), seed=args.seed)
    tr_texts = [p_ + r_ for p_, r_ in zip(tr_prompts_s, tr_resps_s)]
    val_texts = [p_ + r_ for p_, r_ in zip(val_prompts, val_resps)]

    t_setup0 = time.perf_counter()
    base_desc = TextLLMAdapter.extract_base_text_descriptors(tr_texts, dim=128, seed=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model)
    n_lora = inject_native_lora(model, target_suffixes=("q_proj", "v_proj"), r=8, alpha=16.0)
    model = model.to(device)
    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    use_amp = (device.type == "cuda") and args.amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    n_samples = len(tr_texts)
    engine = None
    baseline = None
    if args.method == "uniform":
        baseline = UniformSelector(n_samples, seed=args.seed)
    elif args.method == "raw_loss":
        baseline = RawLossMiningSelector(n_samples, seed=args.seed)
    elif args.method == "infobatch":
        baseline = InfoBatchSelector(n_samples, prune_ratio=0.5, seed=args.seed)
    elif args.method == "static_semdedup":
        baseline = StaticSemDeDupSelector(base_desc, keep_fraction=0.6, num_clusters=args.clusters, seed=args.seed)
    else:
        index = EmbeddingIndex(base_desc, initial_clusters=args.clusters, dup_cos_thresh=0.97, seed=args.seed)
        cfg = EngineConfig(
            macro=MacroSelectorConfig(
                initial_clusters=args.clusters,
                max_clusters=args.clusters * 2,
                velocity_mode="dual_ema",  # Zero extra LLM forward passes!
                warmup_steps=20,
                projector_update_every=12,
                rank_update_every=24,
                refine_clusters_every=300,
            ),
            micro=MicroSelectorConfig(enabled=False),
            device=str(device),
            seed=args.seed,
        )
        engine = RecursiveSelectionEngine(index=index, config=cfg)

    setup_sec = time.perf_counter() - t_setup0
    start_wall = time.perf_counter() - setup_sec
    step = 0
    noise_cnt = 0
    dup_cnt = 0
    tot_cnt = 0

    while (time.perf_counter() - start_wall) < args.budget_sec:
        if engine is not None:
            batch_ids = engine.sample_batch_indices(args.batch_size)
            weights_t = torch.ones(args.batch_size, device=device)
        else:
            assert baseline is not None
            batch_ids, w_np = baseline.sample_batch_indices(args.batch_size)
            weights_t = torch.from_numpy(w_np).to(device)

        noise_cnt += int(is_noise[batch_ids].sum())
        dup_cnt += int(is_dup[batch_ids].sum())
        tot_cnt += len(batch_ids)

        enc = tokenizer(
            [tr_texts[int(i)] for i in batch_ids],
            padding=True,
            truncation=True,
            max_length=args.max_len,
            return_tensors="pt",
        ).to(device)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100

        need_emb = (engine is not None) and ((step + 1) % 12 == 0)
        if engine is not None:
            engine.profiler.start("backbone")

        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(**enc, output_hidden_states=need_emb)
            shift_logits = out.logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            tok_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view(shift_labels.size())
            valid = (shift_labels != -100).float()
            sample_losses = (tok_loss * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
            loss = (sample_losses * weights_t).mean()
            pooled_emb = None
            if need_emb:
                pooled_emb = (
                    out.hidden_states[-1] * enc["attention_mask"].unsqueeze(-1)
                ).sum(dim=1) / enc["attention_mask"].sum(dim=1, keepdim=True).clamp(min=1.0)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Pull losses to CPU inside backbone timer for exact async-safe GPU overhead attribution
        sl_cpu = sample_losses.detach().cpu()

        if engine is not None:
            engine.profiler.stop("backbone")
            engine.observe(
                batch_ids,
                StepTelemetry(
                    sample_losses=sl_cpu,
                    embeddings=pooled_emb.detach() if pooled_emb is not None else None,
                    step_progress=min(1.0, (time.perf_counter() - start_wall) / args.budget_sec),
                ),
            )
        else:
            assert baseline is not None
            baseline.observe(batch_ids, sl_cpu.numpy())
        step += 1

    # Evaluate clean held-out validation perplexity
    model.eval()
    val_losses = []
    with torch.no_grad():
        for start in range(0, len(val_texts), args.batch_size):
            enc = tokenizer(
                val_texts[start : start + args.batch_size],
                padding=True,
                truncation=True,
                max_length=args.max_len,
                return_tensors="pt",
            ).to(device)
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(**enc, labels=labels)
            val_losses.append(float(out.loss.item()))

    val_ce = float(np.mean(val_losses))
    result = {
        "method": args.method,
        "model": args.model,
        "lora_layers": n_lora,
        "steps": step,
        "val_loss": round(val_ce, 4),
        "val_ppl": round(float(np.exp(min(val_ce, 20.0))), 2),
        "noise_sampled_pct": round(100.0 * noise_cnt / max(tot_cnt, 1), 1),
        "dup_sampled_pct": round(100.0 * dup_cnt / max(tot_cnt, 1), 1),
        "setup_sec": round(setup_sec, 2),
        "selector_overhead_pct": round(100.0 * engine.profiler.overhead_ratio(), 2) if engine else 0.0,
    }
    print("LLM SFT RESULT:", json.dumps(result))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
