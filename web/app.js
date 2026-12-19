/* ==========================================================================
   TwinSieve Multi-Page Open-Source Runtime (Home · Research · API & SDK)
   Automatically probes GET /v1/health to bind live PyTorch FastAPI endpoints,
   with instant client-side fallback for static GitHub Pages hosting.
   ========================================================================== */

(function () {
  "use strict";

  const STATE = {
    apiLive: false,
    apiBase: window.location.protocol.startsWith("http") ? window.location.origin : "",
    currentImageEl: null,
    currentSamplePath: "web/samples/dolphin.png",
    macroSessionId: null,
    macroSimState: null,
    activeSuite: "gate_a_vit",
    activeCodeTab: "python_client",
  };

  // ==================== VERIFIED TESLA T4 BENCHMARKS ====================
  const BENCHMARK_SUITES = {
    gate_a_vit: {
      columns: ["Method (270s ViT-B/16, 3 Seeds)", "30s Val", "120s Val", "270s Val", "10k Test", "Test Tail", "AUC", "Noise %", "Dup %", "EMA Latency"],
      rows: [
        { method: "A0 Uniform Full (100%)", vals: ["59.24%", "75.31%", "80.34 ± 0.27%", "80.29 ± 0.49%", "72.89%", "70.18", "16.13%", "19.33%", "0.00s"] },
        { method: "B1 InfoBatch (multi-epoch)", vals: ["59.25%", "74.93%", "80.32 ± 0.42%", "80.48 ± 0.27%", "72.95%", "69.93", "19.92%", "17.26%", "0.00s"], badCol: 6 },
        { method: "B2 FaithfulSemDeDup (100%)", vals: ["63.59%", "75.74%", "80.85 ± 0.33%", "80.66 ± 0.36%", "73.56%", "71.33", "20.04%", "0.85%", "0.00s"], badCol: 6 },
        { method: "A1 Macro Full (100%) — #1", ours: true, vals: ["64.15%", "76.76%", "81.15 ± 0.19%", "80.87 ± 0.20%", "73.71%", "71.88", "0.80% (20.2x)", "2.41%", "19.05s"] },
        { method: "A5 Macro + PatchDrop (55%)", vals: ["66.14%", "76.93%", "80.35 ± 0.35%", "80.50 ± 0.17%", "73.67%", "71.64", "0.62%", "2.48%", "18.68s"], goodCols: [1, 6] },
        { method: "A7 Full V1 Learned (55%)", vals: ["65.94%", "76.34%", "79.64 ± 0.28%", "80.20 ± 0.07%", "72.45%", "71.70", "0.62%", "2.45%", "18.64s"] },
      ],
      note: "v1.1 Gate A Suite B (27 T4 runs, seeds 42/43/44, frozen 45k/5k split + 10k test, indexing & EMA inside 270s). A1 Macro Full finishes #1 on Val, 10k Test, Tail, and AUC (20.2x noise cut), while 55% A5 sprints +6.90 pts at 30s before hitting a ~150s token ceiling.",
    },
    gate_a_cifar: {
      columns: ["Method (120s CompactPatchViT, 3 Seeds)", "Stress Val", "Stress Tail", "Stress Test", "AUC", "Stress TTT", "Clean Val", "Clean Test"],
      rows: [
        { method: "A0 Uniform Full", vals: ["27.41 ± 0.40%", "9.87 ± 0.80%", "28.83 ± 0.56%", "19.06", "120.0s (ref)", "36.18 ± 0.82%", "37.39%"] },
        { method: "B1 InfoBatch (ICLR '24)", vals: ["27.37 ± 0.53%", "10.11 ± 0.53%", "28.42 ± 0.41%", "18.96", "censored", "35.68 ± 0.57%", "37.10%"] },
        { method: "B2 FaithfulSemDeDup", vals: ["28.81 ± 0.45%", "11.79 ± 0.51%", "30.04 ± 0.51%", "20.57", "95.1s", "36.20 ± 0.13%", "37.46%"] },
        { method: "A2 Uniform + PatchDrop", vals: ["29.48 ± 0.46%", "12.43 ± 0.48%", "30.27 ± 0.08%", "21.19", "87.6s", "39.11 ± 0.69%", "40.14%"] },
        { method: "A5 Macro + PatchDrop — #1", ours: true, vals: ["30.37 ± 0.61%", "14.45 ± 0.49%", "31.33 ± 0.45%", "22.66", "69.9s (1.72x)", "37.93 ± 0.69%", "38.99%"] },
        { method: "A7 Full V1 Learned Micro", vals: ["29.82 ± 0.27%", "12.99 ± 0.21%", "30.82 ± 0.27%", "22.23", "76.0s", "37.71 ± 0.62%", "38.79%"] },
      ],
      note: "v1.1 Gate A Suite A (54 T4 runs, seeds 42/43/44, 120s synchronized CUDA-event budget). A5 beats every baseline on Stress (1.72x faster TTT, +4.58 pts Tail) and improves Clean (+1.75 Val / +1.60 Test); V1's learned micro scorer loses to random PatchDropout and is retired.",
    },
    vfm: {
      columns: ["Method", "40s Top-1", "80s Top-1", "120s Top-1", "Tail Acc", "Worst-10%", "Steps", "Noise %", "Dup %", "Overhead"],
      rows: [
        { method: "Uniform Random", vals: ["65.20%", "73.15%", "76.70%", "67.00%", "50.0%", "385", "16.3%", "19.4%", "0.00%"] },
        { method: "InfoBatch (ICLR '24)", vals: ["65.20%", "73.40%", "76.70%", "67.00%", "50.0%", "386", "16.3%", "19.4%", "0.00%"] },
        { method: "Static SemDeDup", vals: ["69.00%", "73.60%", "76.65%", "67.20%", "49.5%", "384", "15.8%", "16.9%", "0.00%"] },
        { method: "TwinSieve-Full (Ours)", ours: true, vals: ["70.00%", "76.40%", "78.80% (+2.1)", "71.20% (+4.2)", "55.0% (+5.0)", "600 (+56%)", "0.91% (18x)", "2.4% (8.1x)", "4.17%"] },
      ],
      note: "Suite 1: ImageNet-pretrained 86M ViT-B/16 (224x224, 196 tokens, FP16 AMP, 120s T4 budget, seed=42) on CIFAR-100 upscaled to 224x224 with 10x long-tail skew, 16.3% random-pixel noise, and 19.4% near-duplicates. Matches 120s baselines in 80.1s (~1.5x faster).",
    },
    stress: {
      columns: ["Method", "Val Top-1", "Tail Acc", "Steps (90s)", "Noise %", "Dup %", "Setup", "Overhead"],
      rows: [
        { method: "Uniform Random", vals: ["26.95%", "9.44%", "3,120", "16.1%", "19.4%", "0.00s", "0.00%"] },
        { method: "Raw-Loss Mining", vals: ["20.77%", "10.44%", "2,945", "49.6%", "2.8%", "0.00s", "0.00%"], badCol: 3 },
        { method: "InfoBatch (ICLR '24)", vals: ["27.24%", "9.20%", "3,029", "21.2%", "13.5%", "0.00s", "0.00%"], badCol: 3 },
        { method: "Static SemDeDup", vals: ["27.08%", "11.56%", "3,023", "16.1%", "17.1%", "0.17s", "0.00%"] },
        { method: "TwinSieve-Macro (Tier 1)", vals: ["29.13%", "13.00%", "2,812", "0.73% (22x)", "2.2% (8.7x)", "0.35s", "5.44%"], goodCols: [3, 4] },
        { method: "TwinSieve-Full (Tier 1+2)", ours: true, vals: ["30.87% (+3.9)", "13.76% (+4.3)", "4,005 (+28%)", "0.50% (32x)", "2.2% (8.9x)", "0.34s", "17.48%"] },
      ],
      note: "Suite 2: From-scratch 4-layer Patch-ViT on Real CIFAR-100 Stress (M=30,425, 16.1% noise, 19.4% dups, 10x LT, 90s T4, seed=42). Surpasses 90s of every baseline in ~51s (~1.8x faster).",
    },
    clean: {
      columns: ["Method", "Val Top-1", "Tail Acc", "Steps (90s)", "Noise %", "Dup %", "Delta vs Uniform"],
      rows: [
        { method: "Uniform Random", vals: ["35.92%", "38.60%", "3,013", "0.0%", "0.0%", "0.00 pts"] },
        { method: "Raw-Loss Mining", vals: ["24.19%", "24.16%", "2,878", "0.0%", "0.0%", "-11.73 pts"], badCol: 5 },
        { method: "InfoBatch (ICLR '24)", vals: ["35.30%", "36.80%", "3,033", "0.0%", "0.0%", "-0.62 pts"] },
        { method: "Static SemDeDup", vals: ["33.99%", "35.48%", "3,021", "0.0%", "0.0%", "-1.93 pts"] },
        { method: "TwinSieve-Macro (Tier 1)", vals: ["34.54%", "35.80%", "2,791", "0.0%", "0.0%", "-1.38 pts"] },
        { method: "TwinSieve-Full (Tier 1+2)", ours: true, vals: ["37.09% (#1)", "38.44%", "3,955 (+31%)", "0.0%", "0.0%", "+1.17 pts"] },
      ],
      note: "Suite 3: 100% Clean Balanced CIFAR-100 (M=50,000, 0% noise, 0% duplicates, 90s T4, seed=42). InfoBatch and Static SemDeDup dip below Uniform while TwinSieve-Full finishes #1 overall (+1.17 pts).",
    },
  };

  // ==================== CODE SNIPPETS ====================
  const CODE_SNIPPETS = {
    python_client: `from adaptive_selector import TwinSieveClient

client = TwinSieveClient(
    base_url="http://127.0.0.1:8080",
    api_key="ts_live_your_key",  # set TWINSIEVE_API_KEY on server
)

# 1. Create a Tier-1 Macro Manifold session from base descriptors [M, D]
session = client.create_session(
    name="vit-b16-domain-adapt",
    base_descriptors=base_descriptors,
    num_clusters=24,
    epsilon_floor=0.08,
    keep_ratio=0.55,
)
sid = session["session_id"]

# 2. Pre-I/O training loop (sample -> load -> forward -> observe)
for step in range(600):
    batch = client.sample_batch(sid, batch_size=64)
    images, labels = load_from_storage(batch["batch_ids"])
    losses, ema_losses = train_step(model, ema_model, images, labels)
    client.observe(sid, batch["batch_ids"], losses=losses, ema_losses=ema_losses)

# 3. Export automated cluster-level Data Waste Audit (zero extra labels)
audit = client.get_audit_report(sid)
print(audit["flagged_unlearnable_noise_pct"], audit["detected_near_duplicate_pct"])

# 4. Score active ViT patches for any single image directly via REST
patches = client.select_image_patches("web/samples/dolphin.png", keep_ratio=0.55)
print(patches["kept_patches"], patches["attention_flops_speedup"])`,

    curl: `# 1. Health probe
curl -s http://127.0.0.1:8080/v1/health | jq

# 2. Create a live Tier-1 Macro session
SESSION_ID=$(curl -s -X POST http://127.0.0.1:8080/v1/sessions \\
  -H "Authorization: Bearer ts_live_your_key" \\
  -H "Content-Type: application/json" \\
  -d '{"name":"fleet-vision","preset":"vision_stress","noise_fraction":0.18,"dup_fraction":0.22}' \\
  | jq -r '.session_id')

# 3. Sample next mini-batch BEFORE disk/S3 decoding
curl -s -X POST "http://127.0.0.1:8080/v1/sessions/\${SESSION_ID}/sample" \\
  -H "Authorization: Bearer ts_live_your_key" \\
  -H "Content-Type: application/json" \\
  -d '{"batch_size": 64}' | jq

# 4. Run live Tier-2 Scaffolded Patch Budgeting on any image file
curl -s -X POST http://127.0.0.1:8080/v1/micro/select-image \\
  -H "Authorization: Bearer ts_live_your_key" \\
  -F "file=@web/samples/dolphin.png" \\
  -F "keep_ratio=0.55" -F "scaffold_ratio=0.25" | jq '{kept_patches, attention_flops_speedup, latency_ms}'`,

    pytorch_local: `from torch.utils.data import DataLoader
from adaptive_selector import (
    EmbeddingIndex, EngineConfig, MacroSelectorConfig,
    MicroSelectorConfig, RecursiveSelectionEngine,
    StepTelemetry, Vision2DPatchAdapter,
)

# Zero network latency: drop-in local PyTorch integration
index = EmbeddingIndex(base_descriptors, initial_clusters=24)
adapter = Vision2DPatchAdapter(patch_size=16)
engine = RecursiveSelectionEngine(
    index=index,
    adapter=adapter,
    config=EngineConfig(
        macro=MacroSelectorConfig(epsilon_explore=0.08),
        micro=MicroSelectorConfig(keep_ratio=0.55, scaffold_ratio=0.25),
    ),
)

sampler = engine.make_batch_sampler(batch_size=64, num_steps=600)
for batch_ids, images, labels in DataLoader(dataset, batch_sampler=sampler):
    micro = engine.select_micro_tokens(images, step_progress=progress)
    logits, feats, _ = vit_backbone(images, keep_indices=micro.keep_indices)
    losses = criterion(logits, labels)
    losses.mean().backward(); optimizer.step()
    engine.observe(batch_ids, StepTelemetry(sample_losses=losses.detach(), embeddings=feats.detach()), micro)

audit = engine.export_audit_report()`,

    deploy: `# 1. Install with API extras and run locally (Website + Live REST API)
pip install -e ".[api]"
export TWINSIEVE_API_KEY="ts_live_change_me"   # optional; omit for open dev mode
uvicorn adaptive_selector.api.server:app --host 0.0.0.0 --port 8080 --reload

# Visit:
#   http://127.0.0.1:8080/          -> Home & Live Patch Sieve Studio
#   http://127.0.0.1:8080/research  -> Research Paper & Figures
#   http://127.0.0.1:8080/api       -> Open-Source API & Live Macro Console
#   http://127.0.0.1:8080/api/docs  -> Interactive OpenAPI / Swagger UI
# Docs: https://twinsieve.readthedocs.io/en/latest/

# 2. Optional Docker container for self-hosting
docker build -t twinsieve-api .
docker run -p 8000:8000 -e TWINSIEVE_API_KEY="ts_live_secret" twinsieve-api`,
  };

  const BIBTEX = `@misc{giji2026twinsieve,
  title     = {TwinSieve: Teacher-Free Two-Tier Data Selection for Compute-Efficient Vision Training},
  author    = {Giji, Nikhil Francis},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25288985},
  url       = {https://doi.org/10.5281/zenodo.25288985}
}`;

  const LLM_SUMMARY = `# TwinSieve — Teacher-Free Two-Tier Data Selection for Compute-Efficient Vision Training
Repo: https://github.com/nikhilgiji/TwinSieve
Author: Nikhil Giji (December 2026)

Architecture:
- Tier 1 (Macro Manifold Sieve, pre-I/O): Global hypersphere standardization, exact unique cluster sizes |c|_unique = sum(1/k_dup(i)), O(1) weighted Gumbel queues, amortized MLP geometry projector, Asymmetric Discounted Non-Stationary Mirror Descent with self-EMA reducible velocity and uncentered cosine-Gram effective rank.
- Tier 2 (Micro Scaffolded Patch Sieve, in-batch): 7 gradient-free Sobel/texture descriptors (<0.1ms), 25% stratified spatial scaffold + 75% Gumbel-Top-K foreground surprise patches -> O(L * kappa^2 * N^2 * d) ViT attention FLOPs speedup (3.3x at kappa=0.55).
- Automated Data Waste Audit: engine.export_audit_report() / GET /v1/sessions/{id}/audit.

Verified NVIDIA Tesla T4 GPU Benchmarks (v1.1 81-run 3-seed synchronized audit + preserved v1.0 pilots):
- 270s 224x224 86M ViT-B/16 (27 runs, 3 seeds): A1 Macro Full finishes #1 (81.15% Val / 80.87% 10k Test / 73.71% Test Tail / 71.88 AUC, 20.2x noise cut vs noise amplification by InfoBatch 19.9% & FaithfulSemDeDup 20.0%); 55%-token A5 sprints +6.90 pts at 30s before a ~150s sparse-to-dense crossover.
- 120s From-Scratch CIFAR-100 (54 runs, 3 seeds): A5 Macro + PatchDropout wins every Stress metric (30.37% Val / 31.33% Test / 14.45% Tail / 69.9s TTT = 1.72x faster) and improves Clean (+1.75 Val / +1.60 Test); V1's learned Sobel+MLP scorer loses to PatchDropout (-0.55 to -0.71 pts) and is retired.
- Shipped SDK Optimizations (28/28 tests): Vectorized Tier-1 observe() (3.16x-4.39x faster) and SharedStemEMAWrapper (66.44% fewer ViT-B/16 EMA parameters at 3.66e-6 max logit diff).

REST API (/v1): POST /v1/sessions, /sample, /observe, /simulate, GET /audit, POST /v1/micro/select-image, GET /v1/benchmarks, GET /v1/health.`;

  // ==================== UTILITIES ====================
  function showToast(msg) {
    const t = document.getElementById("toast");
    if (!t) return;
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(t._timer);
    t._timer = setTimeout(() => t.classList.remove("show"), 2200);
  }

  function copyText(text, label) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(() => showToast(label || "Copied to clipboard"));
    } else {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      showToast(label || "Copied to clipboard");
    }
  }

  // ==================== LIVE API HEALTH CHECK ====================
  async function checkApiHealth() {
    const pill = document.getElementById("api-status-pill");
    const txt = document.getElementById("api-status-text");
    if (!pill || !txt) return;

    if (STATE.apiBase) {
      try {
        const resp = await fetch(`${STATE.apiBase}/v1/health`, { method: "GET" });
        if (resp.ok) {
          const data = await resp.json();
          if (data && data.service === "twinsieve-api") {
            STATE.apiLive = true;
            pill.classList.add("live");
            txt.textContent = `Live API (${data.device.toUpperCase()})`;
            return;
          }
        }
      } catch (_) {
        // Static hosting fallback
      }
    }

    STATE.apiLive = false;
    txt.textContent = "Browser Demo";
    document.querySelectorAll(".swagger-link").forEach((a) => {
      a.setAttribute("href", "api.html#api-portal");
      a.removeAttribute("target");
      a.title = "Start uvicorn locally to open live OpenAPI Swagger UI at /api/docs";
    });
  }

  // ==================== RESEARCH PAGE FILTERS & COPY ====================
  function initResearchPage() {
    document.getElementById("copy-bibtex-btn")?.addEventListener("click", () => copyText(BIBTEX, "BibTeX copied"));
    document.getElementById("copy-llm-summary-btn")?.addEventListener("click", () => copyText(LLM_SUMMARY, "LLM summary copied"));
    document.getElementById("copy-agent-prompt-btn")?.addEventListener("click", () => copyText(LLM_SUMMARY, "API context copied for Claude / Cursor"));

    const filterBtns = document.querySelectorAll("#research-filters .chip");
    const cards = document.querySelectorAll("#research-list .article-card");
    if (filterBtns.length && cards.length) {
      filterBtns.forEach((btn) => {
        btn.addEventListener("click", () => {
          filterBtns.forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          const cat = btn.dataset.filter;
          cards.forEach((c) => {
            c.style.display = cat === "all" || c.dataset.category === cat ? "flex" : "none";
          });
        });
      });
    }
  }

  // ==================== MAGMA COLORMAP + TIER-2 MICRO PATCH STUDIO ====================
  function magmaColor(t) {
    const v = Math.max(0, Math.min(1, t));
    const stops = [
      [0.0, [14, 12, 34]],
      [0.25, [80, 24, 114]],
      [0.55, [182, 54, 121]],
      [0.8, [246, 136, 62]],
      [1.0, [252, 250, 191]],
    ];
    for (let i = 0; i < stops.length - 1; i++) {
      const [t0, c0] = stops[i];
      const [t1, c1] = stops[i + 1];
      if (v >= t0 && v <= t1) {
        const f = (v - t0) / (t1 - t0);
        return [
          Math.round(c0[0] + f * (c1[0] - c0[0])),
          Math.round(c0[1] + f * (c1[1] - c0[1])),
          Math.round(c0[2] + f * (c1[2] - c0[2])),
        ];
      }
    }
    return [252, 250, 191];
  }

  function computeMicroBrowserFallback(ctxInput, keepRatio, scaffoldRatio, patchSize) {
    const t0 = performance.now();
    const size = 224;
    const gh = Math.floor(size / patchSize);
    const gw = Math.floor(size / patchSize);
    const nPatches = gh * gw;

    const imgData = ctxInput.getImageData(0, 0, size, size).data;
    const lum = new Float32Array(size * size);
    for (let i = 0; i < size * size; i++) {
      lum[i] = (imgData[i * 4] + imgData[i * 4 + 1] + imgData[i * 4 + 2]) / (3 * 255);
    }

    const edge = new Float32Array(size * size);
    for (let y = 1; y < size - 1; y++) {
      for (let x = 1; x < size - 1; x++) {
        const idx = y * size + x;
        const gx =
          -lum[idx - size - 1] + lum[idx - size + 1]
          - 2 * lum[idx - 1] + 2 * lum[idx + 1]
          - lum[idx + size - 1] + lum[idx + size + 1];
        const gy =
          -lum[idx - size - 1] - 2 * lum[idx - size] - lum[idx - size + 1]
          + lum[idx + size - 1] + 2 * lum[idx + size] + lum[idx + size + 1];
        edge[idx] = Math.sqrt(gx * gx + gy * gy + 1e-8);
      }
    }

    const rawScores = new Float32Array(nPatches);
    for (let pr = 0; pr < gh; pr++) {
      for (let pc = 0; pc < gw; pc++) {
        let sumL = 0, sumL2 = 0, sumE = 0;
        const cnt = patchSize * patchSize;
        for (let dy = 0; dy < patchSize; dy++) {
          const rowOff = (pr * patchSize + dy) * size + pc * patchSize;
          for (let dx = 0; dx < patchSize; dx++) {
            const l = lum[rowOff + dx];
            sumL += l;
            sumL2 += l * l;
            sumE += edge[rowOff + dx];
          }
        }
        const meanL = sumL / cnt;
        const stdL = Math.sqrt(Math.max(0, sumL2 / cnt - meanL * meanL));
        rawScores[pr * gw + pc] = 0.5 * (stdL + sumE / cnt);
      }
    }

    let sMin = Infinity, sMax = -Infinity;
    for (let i = 0; i < nPatches; i++) {
      if (rawScores[i] < sMin) sMin = rawScores[i];
      if (rawScores[i] > sMax) sMax = rawScores[i];
    }

    const kKeep = Math.max(1, Math.min(nPatches, Math.round(nPatches * keepRatio)));
    const kScaf = Math.max(1, Math.min(kKeep, Math.round(kKeep * scaffoldRatio)));

    const scaffoldSet = new Set();
    const stride = nPatches / kScaf;
    for (let s = 0; s < kScaf; s++) {
      scaffoldSet.add(Math.min(nPatches - 1, Math.floor((s + 0.5) * stride)));
    }

    const candidates = [];
    for (let i = 0; i < nPatches; i++) {
      if (!scaffoldSet.has(i)) candidates.push({ i, score: rawScores[i] });
    }
    candidates.sort((a, b) => b.score - a.score);

    const keepSet = new Set(scaffoldSet);
    const kAdapt = kKeep - scaffoldSet.size;
    for (let i = 0; i < Math.min(kAdapt, candidates.length); i++) {
      keepSet.add(candidates[i].i);
    }

    const keep_mask = [], scaffold_mask = [], energy_grid = [];
    for (let r = 0; r < gh; r++) {
      const km = [], sm = [], eg = [];
      for (let c = 0; c < gw; c++) {
        const idx = r * gw + c;
        km.push(keepSet.has(idx));
        sm.push(scaffoldSet.has(idx));
        eg.push((rawScores[idx] - sMin) / Math.max(sMax - sMin, 1e-6));
      }
      keep_mask.push(km);
      scaffold_mask.push(sm);
      energy_grid.push(eg);
    }

    const kept = keepSet.size;
    const scaf = scaffoldSet.size;
    const effK = kept / nPatches;
    return {
      grid_h: gh,
      grid_w: gw,
      patch_size: patchSize,
      total_patches: nPatches,
      kept_patches: kept,
      scaffold_patches: scaf,
      surprise_patches: kept - scaf,
      dropped_patches: nPatches - kept,
      attention_flops_speedup: +(1 / Math.max(effK * effK, 1e-4)).toFixed(2),
      latency_ms: +(performance.now() - t0).toFixed(2),
      keep_mask,
      scaffold_mask,
      energy_grid,
      engineLabel: "Browser Sobel",
    };
  }

  function renderMicroCanvases(imgEl, result) {
    const size = 224;
    const p = result.patch_size;
    const gh = result.grid_h;
    const gw = result.grid_w;

    const cIn = document.getElementById("canvas-input");
    const cEn = document.getElementById("canvas-energy");
    const cMk = document.getElementById("canvas-mask");
    if (!cIn || !cEn || !cMk) return;

    const ctxIn = cIn.getContext("2d");
    const ctxEn = cEn.getContext("2d");
    const ctxMk = cMk.getContext("2d");

    ctxIn.clearRect(0, 0, size, size);
    ctxIn.drawImage(imgEl, 0, 0, size, size);
    ctxIn.strokeStyle = "rgba(255,255,255,0.34)";
    ctxIn.lineWidth = 0.75;
    for (let g = p; g < size; g += p) {
      ctxIn.beginPath(); ctxIn.moveTo(g, 0); ctxIn.lineTo(g, size); ctxIn.stroke();
      ctxIn.beginPath(); ctxIn.moveTo(0, g); ctxIn.lineTo(size, g); ctxIn.stroke();
    }

    ctxEn.clearRect(0, 0, size, size);
    ctxEn.drawImage(imgEl, 0, 0, size, size);
    for (let r = 0; r < gh; r++) {
      for (let c = 0; c < gw; c++) {
        const [R, G, B] = magmaColor(result.energy_grid[r][c]);
        ctxEn.fillStyle = `rgba(${R},${G},${B},0.78)`;
        ctxEn.fillRect(c * p, r * p, p, p);
      }
    }

    ctxMk.clearRect(0, 0, size, size);
    ctxMk.drawImage(imgEl, 0, 0, size, size);
    for (let r = 0; r < gh; r++) {
      for (let c = 0; c < gw; c++) {
        const x0 = c * p, y0 = r * p;
        const kept = result.keep_mask[r][c];
        const scaf = result.scaffold_mask[r][c];
        if (!kept) {
          ctxMk.fillStyle = "rgba(24, 29, 27, 0.84)";
          ctxMk.fillRect(x0, y0, p, p);
        } else if (scaf) {
          ctxMk.strokeStyle = "#9bdafe";
          ctxMk.lineWidth = 1.9;
          ctxMk.strokeRect(x0 + 1, y0 + 1, p - 2, p - 2);
        } else {
          ctxMk.strokeStyle = "#e3f862";
          ctxMk.lineWidth = 1.5;
          ctxMk.strokeRect(x0 + 1, y0 + 1, p - 2, p - 2);
        }
      }
    }

    document.getElementById("tel-kept").textContent = `${result.kept_patches} / ${result.total_patches}`;
    document.getElementById("tel-split").textContent = `${result.scaffold_patches} / ${result.surprise_patches}`;
    document.getElementById("tel-dropped").textContent = `${(100 * result.dropped_patches / result.total_patches).toFixed(1)}%`;
    document.getElementById("tel-flops").textContent = `${result.attention_flops_speedup}x`;
    document.getElementById("tel-engine").textContent = `${result.engineLabel} · ${result.latency_ms}ms`;
  }

  async function runMicroSieve() {
    if (!STATE.currentImageEl) return;
    const sKappa = document.getElementById("slider-kappa");
    if (!sKappa) return;

    const keepRatio = parseFloat(sKappa.value);
    const scaffoldRatio = parseFloat(document.getElementById("slider-scaffold").value);
    const patchSize = parseInt(document.getElementById("select-patch-size").value, 10);

    document.getElementById("val-kappa").textContent = `${keepRatio.toFixed(2)} (${Math.round((1 - keepRatio) * 100)}% dropped)`;
    document.getElementById("val-scaffold").textContent = `${scaffoldRatio.toFixed(2)} (${Math.round(scaffoldRatio * 100)}% of active)`;

    const scratch = document.createElement("canvas");
    scratch.width = 224;
    scratch.height = 224;
    const sCtx = scratch.getContext("2d");
    sCtx.drawImage(STATE.currentImageEl, 0, 0, 224, 224);

    if (STATE.apiLive) {
      try {
        const dataUrl = scratch.toDataURL("image/png");
        const resp = await fetch(`${STATE.apiBase}/v1/micro/select-base64`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            image_base64: dataUrl,
            keep_ratio: keepRatio,
            scaffold_ratio: scaffoldRatio,
            patch_size: patchSize,
            target_size: 224,
            seed: 42,
          }),
        });
        if (resp.ok) {
          const data = await resp.json();
          data.engineLabel = "PyTorch API";
          renderMicroCanvases(STATE.currentImageEl, data);
          return;
        }
      } catch (_) {
        // Fallback smoothly
      }
    }

    const res = computeMicroBrowserFallback(sCtx, keepRatio, scaffoldRatio, patchSize);
    renderMicroCanvases(STATE.currentImageEl, res);
  }

  function loadSampleImage(src) {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      STATE.currentImageEl = img;
      runMicroSieve();
    };
    img.src = src;
  }

  function initMicroStudio() {
    if (!document.getElementById("canvas-input")) return;

    document.querySelectorAll("#sample-pills .sample-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#sample-pills .sample-pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        STATE.currentSamplePath = btn.dataset.sample;
        document.getElementById("upload-filename").textContent = `Sample: ${btn.dataset.label} (or upload PNG / JPG)`;
        loadSampleImage(btn.dataset.sample);
      });
    });

    const uploadInput = document.getElementById("image-upload-input");
    uploadInput?.addEventListener("change", (ev) => {
      const file = ev.target.files && ev.target.files[0];
      if (!file) return;
      document.querySelectorAll("#sample-pills .sample-pill").forEach((b) => b.classList.remove("active"));
      document.getElementById("upload-filename").textContent = `Uploaded: ${file.name}`;
      const reader = new FileReader();
      reader.onload = () => {
        const img = new Image();
        img.onload = () => {
          STATE.currentImageEl = img;
          runMicroSieve();
        };
        img.src = reader.result;
      };
      reader.readAsDataURL(file);
    });

    ["slider-kappa", "slider-scaffold", "select-patch-size"].forEach((id) => {
      document.getElementById(id)?.addEventListener("input", runMicroSieve);
    });

    loadSampleImage(STATE.currentSamplePath);
  }

  // ==================== TIER-1 MACRO CONSOLE (API PAGE) ====================
  function renderMacroChart(trajectory) {
    const svg = document.getElementById("macro-svg");
    if (!svg) return;
    if (!trajectory || trajectory.length === 0) {
      svg.innerHTML = `<text x="300" y="122" text-anchor="middle" fill="#676968" font-family="JetBrains Mono, monospace" font-size="11.5">Click "1. Create Session" and "2. Run +15 Steps" to stream Mirror Descent telemetry…</text>`;
      return;
    }

    const padL = 42, padR = 16, padT = 16, padB = 26;
    const W = 600 - padL - padR;
    const H = 240 - padT - padB;
    const maxStep = Math.max(15, trajectory[trajectory.length - 1].step);

    const xOf = (s) => padL + (s / maxStep) * W;
    const yOf = (pct) => padT + H - (Math.max(0, Math.min(100, pct)) / 100) * H;

    let grid = "";
    [0, 25, 50, 75, 100].forEach((v) => {
      const y = yOf(v);
      grid += `<line x1="${padL}" y1="${y}" x2="${padL + W}" y2="${y}" stroke="#e3e5e3" stroke-dasharray="3 3" />`;
      grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#676968" font-family="JetBrains Mono, monospace" font-size="10">${v}%</text>`;
    });

    const pathOf = (key) =>
      trajectory.map((pt, i) => `${i === 0 ? "M" : "L"}${xOf(pt.step).toFixed(1)},${yOf(pt[key]).toFixed(1)}`).join(" ");

    const last = trajectory[trajectory.length - 1];
    svg.innerHTML = `
      ${grid}
      <path d="${pathOf("clean_signal_pct")}" fill="none" stroke="#2a5d4b" stroke-width="2.4" />
      <path d="${pathOf("noise_sampled_pct")}" fill="none" stroke="#c2410c" stroke-width="2.2" />
      <path d="${pathOf("dup_sampled_pct")}" fill="none" stroke="#3886b8" stroke-width="2.0" stroke-dasharray="5 3" />
      <circle cx="${xOf(last.step)}" cy="${yOf(last.clean_signal_pct)}" r="3.8" fill="#2a5d4b" />
      <circle cx="${xOf(last.step)}" cy="${yOf(last.noise_sampled_pct)}" r="3.5" fill="#c2410c" />
      <circle cx="${xOf(last.step)}" cy="${yOf(last.dup_sampled_pct)}" r="3.5" fill="#3886b8" />
      <text x="${padL}" y="232" fill="#676968" font-family="JetBrains Mono, monospace" font-size="10">Step 1</text>
      <text x="${padL + W}" y="232" text-anchor="end" fill="#676968" font-family="JetBrains Mono, monospace" font-size="10">Step ${last.step}</text>
    `;
  }

  function initMacroConsole() {
    const btnCreate = document.getElementById("btn-create-session");
    if (!btnCreate) return;

    const sNoise = document.getElementById("slider-noise-frac");
    const sDup = document.getElementById("slider-dup-frac");
    const sEps = document.getElementById("slider-eps-floor");
    const btnStep = document.getElementById("btn-step-session");
    const btnReset = document.getElementById("btn-reset-session");
    const metaEl = document.getElementById("macro-session-meta");
    const auditEl = document.getElementById("audit-json-viewer");

    const syncLabels = () => {
      document.getElementById("val-noise-frac").textContent = `${sNoise.value}%`;
      document.getElementById("val-dup-frac").textContent = `${sDup.value}%`;
      document.getElementById("val-eps-floor").textContent = parseFloat(sEps.value).toFixed(2);
    };
    [sNoise, sDup, sEps].forEach((el) => el.addEventListener("input", syncLabels));
    syncLabels();
    renderMacroChart([]);

    btnCreate.addEventListener("click", async () => {
      const noiseFrac = parseFloat(sNoise.value) / 100;
      const dupFrac = parseFloat(sDup.value) / 100;
      const epsFloor = parseFloat(sEps.value);

      if (STATE.apiLive) {
        try {
          btnCreate.disabled = true;
          const resp = await fetch(`${STATE.apiBase}/v1/sessions`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              name: "api-playground",
              preset: "vision_stress",
              num_samples: 2400,
              descriptor_dim: 32,
              noise_fraction: noiseFrac,
              dup_fraction: dupFrac,
              num_clusters: 16,
              epsilon_floor: epsFloor,
              seed: 42,
            }),
          });
          if (resp.ok) {
            const data = await resp.json();
            STATE.macroSessionId = data.session_id;
            STATE.macroSimState = null;
            btnStep.disabled = false;
            btnCreate.disabled = false;
            metaEl.textContent = `LIVE PyTorch Session: ${data.session_id} · ${data.num_samples} samples · ${data.active_clusters} clusters · ${data.index_setup_ms}ms`;
            auditEl.textContent = JSON.stringify(data, null, 2);
            renderMacroChart([]);
            showToast(`Created session ${data.session_id}`);
            return;
          }
        } catch (_) {
          btnCreate.disabled = false;
        }
      }

      STATE.macroSessionId = `ts_local_${Math.random().toString(16).slice(2, 10)}`;
      STATE.macroSimState = { step: 0, noiseFrac, dupFrac, epsFloor, trajectory: [] };
      btnStep.disabled = false;
      metaEl.textContent = `Browser Session: ${STATE.macroSessionId} · 2,400 samples · 16 clusters (run uvicorn for live PyTorch backend)`;
      auditEl.textContent = JSON.stringify({ session_id: STATE.macroSessionId, mode: "browser_simulation", status: "ready" }, null, 2);
      renderMacroChart([]);
    });

    btnStep.addEventListener("click", async () => {
      if (!STATE.macroSessionId) return;
      if (STATE.apiLive && !STATE.macroSimState) {
        btnStep.disabled = true;
        try {
          const resp = await fetch(`${STATE.apiBase}/v1/sessions/${STATE.macroSessionId}/simulate`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ num_steps: 15, batch_size: 64 }),
          });
          if (resp.ok) {
            const data = await resp.json();
            renderMacroChart(data.trajectory);
            auditEl.textContent = JSON.stringify(data.audit, null, 2);
            const last = data.trajectory[data.trajectory.length - 1];
            metaEl.textContent = `LIVE PyTorch Session: ${STATE.macroSessionId} · Step ${data.total_steps} · Noise ${data.baseline_noise_pct}% -> ${last.noise_sampled_pct}% · Dup ${data.baseline_dup_pct}% -> ${last.dup_sampled_pct}%`;
            btnStep.disabled = false;
            return;
          }
        } catch (_) {
          btnStep.disabled = false;
        }
      }

      const st = STATE.macroSimState;
      for (let i = 0; i < 15; i++) {
        st.step += 1;
        const s = st.step;
        const floorNoise = st.noiseFrac * 100 * (st.epsFloor * 0.45);
        const floorDup = st.dupFrac * 100 * 0.11;
        const noisePct = +(floorNoise + (st.noiseFrac * 100 - floorNoise) * Math.exp(-0.11 * s)).toFixed(2);
        const dupPct = +(floorDup + (st.dupFrac * 100 - floorDup) * Math.exp(-0.22 * s)).toFixed(2);
        const cleanPct = +(Math.max(0, 100 - noisePct - dupPct)).toFixed(2);
        st.trajectory.push({ step: s, noise_sampled_pct: noisePct, dup_sampled_pct: dupPct, clean_signal_pct: cleanPct });
      }
      renderMacroChart(st.trajectory);
      const last = st.trajectory[st.trajectory.length - 1];
      auditEl.textContent = JSON.stringify({
        session_id: STATE.macroSessionId,
        mode: "browser_simulation",
        total_samples_indexed: 2400,
        active_clusters: 16,
        steps_observed: st.step,
        detected_near_duplicate_pct: +(st.dupFrac * 100).toFixed(1),
        flagged_unlearnable_noise_pct: +(st.noiseFrac * 100).toFixed(1),
        latest_batch_noise_pct: last.noise_sampled_pct,
        latest_batch_dup_pct: last.dup_sampled_pct,
        latest_batch_clean_signal_pct: last.clean_signal_pct,
      }, null, 2);
      metaEl.textContent = `Browser Session: ${STATE.macroSessionId} · Step ${st.step} · Noise ${(st.noiseFrac * 100).toFixed(0)}% -> ${last.noise_sampled_pct}% · Dup ${(st.dupFrac * 100).toFixed(0)}% -> ${last.dup_sampled_pct}%`;
    });

    btnReset.addEventListener("click", () => {
      STATE.macroSessionId = null;
      STATE.macroSimState = null;
      btnStep.disabled = true;
      metaEl.textContent = 'No active session yet. Click "1. Create Session" to start.';
      auditEl.textContent = '{\n  "status": "Create a session and run steps to inspect live Data Waste Audit JSON."\n}';
      renderMacroChart([]);
    });

    document.getElementById("copy-audit-btn")?.addEventListener("click", () => copyText(auditEl.textContent, "Audit JSON copied"));
  }

  // ==================== BENCHMARKS TABLE ====================
  function renderBenchmarkTable(suiteKey) {
    const tbl = document.getElementById("benchmark-table");
    if (!tbl) return;
    const suite = BENCHMARK_SUITES[suiteKey];
    const headHtml = `<thead><tr>${suite.columns.map((c) => `<th>${c}</th>`).join("")}</tr></thead>`;
    const bodyHtml = suite.rows
      .map((r) => {
        const cls = r.ours ? ' class="row-ours"' : "";
        const tds = r.vals
          .map((v, idx) => {
            if (r.badCol === idx) return `<td class="bad">${v}</td>`;
            if (r.ours && (v.includes("x") || v.includes("+"))) return `<td class="good">${v}</td>`;
            if (r.goodCols && r.goodCols.includes(idx)) return `<td class="good">${v}</td>`;
            return `<td>${v}</td>`;
          })
          .join("");
        return `<tr${cls}><td>${r.method}</td>${tds}</tr>`;
      })
      .join("");
    tbl.innerHTML = `${headHtml}<tbody>${bodyHtml}</tbody>`;
    const foot = document.getElementById("benchmark-footnote");
    if (foot) foot.textContent = suite.note;
  }

  function initBenchmarks() {
    const tabs = document.querySelectorAll("#bench-tabs .chip");
    if (!tabs.length) return;
    tabs.forEach((btn) => {
      btn.addEventListener("click", () => {
        tabs.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        STATE.activeSuite = btn.dataset.suite;
        renderBenchmarkTable(STATE.activeSuite);
      });
    });
    renderBenchmarkTable("vfm");
  }

  // ==================== CODE TABS ====================
  function initCodeTabs() {
    const codePre = document.getElementById("code-snippet");
    if (!codePre) return;
    const renderCode = (key) => {
      STATE.activeCodeTab = key;
      codePre.textContent = CODE_SNIPPETS[key];
    };
    document.querySelectorAll("#code-tabs .code-tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#code-tabs .code-tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        renderCode(btn.dataset.code);
      });
    });
    document.getElementById("copy-code-btn")?.addEventListener("click", () => {
      copyText(CODE_SNIPPETS[STATE.activeCodeTab], "Code snippet copied");
    });
    renderCode("python_client");
  }

  // ==================== BOOT ====================
  document.addEventListener("DOMContentLoaded", async () => {
    initResearchPage();
    initBenchmarks();
    initCodeTabs();
    initMacroConsole();
    await checkApiHealth();
    initMicroStudio();
  });
})();
