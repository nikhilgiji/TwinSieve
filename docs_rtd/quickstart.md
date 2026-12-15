# Quickstart

TwinSieve supports two workflows:

1. **Direct PyTorch SDK** — Zero network overhead; attach `RecursiveSelectionEngine` directly to your `DataLoader`.
2. **Self-Hosted REST API + `TwinSieveClient`** — Run the FastAPI microservice locally or via Docker and drive curation over HTTP.

---

## Installation

Clone the repository and install with the optional extras you need:

=== "Core PyTorch SDK"

    ```bash
    git clone https://github.com/nikhilgiji/TwinSieve.git
    cd TwinSieve
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e .
    ```

=== "SDK + REST API Server"

    ```bash
    pip install -e ".[api]"
    ```

=== "Development & Tests"

    ```bash
    pip install -e ".[api,dev,docs]"
    pytest -v
    ```

!!! tip "Device Support"
    TwinSieve runs on NVIDIA CUDA GPUs, Apple Silicon MPS, and CPU (`device="auto"` in `EngineConfig`).

---

## 1. Drop-In PyTorch Training Loop

```python
import numpy as np
import torch
from torch.utils.data import DataLoader

from adaptive_selector import (
    EmbeddingIndex,
    EngineConfig,
    MacroSelectorConfig,
    MicroSelectorConfig,
    RecursiveSelectionEngine,
    StepTelemetry,
    Vision2DPatchAdapter,
)

# 1. Build a teacher-free descriptor index (shape: [M, D])
# Use Vision2DPatchAdapter.extract_base_image_descriptor(images) or existing features.
base_descriptors = np.random.randn(10_000, 118).astype(np.float32)
index = EmbeddingIndex(base_descriptors, initial_clusters=24, seed=42)

# 2. Initialize the coupled Tier-1 + Tier-2 engine
engine = RecursiveSelectionEngine(
    index=index,
    adapter=Vision2DPatchAdapter(patch_size=16),
    config=EngineConfig(
        macro=MacroSelectorConfig(epsilon_explore=0.08),
        micro=MicroSelectorConfig(keep_ratio=0.55, scaffold_ratio=0.25),
    ),
)

# 3. Sample mini-batches pre-I/O and observe telemetry each step
sampler = engine.make_batch_sampler(batch_size=64, num_steps=600)

for step, (batch_ids, images, labels) in enumerate(DataLoader(dataset, batch_sampler=sampler)):
    progress = step / 600.0
    micro = engine.select_micro_tokens(images, step_progress=progress)

    # Pass micro.keep_indices into your ViT patch drop / masked encoder
    logits, feats = vit_backbone(images, keep_indices=micro.keep_indices)
    losses = criterion(logits, labels)  # reduction="none"

    optimizer.zero_grad()
    losses.mean().backward()
    optimizer.step()

    engine.observe(
        batch_ids,
        StepTelemetry(
            sample_losses=losses.detach(),
            ema_sample_losses=ema_losses.detach(),  # optional self-EMA probe
            embeddings=feats.detach(),
            step_progress=progress,
        ),
        micro_result=micro,
    )

# 4. Export automated cluster-level Data Waste Audit
audit = engine.export_audit_report()
print(audit["flagged_unlearnable_noise_pct"], audit["detected_near_duplicate_pct"])
```

---

## 2. Start the Self-Hosted REST API Server

```bash
pip install -e ".[api]"
uvicorn adaptive_selector.api.server:app --host 127.0.0.1 --port 8080 --reload
```

Once running, the server exposes both the interactive portal and live API endpoints:

| URL | Description |
| :--- | :--- |
| `http://127.0.0.1:8080/` | Home & Live Tier-2 Patch Sieve Studio |
| `http://127.0.0.1:8080/research` | Research Paper Summary, Figures & BibTeX |
| `http://127.0.0.1:8080/api` | Open-Source API Playground & Macro Console |
| `http://127.0.0.1:8080/api/docs` | Interactive Swagger / OpenAPI UI |
| `http://127.0.0.1:8080/api/redoc` | ReDoc Schema Explorer |

### Call the API with `TwinSieveClient`

`TwinSieveClient` uses only the Python standard library (`urllib`), so you can call a remote TwinSieve server without installing PyTorch on the client machine:

```python
from adaptive_selector import TwinSieveClient

client = TwinSieveClient(base_url="http://127.0.0.1:8080")

# Create a Tier-1 session from a built-in synthetic vision stress stream
sess = client.create_session(
    name="vit-b16-quickstart",
    preset="vision_stress",
    num_samples=2400,
    noise_fraction=0.18,
    dup_fraction=0.22,
    num_clusters=16,
)
sid = sess["session_id"]

# Sample a batch pre-I/O, or run a live simulation of Mirror Descent steps
batch = client.sample_batch(sid, batch_size=64)
sim = client.simulate_steps(sid, num_steps=20, batch_size=64)
audit = client.get_audit_report(sid)
print(audit)

# Run Tier-2 Scaffolded Patch Selection on a single image
patches = client.select_image_patches("web/samples/dolphin.png", keep_ratio=0.55)
print("Kept patches:", patches["kept_patches"], "Attention speedup:", patches["attention_flops_speedup"])
```

---

## 3. Optional Docker Deployment

```bash
docker build -t twinsieve-api .
docker run -p 8000:8000 \
  -e TWINSIEVE_API_KEY="ts_live_secret_token" \
  twinsieve-api
```

Omit `TWINSIEVE_API_KEY` to run in open local development mode (`auth_mode: "dev"`).
