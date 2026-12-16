# Python SDK Overview

Everything exported at the top level of `adaptive_selector` is organized into four clean reference modules below.

## Top-Level Exports

```python
from adaptive_selector import (
    # REST API Client (zero external HTTP dependencies)
    TwinSieveClient,
    TwinSieveAPIError,
    # Core Selection Engine & Index
    RecursiveSelectionEngine,
    EmbeddingIndex,
    StepTelemetry,
    WallClockProfiler,
    MicroSelectionResult,
    resolve_device,
    # Configuration Dataclasses
    EngineConfig,
    MacroSelectorConfig,
    MicroSelectorConfig,
    # Modality Adapters & PyTorch Sampler
    Vision2DPatchAdapter,
    RecursiveBatchSampler,
)
```

---

## Reference Sections

| Module | Symbols Covered |
| :--- | :--- |
| **[REST Client](reference/client.md)** | `TwinSieveClient`, `TwinSieveAPIError` |
| **[Core Engine & Index](reference/engine.md)** | `RecursiveSelectionEngine`, `resolve_device`, `EmbeddingIndex`, `StepTelemetry`, `WallClockProfiler`, `MicroSelectionResult` |
| **[Configs, Adapters & Baselines](reference/config-adapters.md)** | `EngineConfig`, `MacroSelectorConfig`, `MicroSelectorConfig`, `ModalityAdapter`, `Vision2DPatchAdapter`, `RecursiveBatchSampler`, `UniformSelector`, `InfoBatchSelector`, `FaithfulSemDeDupSelector`, `RawLossMiningSelector` |
| **[REST Pydantic Schemas](reference/schemas.md)** | `HealthResponse`, `CreateSessionRequest`, `SessionSummary`, `SampleBatchRequest`, `SampleBatchResponse`, `ObserveStepRequest`, `ObserveStepResponse`, `SimulateStepsRequest`, `SimulateStepsResponse`, `MicroBase64Request`, `MicroImageSelectResponse` |

---

## Choosing Local SDK vs. REST API

- **Use `RecursiveSelectionEngine` directly** when your PyTorch training script runs in the same Python process as TwinSieve (lowest latency, direct tensor access for Tier-2 patch dropping).
- **Use `TwinSieveClient` + FastAPI server** when you want language-agnostic HTTP access, centralized session management across workers, live Data Waste Audit endpoints, or server-side Tier-2 patch inspection without installing PyTorch on client machines.
