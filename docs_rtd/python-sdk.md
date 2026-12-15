# Python SDK Reference

This reference is generated directly from the `adaptive_selector` package source under `src/adaptive_selector/`.

---

## REST Client SDK

### `TwinSieveClient`

Zero-dependency HTTP client (Python stdlib `urllib`) for calling a self-hosted TwinSieve REST server.

::: adaptive_selector.client.TwinSieveClient

### `TwinSieveAPIError`

::: adaptive_selector.client.TwinSieveAPIError

---

## Core Selection Engine

### `RecursiveSelectionEngine`

Couples Tier-1 Macro Manifold sampling, Tier-2 Micro Scaffolded Patch Budgeting, wall-clock profiling, and automated Data Waste Audits.

::: adaptive_selector.core.engine.RecursiveSelectionEngine

### `EmbeddingIndex`

Hyperspherical descriptor index with exact deduplicated cluster sizes `|c|_unique` and `O(1)`-amortized Gumbel-max queues.

::: adaptive_selector.core.index.EmbeddingIndex

### `StepTelemetry` & `WallClockProfiler`

::: adaptive_selector.core.telemetry.StepTelemetry

::: adaptive_selector.core.telemetry.WallClockProfiler

### `MicroSelectionResult`

::: adaptive_selector.core.micro_scorer.MicroSelectionResult

---

## Configuration Dataclasses

### `EngineConfig`

::: adaptive_selector.config.EngineConfig

### `MacroSelectorConfig`

::: adaptive_selector.config.MacroSelectorConfig

### `MicroSelectorConfig`

::: adaptive_selector.config.MicroSelectorConfig

---

## Modality Adapters & PyTorch Sampler

### `ModalityAdapter` (Extension Interface)

::: adaptive_selector.adapters.base.ModalityAdapter

### `Vision2DPatchAdapter`

::: adaptive_selector.adapters.vision_2d.Vision2DPatchAdapter

### `RecursiveBatchSampler`

::: adaptive_selector.torch_api.sampler.RecursiveBatchSampler

---

## REST API Pydantic Schemas

::: adaptive_selector.api.schemas.CreateSessionRequest

::: adaptive_selector.api.schemas.SessionSummary

::: adaptive_selector.api.schemas.SampleBatchResponse

::: adaptive_selector.api.schemas.ObserveStepResponse

::: adaptive_selector.api.schemas.MicroImageSelectResponse
