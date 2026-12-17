# Configs, Adapters & Baselines Reference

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

### `ModalityAdapter`

::: adaptive_selector.adapters.base.ModalityAdapter

### `Vision2DPatchAdapter`

::: adaptive_selector.adapters.vision_2d.Vision2DPatchAdapter

### `RecursiveBatchSampler`

::: adaptive_selector.torch_api.sampler.RecursiveBatchSampler

---

## Baseline Selectors (`torch_api.baselines`)

### `UniformSelector`

::: adaptive_selector.torch_api.baselines.UniformSelector

### `InfoBatchSelector`

::: adaptive_selector.torch_api.baselines.InfoBatchSelector

### `FaithfulSemDeDupSelector`

::: adaptive_selector.torch_api.baselines.FaithfulSemDeDupSelector

### `RawLossMiningSelector`

::: adaptive_selector.torch_api.baselines.RawLossMiningSelector

---

## Frozen-Stem EMA & Models (`adaptive_selector.models`)

### `SharedStemEMAWrapper`

::: adaptive_selector.models.shared_stem_ema.SharedStemEMAWrapper
