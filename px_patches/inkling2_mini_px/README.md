# `inkling2_mini_px` — PX patch for Thinking Machines **Inkling-2-Mini**

Patch for `thinkingmachines/Inkling-2-Mini` (`model_type: inkling2_loop`,
`architectures: [Inkling2LoopForConditionalGeneration]`).

## What the model is

| Property | Value (from `config.json`) |
|---|---|
| Physical decoder layers | 24 |
| Loop zone | `loop_config.core_start=6` … `core_end=18` (12 layers) |
| Loop passes | 3 → **logical depth 48** |
| Hidden size | 2304 |
| Attention | 24 heads / 8 KV, head_dim 128, hybrid sliding (1024) + full |
| MoE | 128 routed experts, 8 per token, `intermediate_size=1152`, `route_scale=8.0` |
| Context | 1 048 576 (`model_max_length`) |
| Vocab | 201 024 (unpadded 200 058) |
| Checkpoint size | ≈19.53 GB, `quant_method=modelopt`, `quant_algo=NVFP4` |

## Design: steer, don't re-implement

All other PX patches in this repo re-implement the decoder stack in a
`_px_forward` so the engine can own a recursion loop. For a *flat* transformer
that is correct: the loop does not exist, so PX has to invent it.

`inkling2_loop` already ships the loop, a learned message gate over previous-pass
residual blocks, block-attention residuals, short convolutions and the MoE
router. Re-implementing that stack would duplicate ~1900 lines of upstream
modelling code and silently diverge from the checkpoint's semantics.

This patch therefore uses two minimal, faithful effectors, both installed with
**zero weight mutation** (bit-identical at rest — the invariant the eval suite
depends on):

1. **Loop-depth allostasis** (`loop_control.py`) — `config.loop_num_passes` is
   re-read by the text model on every forward and drives cache-layer allocation,
   so it is a genuine control surface. Signed `alpha ∈ [-1, 1]` maps onto
   `base_passes ± loop_span`, making `alpha = 0` an exact no-op.
2. **Relay injection** (`relay_inject.py`) — the same forward-hook mechanism as
   `gemma4_2b_px`, so `ManifoldRelayHook` and the whole telemetry/report
   pipeline work unchanged.

### Cache safety (enforced, not just documented)

`Inkling2LoopTextModel.forward` allocates KV cache layers for the extra loop
passes **only when `len(cache.layers) == num_hidden_layers`**, then derives
`cache_offset` from `loop_num_passes` for every later pass. Changing the pass
count between prefill and decode would desynchronise those offsets.

`patch.py` therefore **locks** the pass count at prefill
(`_px_locked_passes`) and reuses it for the entire decode, and restores
`config.loop_num_passes` in a `finally` block so a shared config object never
leaks a mutated value to another instance.

### API

```python
from px_patches.inkling2_mini_px.patch import (
    apply_px_patch, remove_px_patch, get_px_metrics, set_loop_alpha,
)

apply_px_patch(model, loop_alpha=0.0, loop_span=1, min_passes=1, max_passes=4,
               relay_sign=+1, relay_alpha=0.35, relay_layer=6)
set_loop_alpha(model, -0.5)          # narrower: fewer passes (more focus)
set_loop_alpha(model, +0.5)          # wider:   more passes (more recursion)
get_px_metrics(model)                # loop state, relay state, telemetry
remove_px_patch(model)               # restores the pristine forward
```

## Hardware reality — read before deploying

The published checkpoint is a ~19.5 GB `modelopt`/NVFP4 MoE. Two independent
constraints apply, and both are now handled explicitly rather than implicitly:

### Architecture: solved by vendoring

The architecture `inkling2_loop` is not in transformers 5.13.0 and not in the
latest PyPI release (5.20.2 ships `inkling` **v1** only). It is therefore
vendored at **`px_patches/vendor/`** — upstream pinned at commit
`b62646bbda836d467060b7e3d64028202079b77d`, plus a compatibility shim and the
mandatory checkpoint→module weight-conversion mapping (the checkpoint stores
`model.llm.*` / `model.visual.*` / NVFP4 `w13_weight` …).

See **[`px_patches/VENDOR.md`](../VENDOR.md)** for provenance, the three
documented divergences, and the verification matrix. `model_manager` calls
`vendor.inkling2_loop.registration.register()` before loading, so `AutoConfig`,
`AutoModel` and the conversion mapping are all wired through public APIs.

Verified without the full checkpoint: real-config instantiation, 0 uncovered
model parameters against the real index, a tiny-config forward pass, bit-exact
incremental decode, and `generate()`.

### VRAM: still a hard limit

≈19.5 GB of weights (NVFP4) cannot fit a 12 GB card. The loader checks
`min_vram_gb` (24) **before** touching weights and fails with an actionable
message. Routes:

- **Larger GPU** (≥ 24 GB): the vendored architecture loads
  `thinkingmachines/Inkling-2-Mini` directly.
- **Smaller quantisation** (12 GB): use a community GGUF/MLX quant behind its own
  `model_type`; the PX patch is architecture-level and independent of the weight
  format, but a GGUF runtime is a separate loader.
