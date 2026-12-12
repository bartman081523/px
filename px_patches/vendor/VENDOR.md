# VENDOR.md — `inkling2_loop` vendored for transformers 5.13.0

This directory vendors the Inkling-2-Mini architecture so that
`thinkingmachines/Inkling-2-Mini` can actually be **loaded and run** in this
environment, where the installed `transformers` (5.13.0) predates it.

## Provenance

| Item | Value |
|---|---|
| Upstream repo | `huggingface/transformers` |
| Pinned commit | `b62646bbda836d467060b7e3d64028202079b77d` (2026-11-25) |
| License | Apache-2.0 (headers retained verbatim) |
| Vendored files | `models/inkling2_loop/{configuration,modeling}_inkling2_loop.py`, `models/inkling2/{configuration,modeling}_inkling2.py` |
| Pristine copies | `.pristine/` (byte-identical to upstream, with SHA-256 in git history) |

Regenerate at any time: restore from `.pristine/` and re-run
`scratch/rewrite_vendor2.py` semantics (documented below).

## Why vendor instead of pin a newer transformers?

The published checkpoint requires `inkling2_loop`, which exists **only** on
upstream `main` — neither the installed 5.13.0 nor the latest PyPI release
(5.20.2 ships `inkling` **v1** only). Vendoring keeps the rest of the stack
(quintet quant, PX patches, telemetry, server) on the pinned 5.13.0.

## What the checkpoint actually needs

Verified against `model.safetensors.index.json` (1244 tensors) and
`hf_quant_config.json`:

* Tensor names are `model.llm.*` / `model.visual.*` — **not** the module names
  of the vendored classes. A **weight-conversion mapping** is mandatory.
* Experts are `w13_weight` / `w2_weight` (+ `_scale`, `_amax`,
  `_outer_scale_denominator`): **NVFP4 / MXFP8**, dequantised on load.
* `middle_cycle_cross_pass_queries` + `..._kv_queries` merge into
  `message_input.query`; `controllers.{attn,k,v,mlp}.*` rename to the message
  gates; `attn_res.*_queries.{i}` map to `layers.{i+1}` (**index offset +1**).

## Deliberate divergences (all fail-loud, all documented in code)

| # | Where | Divergence | Why |
|---|---|---|---|
| 1 | `configuration_inkling2_loop.py::Inkling2LoopConfig.__post_init__` | materialises `sub_configs_defaults` explicitly | 5.13.0's `PreTrainedConfig.__post_init__` never creates sub-configs from `sub_configs_defaults`, so `text_config`/`vision_config` stayed `dict` |
| 2 | `configuration_inkling2.py::Inkling2VisionConfig.__post_init__` | sets `rope_parameters["rope_type"] = default_rope_type` for the default case | 5.13.0 has **no** `default_rope_type` mechanism; `rope_type` stayed `"default"` while the vision rotary module accepts only `"axial"` |
| 3 | `modeling_inkling2.py::_init_weights` (both classes) | resolves `axial` rope via `module.compute_axial_rope_parameters` | 5.13.0 dispatches through `ROPE_INIT_FUNCTIONS[rope_type]`, which has no `axial` → `KeyError` |

Everything else is an **import redirection** or an **API rename**, never a
change of behaviour:

| Upstream (5.20-era) | 5.13.0 | Handling |
|---|---|---|
| `...` relative imports | absolute `transformers.*` | rewritten |
| `cache=` in mask kwargs | `past_key_values=` | renamed |
| output field `cache` | `past_key_values` | `compat.get_cache()` |
| `OutputRecorder(num_hidden_layers_key=…)` | field absent (also never read) | `compat.OutputRecorder` subclass, field inert |
| `Cache.get_query_offset` | absent | `compat.get_query_offset` (= `get_seq_length`) |
| `Cache.get_conv_state/update_conv_state` (multi-slot) | absent / single-slot & linear-only | `compat` side table, upstream semantics reproduced |
| `slice_logits_to_keep`, `find_first_full_attention_index`, `get_max_seqlen`, `get_vision_interpolation_indices_and_weights`, `SubConfigSpec`, `Interleave`, `Multimodal*OutputWithPast`, `use_kernel_func_from_hub_with_fallback` | absent | verbatim copies in `compat.py` |

The kernel decorator falls back to the pure-torch path, which is exactly what
upstream does when no HF kernel is installed: identical results, slower.

## Registration (`registration.py`)

Two registries, both through **public APIs** — no monkey-patching:

1. `AutoConfig.register` for `inkling2_loop`, `inkling2_loop_text`, `inkling2`,
   `inkling2_text`, `inkling2_vision`; `AutoModel.register` for the vision tower
   (the wrapper calls `AutoModel.from_config(config.vision_config)`).
2. `register_checkpoint_conversion_mapping` for all four model types, with the
   conversion list ported verbatim from upstream (60 transforms, incl.
   `Inkling2UnpadVocab`, `Interleave`, `Inkling2LoopDequantizeExperts`,
   `Inkling2LoopMergeMessageQueries`, `Inkling2IndexOffsetWeightRename`).

## Verification performed

| Check | Result |
|---|---|
| `register()` then `AutoConfig` resolution | 5 model types resolve |
| `Inkling2LoopConfig.from_pretrained(...)` on the real checkpoint | typed sub-configs; 24 layers × 3 passes = 48; zone 6–18; vocab 201024/200058; 128 experts × 8 |
| meta-device instantiation of `Inkling2LoopForConditionalGeneration` | 1115 params |
| state_dict coverage vs. real index | **0 model params uncovered**; all 128 remaining keys are quant side-channels consumed by the dequantise converters |
| tiny-config forward pass | logits `(1,12,250)`, all finite |
| incremental decode vs full forward | **max |Δ| = 0.000000** (bit-exact) |
| `generate()` | works, prompt prefix preserved |
| cache layers after prefill | 18 = 10 physical + 2×4 loop-layer replicas |

## Known limits

* **Not run at full scale.** 19.53 GB NVFP4 weights do not fit the 12 GB
  RTX 2060; the full-scale load is unverified here by construction.
* `auto_docstring` prints `[ERROR] … not documented` lines on import. They are
  doc-lint noise from a newer doc convention (upstream documents `cache`;
  5.13.0's lint expects different keys). Non-fatal, no behavioural effect.
* `use_kernelized_func` / `use_kernel_forward_from_hub` come from 5.13.0 and
  behave as no-ops without the optional CUDA kernels.
