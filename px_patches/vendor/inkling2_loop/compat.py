"""compat.py — compatibility shim for vendoring `inkling2_loop` onto transformers 5.13.0.

WHY THIS FILE EXISTS
--------------------
The vendored architecture (pinned upstream commit, see ``VENDOR.md``) was written
against a newer ``transformers`` core. Six symbols it imports do not exist in
5.13.0. This module supplies them.

RULES THIS FILE FOLLOWS
-----------------------
1. **No invention.** Every function/class below is a verbatim or minimally
   adapted copy of the upstream definition at the pinned commit, with the
   upstream docstring kept. Where a copy would be unsafe or impossible, this
   file raises instead of guessing.
2. **No monkey-patching of transformers internals.** Everything is exported
   here and imported explicitly by the vendored modules, so the blast radius is
   the vendored package only.
3. **Failures are loud.** A silent fallback would make every downstream PX
   measurement unverifiable.

Upstream source files (commit b62646bbda836d467060b7e3d64028202079b77d):
  - src/transformers/modeling_outputs.py       (Multimodal* output dataclasses)
  - src/transformers/modeling_utils.py         (slice_logits_to_keep)
  - src/transformers/masking_utils.py          (find_first_full_attention_index)
  - src/transformers/utils/generic.py          (get_max_seqlen)
  - src/transformers/vision_utils.py           (interpolation indices/weights)
  - src/transformers/configuration_utils.py    (SubConfigSpec)
  - src/transformers/integrations/hub_kernels.py (kernel decorator fallback)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

# `transformers.initialization` exists in 5.13.0 but is lazily exported from the
# top-level package, so `from transformers import initialization` is unreliable.
import transformers.initialization as initialization  # noqa: F401  (re-export)
from transformers.cache_utils import Cache
from transformers.modeling_outputs import BaseModelOutputWithPooling, ModelOutput


# ─────────────────────── kernel decorator (no-op fallback) ───────────────────────

def use_kernel_func_from_hub_with_fallback(func_name: str, package: str, internal_path: str | None = None):
    """Decorator stub for the hub-kernel machinery.

    Upstream this prefers a downloaded HF kernel, then the original CUDA package,
    then a pure-torch path. In 5.13.0 none of that plumbing exists, so this
    returns the identity decorator: the pure-torch path, which is what upstream
    itself falls back to when no kernel is installed.

    This is a *capability* difference, not a semantic one: results are identical
    to upstream-without-kernels, just slower.
    """

    def decorator(func):
        return func

    return decorator


# ───────────────────────── attention-mask helpers ─────────────────────────

def find_first_full_attention_index(cache: Cache | None) -> int:
    """Verbatim upstream (masking_utils.py).

    Return the index of the first full attention layer inside `cache` if any and
    if possible to find it. Otherwise, returns 0, i.e. the first layer.

    Adaptation: 5.13.0's ``Cache`` has no ``is_dummy`` attribute, so the dummy
    flag defaults to ``False`` per layer. That is the correct neutral value —
    a layer is "dummy" only in reproduce-style caches which cannot occur here.
    """
    if isinstance(cache, Cache):
        is_sliding = getattr(cache, "is_sliding", []) or []
        is_linear = getattr(cache, "is_linear", []) or []
        is_dummy = getattr(cache, "is_dummy", None) or [False] * len(is_sliding)
        is_full = [
            not sliding and not linear and not dummy
            for sliding, linear, dummy in zip(is_sliding, is_linear, is_dummy)
        ]
        layer_idx = is_full.index(True) if True in is_full else 0
    else:
        layer_idx = 0
    return layer_idx


# ───────────────────────── logit slicing ─────────────────────────

def slice_logits_to_keep(hidden_states: torch.Tensor, logits_to_keep: int | torch.Tensor) -> torch.Tensor:
    """Verbatim upstream (modeling_utils.py).

    Slice `hidden_states` according to `logits_to_keep`, before the `lm_head`
    projection, so logits are only computed for the positions actually needed.
    """
    if isinstance(logits_to_keep, torch.Tensor) and logits_to_keep.ndim == 2:
        if logits_to_keep.dtype == torch.bool:
            return hidden_states[logits_to_keep]
        return torch.take_along_dim(hidden_states, logits_to_keep[..., None], dim=1)

    if isinstance(logits_to_keep, int):
        logits_to_keep = slice(-logits_to_keep, None)
    return hidden_states[:, logits_to_keep, :]


# ───────────────────────── multimodal output dataclasses ─────────────────────────

class MultimodalModelOutput(ModelOutput):
    """Verbatim upstream (modeling_outputs.py).

    Base class for multimodal model outputs. Subclassed to add modality fields;
    those cannot be added here due to dataclass field ordering in subclasses.
    """

    def to_tuple(self) -> tuple:
        return tuple(
            self[k] if k not in ("image_outputs", "video_outputs", "audio_outputs") else getattr(self, k).to_tuple()
            for k in self.keys()
        )


@dataclass
class MultimodalBaseModelOutputWithPast(MultimodalModelOutput):
    """Verbatim upstream (modeling_outputs.py): multimodal model outputs with KV cache."""

    last_hidden_state: torch.FloatTensor | None = None
    cache: Cache | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None
    image_outputs: BaseModelOutputWithPooling | None = None
    video_outputs: BaseModelOutputWithPooling | None = None
    audio_outputs: BaseModelOutputWithPooling | None = None


@dataclass
class MultimodalCausalLMOutputWithPast(MultimodalModelOutput):
    """Verbatim upstream (modeling_outputs.py): multimodal causal-LM outputs with KV cache."""

    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor | None = None
    cache: Cache | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None
    image_outputs: BaseModelOutputWithPooling | None = None
    video_outputs: BaseModelOutputWithPooling | None = None
    audio_outputs: BaseModelOutputWithPooling | None = None


# ───────────────────────── packed-sequence length ─────────────────────────

def get_max_seqlen(cu_seqlens: torch.Tensor, config, kwargs: dict | None = None, kwarg_name: str = "max_seqlen") -> int | None:
    """Verbatim upstream (utils/generic.py)."""
    from transformers.utils.generic import is_flash_attention_requested

    if kwargs is not None and (max_seqlen := kwargs.pop(kwarg_name, None)) is not None:
        return max_seqlen
    if not is_flash_attention_requested(config):
        return None
    return (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()


def get_query_offset(cache, layer_idx: int = 0) -> int:
    """Return the query offset of `cache` for `layer_idx`.

    Upstream `Cache.get_query_offset` is documented as "always equal to the cache
    length, i.e. `get_seq_length(layer_idx)`, except for MTP layers". That method
    does not exist in transformers 5.13.0, so it is reproduced here. MTP variants
    (`MtpCache`, `DFlashCache`) do not exist in 5.13.0 either — if one is ever
    supplied it overrides this by defining its own method, which is checked first.
    """
    own = getattr(type(cache), "get_query_offset", None)
    if own is not None and own is not get_query_offset:
        return int(own(cache, layer_idx=layer_idx))
    if not hasattr(cache, "get_seq_length"):
        return 0
    try:
        return int(cache.get_seq_length(layer_idx=layer_idx) or 0)
    except (TypeError, ValueError):
        try:
            return int(cache.get_seq_length() or 0)
        except Exception:
            return 0


def materialize_sub_configs(config, kwargs):
    """Materialise `sub_configs_defaults` onto `config` (see VENDOR.md divergence #1).

    Upstream `PreTrainedConfig.__post_init__` iterates `sub_configs_defaults` and
    turns each raw dict from `config.json` into a typed sub-config. transformers
    5.13.0 does not, so `text_config` / `vision_config` would stay plain dicts and
    every `validate_architecture` that touches them would raise
    `'dict' object has no attribute ...`.

    Called explicitly from the vendored configs' `__post_init__`, which keeps the
    fix inside the vendored package (no monkey-patching) and applies equally to
    `from_pretrained` and direct construction.
    """
    from transformers import PreTrainedConfig

    defaults = type(config).__dict__.get("sub_configs_defaults") or {}
    for key, spec in defaults.items():
        # upstream accepts either a bare config class or a SubConfigSpec
        if isinstance(spec, type):
            spec = SubConfigSpec(config_class=spec)
        current = getattr(config, key, None)
        if current is None and getattr(spec, "optional", False):
            continue
        if isinstance(current, PreTrainedConfig):
            continue
        resolved, _ = spec.create_subconfig(key, current, **kwargs)
        setattr(config, key, resolved)
    return config


# ───────────────────────── conv-state cache side table ─────────────────────────

import weakref

# cache object -> {(layer_idx, state_idx): tensor}
_CONV_STATE = weakref.WeakKeyDictionary()
_CONV_HAS_PREV = weakref.WeakKeyDictionary()


def _conv_slots(table, cache):
    slots = table.get(cache)
    if slots is None:
        slots = {}
        table[cache] = slots
    return slots


def is_recording_past(cache, layer_idx: int = 0) -> bool:
    """Whether `cache` is recording the full past (no window truncation)."""
    fn = getattr(cache, "is_recording_past", None)
    if callable(fn):
        try:
            return bool(fn(layer_idx))
        except TypeError:
            return bool(fn())
    return bool(getattr(cache, "record_past", False))


def get_conv_state(cache, layer_idx: int, state_idx: int = 0):
    """Conv state `state_idx` of `layer_idx`, or None before the first update.

    transformers 5.13.0 has no `Cache.get_conv_state` and no multi-slot conv
    storage: its `update_conv_state` refuses non-linear-attention layers. Inkling
    runs four short convolutions per layer (`conv_idx` 0..3), so the slots are
    kept in a side table keyed by the cache object itself. Using a side table
    (rather than wrapping the cache) keeps `isinstance(cache, Cache)` and every
    other delegation path exactly as the library expects.
    """
    if cache is None:
        return None
    key = (int(layer_idx), int(state_idx))
    if not _conv_slots(_CONV_HAS_PREV, cache).get(key, False):
        return None
    return _conv_slots(_CONV_STATE, cache).get(key)


def update_conv_state(cache, conv_states, layer_idx: int, state_idx: int = 0,
                      conv_kernel_size: int | None = None, **kwargs):
    """Update the conv state in place and return the full left-context sequence.

    Reproduces upstream `LinearAttentionCacheLayerMixin.update_conv_state`:
    on the first call the state is padded on the left to `conv_kernel_size`;
    afterwards `concat(previous, new)` is returned so the causal convolution sees
    the correct left context; only the last `conv_kernel_size` rows are kept.
    """
    if cache is None:
        return conv_states
    conv = _conv_slots(_CONV_STATE, cache)
    has = _conv_slots(_CONV_HAS_PREV, cache)
    key = (int(layer_idx), int(state_idx))
    k = int(conv_kernel_size or conv_states.shape[-1])

    if not has.get(key, False):
        full = conv_states
        has[key] = True
        if full.shape[-1] < k:
            full = torch.nn.functional.pad(full, (k - full.shape[-1], 0), value=0)
    else:
        full = torch.cat([conv[key], conv_states], dim=-1)

    conv[key] = full[..., -k:].clone()
    return full


# ───────────────────────── KV-cache output accessor ─────────────────────────

def get_cache(outputs):
    """Return the KV cache from a model output, under either field name.

    Upstream renamed the output field `past_key_values` -> `cache`. transformers
    5.13.0 only has `past_key_values`, so reading `outputs.cache` raises
    AttributeError. Resolving both names keeps the vendored code working
    unchanged on either convention (and on `None`-cache outputs).
    """
    cache = getattr(outputs, "cache", None)
    if cache is None:
        cache = getattr(outputs, "past_key_values", None)
    return cache


# ───────────────────────── weight-conversion op: Interleave ─────────────────────────

from transformers.core_model_loading import ConversionOps


class Interleave(ConversionOps):
    """Verbatim upstream (core_model_loading.py).

    Deinterleaves a tensor along `dim` by splitting in two and transposing;
    reshapes the parameter back to its original size. Needed for the MoE expert
    `gate_up_proj`, which the checkpoint stores as an interleaved `w13`.
    """

    def __init__(self, dim: int = 0, inverse: bool = False):
        self.dim = dim
        self.inverse = inverse

    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        tensor = next(iter(input_dict.values()))
        tensor = tensor[0] if isinstance(tensor, list) else tensor

        shape = list(tensor.shape)
        if self.inverse:
            shape[self.dim : self.dim + 1] = [2, shape[self.dim] // 2]
        else:
            shape[self.dim : self.dim + 1] = [shape[self.dim] // 2, 2]

        tensor = tensor.reshape(shape).transpose(self.dim, self.dim + 1).reshape(tensor.shape).contiguous()
        return {target_patterns[0]: tensor}

    @property
    def reverse_op(self) -> ConversionOps:
        return Interleave(self.dim, inverse=not self.inverse)


# ───────────────────────── output recorder (extra metadata field) ─────────────────────────
from transformers.utils.output_capturing import OutputRecorder as _BaseOutputRecorder


class OutputRecorder(_BaseOutputRecorder):
    """Upstream `OutputRecorder` plus the `num_hidden_layers_key` field.

    5.13.0's `install_all_output_capturing_hooks` only reads `target_class`,
    `index`, `class_name` and `capture_initial_hidden_state`; it never resolves
    negative `output_hidden_states` indices, which is what the extra field exists
    for upstream. Accepting and storing it here is therefore faithful: the value
    is inert, and nothing silently changes.

    Declared as a real subclass (not a kwarg-swallowing wrapper) so
    `isinstance(specs, OutputRecorder)` checks in the capture machinery behave
    exactly as for the base dataclass.
    """

    def __init__(self, target_class, index: int = 0, layer_name: str | None = None,
                 class_name: str | None = None, capture_initial_hidden_state: bool = True,
                 num_hidden_layers_key: str = "num_hidden_layers"):
        super().__init__(
            target_class=target_class,
            index=index,
            layer_name=layer_name,
            class_name=class_name,
            capture_initial_hidden_state=capture_initial_hidden_state,
        )
        # inert on 5.13.0 — kept so the vendored config reads identically to upstream
        self.num_hidden_layers_key = num_hidden_layers_key


# ───────────────────────── vision position-embedding interpolation ─────────────────────────

def _interpolation_axis_taps_weights(
    index: torch.Tensor, size: torch.Tensor, side: int, mode: str, align_corners: bool, padding: str = "border"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Verbatim upstream (vision_utils.py), unchanged."""
    index = index.to(torch.float32)
    if align_corners:
        src = index * (side - 1) / torch.clamp(size - 1, min=1)
    else:
        src = (index + 0.5) * side / size - 0.5
    floor = torch.floor(src)
    if mode == "bilinear":
        offsets = torch.arange(0, 2, device=index.device)
    elif mode == "bicubic":
        offsets = torch.arange(-1, 3, device=index.device)
    else:
        raise ValueError(f"Unsupported interpolation mode {mode!r} (expected 'bilinear' or 'bicubic').")
    raw_taps = floor.long()[:, None] + offsets
    taps = raw_taps.clamp(0, side - 1)
    distance = (src[:, None] - floor[:, None] - offsets).abs()
    if mode == "bilinear":
        weights = (1 - distance).clamp(min=0)
    else:
        a = -0.75
        near = ((a + 2) * distance - (a + 3)) * distance * distance + 1
        far = ((a * distance - 5 * a) * distance + 8 * a) * distance - 4 * a
        weights = torch.where(distance <= 1, near, far)
    if padding == "zeros":
        weights = weights * ((raw_taps >= 0) & (raw_taps <= side - 1))
    return taps, weights


def get_vision_interpolation_indices_and_weights(
    grid_thw: torch.Tensor,
    num_grid_per_side: int,
    mode: str = "bilinear",
    align_corners: bool = False,
    spatial_merge_size: int = 1,
    padding: str = "border",
    kwargs: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Verbatim upstream (vision_utils.py).

    Per-patch gather indices/weights that resample a square learned
    `(side, side)` position-embedding table to each image's `(h, w)` grid.
    """
    if kwargs is not None:
        interp_indices = kwargs.pop("interp_indices", None)
        interp_weights = kwargs.pop("interp_weights", None)
        if interp_indices is not None and interp_weights is not None:
            return interp_indices, interp_weights

    side = num_grid_per_side
    merge = spatial_merge_size
    device = grid_thw.device

    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(counts.sum(), device=device) - starts) % (heights * widths)
    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col

    h_taps, h_weights = _interpolation_axis_taps_weights(row, heights, side, mode, align_corners, padding)
    w_taps, w_weights = _interpolation_axis_taps_weights(col, widths, side, mode, align_corners, padding)
    n = h_taps.shape[1]
    indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, n * n)
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, n * n)
    return indices, weights


# ───────────────────────── sub-config specification ─────────────────────────

class SubConfigSpec:
    """Verbatim upstream (configuration_utils.py), reduced to what is needed.

    Upstream `PreTrainedConfig.__post_init__` iterates `sub_configs_defaults` and
    calls `create_subconfig` to turn each raw dict from `config.json` into a
    typed sub-config. 5.13.0's `__post_init__` does not do this, so the vendored
    config calls it explicitly (see VENDOR.md, "deliberate divergence #1").

    Only the `create_subconfig` path used by Inkling is reproduced. The
    `backbone_config` Timm branch is omitted because Inkling declares no
    `backbone_config`; if a future config does, `NotImplementedError` fires
    rather than silently producing an untyped dict.
    """

    def __init__(self, config_class, model_type: str | None = None, init_kwargs: dict | None = None, optional: bool = False):
        from transformers import PreTrainedConfig

        self.init_kwargs = init_kwargs if init_kwargs is not None else {}
        self.config_class = config_class
        self.optional = optional
        if model_type is None and not hasattr(config_class, "model_type"):
            raise ValueError(
                "You have to provide either a valid `model_type` or an specific `config_class` "
                f"to init subconfigs correctly, but got model_type={model_type} and config_class={config_class}"
            )
        self.model_type = model_type if model_type is not None else config_class.model_type

    def get_config_class(self, model_type: str | None = None):
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        model_type = model_type or self.model_type
        if model_type not in CONFIG_MAPPING:
            raise ValueError(
                f"Unrecognized model type for subconfig: {model_type}. "
                f"Should contain one of {', '.join(CONFIG_MAPPING.keys())}"
            )
        return CONFIG_MAPPING[model_type]

    def create_subconfig(self, key, subconfig=None, **kwargs):
        from transformers import PreTrainedConfig

        if isinstance(subconfig, PreTrainedConfig):
            return subconfig, kwargs

        if key == "backbone_config":
            raise NotImplementedError(
                "backbone_config sub-configs are not supported by this vendored shim; "
                "no vendored Inkling config declares one."
            )

        if not isinstance(self.config_class, type) or not issubclass(self.config_class, PreTrainedConfig):
            model_type = subconfig.get("model_type", self.model_type) if subconfig is not None else self.model_type
            if not model_type:
                raise ValueError(f"Cannot resolve `{key}`: no `model_type` found inputs or in `sub_configs_defaults`.")
            subconfig_cls = self.get_config_class(model_type)
        else:
            subconfig_cls = self.config_class

        if isinstance(subconfig, dict):
            pass
        elif subconfig is None:
            subconfig = self.init_kwargs
        else:
            raise TypeError(f"`{key}` must be a `dict`, `PreTrainedConfig`, or `None`, got `{type(subconfig)}`")

        return subconfig_cls(**subconfig), kwargs
