"""registration.py — register the vendored Inkling architecture with transformers.

Two registries must be fed, both through public APIs (no monkey-patching):

1. ``AutoConfig.register`` — so ``AutoConfig``/``AutoModel`` resolve the three
   config classes. ``inkling2_vision`` is needed because the vendored config's
   ``SubConfigSpec`` resolves that sub-config through ``CONFIG_MAPPING``.
2. ``register_checkpoint_conversion_mapping`` — so the checkpoint's tensor names
   (``model.llm.*``, ``model.visual.*``, ``controllers.*``, NVFP4 expert
   ``w13_weight``/``w2_weight`` …) are renamed/dequantised onto the vendored
   module tree during ``from_pretrained``.

The conversion mapping is a **verbatim port** of the upstream block at the pinned
commit (see VENDOR.md). It is registered under the *user* registry, which is
exactly the mechanism upstream provides for models not in the installed library.

Config registration is idempotent: `register` is called with `exist_ok=True` so
repeated imports (tests, server reloads) never raise.
"""

from __future__ import annotations

import torch

from transformers import AutoConfig

from .configuration_inkling2_loop import Inkling2LoopConfig, Inkling2LoopTextConfig
from ..inkling2.configuration_inkling2 import (
    Inkling2Config,
    Inkling2TextConfig,
    Inkling2VisionConfig,
)

_MODEL_TYPES = (
    ("inkling2_loop", Inkling2LoopConfig),
    ("inkling2_loop_text", Inkling2LoopTextConfig),
    ("inkling2", Inkling2Config),
    ("inkling2_text", Inkling2TextConfig),
    ("inkling2_vision", Inkling2VisionConfig),
)


# ───────────────────────── conversion operations ─────────────────────────
# Verbatim ports from transformers/core_model_loading.py @ b62646bb.

from transformers.core_model_loading import (  # noqa: E402
    ConversionOps,
    WeightConverter,
    WeightRenaming,
)
from .compat import Interleave  # noqa: E402  (absent from 5.13.0)


class Inkling2IndexOffsetWeightRename(WeightRenaming):
    """Verbatim upstream: rename that also shifts the captured index by `offset`.

    Used for `attn_res.attn_queries.{i}` belonging to `layers.{i + 1}`.
    """

    __slots__ = ("offset",)

    def __init__(self, source_patterns, target_patterns, offset: int):
        self.offset = offset
        super().__init__(source_patterns=source_patterns, target_patterns=target_patterns)

    def rename_source_key(self, source_key: str) -> tuple:
        matched = self._scoped_match(source_key)
        if matched is None:
            return source_key, None

        prefix_dot, key_to_match, match_object = matched
        self._was_used = True
        matching_group_name = next(name for name, val in match_object.groupdict().items() if val is not None)
        index = int(match_object.group(self.compiled_sources.groupindex[matching_group_name] + 1))
        replacement = self.target_patterns[0].replace(r"\1", str(index + self.offset))
        renamed_key = key_to_match.replace(match_object.group(0), replacement, 1)
        if prefix_dot is not None:
            renamed_key = prefix_dot + renamed_key
        return renamed_key, self.source_patterns[int(matching_group_name[1:])]

    def reverse_transform(self):
        return self.copy(self._original_target_patterns, self._original_source_patterns, offset=-self.offset)


class Inkling2LoopDequantizeExperts(ConversionOps):
    """Verbatim upstream: dequantise NVFP4 / MXFP8 expert weights to the param dtype.

    - NVFP4 (`amax` present): two E2M1 codes per byte (even element in the low
      nibble), one float8 scale per 16 values and a per-expert factor
      `amax / outer_scale_denominator`.
    - MXFP8: float8 values with one power-of-two scale `2 ** (scale - 127)` per
      32 values.
    """

    E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
    EXPERTS_PER_CHUNK = 8

    @torch.no_grad()
    def convert(self, input_dict, source_patterns, target_patterns, model=None, full_layer_name=None, **kwargs):
        tensors = {key: value[0] if isinstance(value, list) else value for key, value in input_dict.items()}
        if len(tensors) == 1:
            return {target_patterns[0]: next(iter(tensors.values()))}
        weight, scale, amax, denominator = (tensors.get(pattern) for pattern in source_patterns)

        try:
            dtype = model.get_parameter(full_layer_name).dtype
        except (AttributeError, TypeError):
            dtype = torch.bfloat16
        num_experts, rows = weight.shape[:2]
        columns = weight.shape[2] * 2 if amax is not None else weight.shape[2]
        output = torch.empty(num_experts, rows, columns, dtype=dtype, device=weight.device)
        if amax is not None:
            e2m1_values = torch.tensor(self.E2M1_VALUES, device=weight.device)
            byte = torch.arange(256, device=weight.device)
            byte_to_values = torch.stack((e2m1_values[byte & 0xF], e2m1_values[byte >> 4]), dim=-1)
            expert_factor = amax.float() / denominator.float()
        for start in range(0, num_experts, self.EXPERTS_PER_CHUNK):
            experts = slice(start, start + self.EXPERTS_PER_CHUNK)
            block_scale = scale[experts].float()
            if amax is None:
                values = weight[experts].float().view(*block_scale.shape, 32)
                values = values * torch.exp2(block_scale - 127)[..., None]
            else:
                codes = weight[experts].to(torch.uint8).long()
                values = byte_to_values[codes].view(*block_scale.shape, 16) * block_scale[..., None]
                values = values * expert_factor[experts, None, None, None]
            output[experts] = values.reshape(-1, rows, columns).to(dtype)
        return {target_patterns[0]: output}

    @property
    def reverse_op(self) -> ConversionOps:
        return self


class Inkling2UnpadVocab(ConversionOps):
    """Verbatim upstream: drop padded unembedding rows, keep `unpadded_vocab_size`."""

    def __init__(self, inverse: bool = False):
        self.inverse = inverse

    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, config=None, model=None,
                full_layer_name=None, **kwargs):
        tensor = next(iter(input_dict.values()))
        tensor = tensor[0] if isinstance(tensor, list) else tensor
        text_config = config.get_text_config()
        if self.inverse:
            padding = tensor.new_zeros(text_config.vocab_size - tensor.shape[0], *tensor.shape[1:])
            tensor = torch.cat([tensor, padding], dim=0)
        else:
            dtype = model.get_parameter(full_layer_name).dtype
            tensor = tensor[: text_config.unpadded_vocab_size].to(dtype).contiguous()
        return {target_patterns[0]: tensor}

    @property
    def reverse_op(self) -> ConversionOps:
        return Inkling2UnpadVocab(inverse=not self.inverse)


class Inkling2LoopMergeMessageQueries(ConversionOps):
    """Verbatim upstream: merge the two checkpoint query tensors into `(layers, 4, hidden)`."""

    def __init__(self, inverse: bool = False):
        self.inverse = inverse

    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        if self.inverse:
            tensor = next(iter(input_dict.values()))
            tensor = tensor[0] if isinstance(tensor, list) else tensor
            queries = tensor[:, [0, 3]].flatten(0, 1)
            kv_queries = tensor[:, 1:3].flatten(0, 1)
            return {target_patterns[0]: queries.contiguous(), target_patterns[1]: kv_queries.contiguous()}

        queries, kv_queries = (input_dict[pattern] for pattern in source_patterns)
        queries = queries[0] if isinstance(queries, list) else queries
        kv_queries = kv_queries[0] if isinstance(kv_queries, list) else kv_queries
        queries = queries.unflatten(0, (-1, 2))
        kv_queries = kv_queries.unflatten(0, (-1, 2))
        return {target_patterns[0]: torch.cat([queries[:, :1], kv_queries, queries[:, 1:]], dim=1)}

    @property
    def reverse_op(self) -> ConversionOps:
        return Inkling2LoopMergeMessageQueries(inverse=not self.inverse)


# ───────────────────────── the mapping (verbatim upstream) ─────────────────────────

def _inkling2_mapping():
    return [
        WeightRenaming(source_patterns=r"model\.llm\.unembed\.", target_patterns=r"lm_head."),
        WeightConverter(
            source_patterns=r"lm_head\.weight",
            target_patterns=r"lm_head.weight",
            operations=[Inkling2UnpadVocab()],
        ),
        WeightRenaming(source_patterns=r"model\.llm\.", target_patterns=r"model.language_model."),
        WeightRenaming(source_patterns=r"model\.visual\.", target_patterns=r"model.vision_tower."),
        WeightRenaming(
            source_patterns=r"vision_tower\.backbone\.embeddings\.",
            target_patterns=r"vision_tower.embeddings.",
        ),
        WeightRenaming(
            source_patterns=r"vision_tower\.embeddings\.position_embedding",
            target_patterns=r"vision_tower.embeddings.position_embedding.weight",
        ),
        WeightRenaming(
            source_patterns=r"vision_tower\.backbone\.ln_pre\.",
            target_patterns=r"vision_tower.pre_layernorm.",
        ),
        WeightRenaming(
            source_patterns=r"vision_tower\.backbone\.layers\.",
            target_patterns=r"vision_tower.layers.",
        ),
        WeightRenaming(
            source_patterns=r"vision_tower\.proj_in\.",
            target_patterns=r"vision_tower.merger.linear_1.",
        ),
        WeightRenaming(
            source_patterns=r"vision_tower\.proj_out\.",
            target_patterns=r"vision_tower.merger.linear_2.",
        ),
        WeightRenaming(source_patterns=r"(vision_tower\.layers\.\d+)\.ln_1\.", target_patterns=r"\1.layernorm_before."),
        WeightRenaming(source_patterns=r"(vision_tower\.layers\.\d+)\.ln_2\.", target_patterns=r"\1.layernorm_after."),
        WeightRenaming(source_patterns=r"(vision_tower\.layers\.\d+)\.mlp\.c_fc\.", target_patterns=r"\1.mlp.fc1."),
        WeightRenaming(source_patterns=r"(vision_tower\.layers\.\d+)\.mlp\.c_proj\.", target_patterns=r"\1.mlp.fc2."),
        WeightRenaming(source_patterns=r"(vision_tower\.layers\.\d+)\.ls_1\.gamma", target_patterns=r"\1.lambda_1"),
        WeightRenaming(source_patterns=r"(vision_tower\.layers\.\d+)\.ls_2\.gamma", target_patterns=r"\1.lambda_2"),
    ]


def _inkling2_text_mapping():
    return [
        WeightRenaming(source_patterns=r"model\.llm\.unembed\.", target_patterns=r"lm_head."),
        WeightConverter(
            source_patterns=r"lm_head\.weight",
            target_patterns=r"lm_head.weight",
            operations=[Inkling2UnpadVocab()],
        ),
        WeightRenaming(source_patterns=r"model\.llm\.", target_patterns=r"model."),
        WeightRenaming(source_patterns=r"embed\.weight", target_patterns=r"embed_tokens.weight"),
        WeightRenaming(source_patterns=r"embed_norm\.", target_patterns=r"embed_tokens.embed_norm."),
        WeightConverter(
            source_patterns=r"mlp\.experts\.w13_weight",
            target_patterns=r"mlp.experts.gate_up_proj",
            operations=[Interleave(dim=1)],
        ),
        WeightConverter(
            source_patterns=r"mlp\.experts\.w13_weight_scale",
            target_patterns=r"mlp.experts.gate_up_proj_scale_inv",
            operations=[Interleave(dim=1)],
        ),
        WeightRenaming(source_patterns=r"mlp\.experts\.w2_weight", target_patterns=r"mlp.experts.down_proj"),
        WeightRenaming(
            source_patterns=r"mlp\.experts\.w2_weight_scale", target_patterns=r"mlp.experts.down_proj_scale_inv"
        ),
        WeightRenaming(source_patterns=r"mlp.gate.bias", target_patterns=r"mlp.gate.e_score_correction_bias"),
        WeightRenaming(source_patterns=r"\.attn\.", target_patterns=r".self_attn."),
        WeightRenaming(source_patterns=r"self_attn\.wq_du", target_patterns=r"self_attn.q_proj.linear"),
        WeightRenaming(source_patterns=r"self_attn\.wk_dv", target_patterns=r"self_attn.k_proj.linear"),
        WeightRenaming(source_patterns=r"self_attn\.wv_dv", target_patterns=r"self_attn.v_proj.linear"),
        WeightRenaming(source_patterns=r"self_attn\.k_sconv\.", target_patterns=r"self_attn.k_proj.sconv."),
        WeightRenaming(source_patterns=r"self_attn\.v_sconv\.", target_patterns=r"self_attn.v_proj.sconv."),
        WeightRenaming(
            source_patterns=r"self_attn\.rel_logits_proj\.", target_patterns=r"self_attn.relative_position_bias."
        ),
        WeightRenaming(
            source_patterns=r"self_attn\.wr_du", target_patterns=r"self_attn.relative_position_bias.linear"
        ),
        WeightRenaming(source_patterns=r"self_attn\.q_l2_clip\.", target_patterns=r"self_attn.q_proj.norm."),
        WeightRenaming(
            source_patterns=r"self_attn\.rel_l2_clip\.", target_patterns=r"self_attn.relative_position_bias.norm."
        ),
        WeightRenaming(source_patterns=r"self_attn\.wo_ud", target_patterns=r"self_attn.o_proj.linear"),
        WeightRenaming(source_patterns=r"self_attn\.gate_attn", target_patterns=r"self_attn.o_proj.gate_proj"),
        WeightRenaming(source_patterns=r"self_attn\.attn_sink_proj", target_patterns=r"self_attn.sink_proj"),
        WeightRenaming(source_patterns=r"attn_sconv\.", target_patterns=r"post_attention_convolution."),
        WeightRenaming(source_patterns=r"mlp_sconv\.", target_patterns=r"post_mlp_convolution."),
        WeightRenaming(source_patterns=r"(convolution|sconv)\.weight(?!_)", target_patterns=r"\1.conv1d.weight"),
        WeightRenaming(source_patterns=r"(convolution|sconv)\.static_w", target_patterns=r"\1.static_weight"),
        WeightRenaming(
            source_patterns=r"(convolution|sconv)\.weight_proj", target_patterns=r"\1.weight_proj.weight"
        ),
        WeightRenaming(source_patterns=r"mlp_norm", target_patterns=r"post_attention_layernorm"),
        WeightRenaming(source_patterns=r"attn_norm", target_patterns=r"input_layernorm"),
        WeightRenaming(source_patterns=r"(q|k|v)_input_norm", target_patterns=r"\1_input_layernorm"),
        Inkling2IndexOffsetWeightRename(
            source_patterns=r"attn_res\.attn_queries\.(\d+)",
            target_patterns=r"layers.\1.attention_input.query",
            offset=1,
        ),
        WeightRenaming(
            source_patterns=r"attn_res\.mlp_queries\.(\d+)", target_patterns=r"layers.\1.mlp_input.query"
        ),
        WeightRenaming(source_patterns=r"attn_res\.output_query", target_patterns=r"final_input.query"),
    ]


def _inkling2_loop_mapping():
    """Upstream: `mapping["inkling2_loop"] = mapping["inkling2"].copy()` (vision renames only)."""
    return _inkling2_mapping()


def _inkling2_loop_text_mapping():
    """Upstream: loop-specific message-gate renames + NVFP4 experts, then inkling2_text."""
    inkling2_loop_experts = [
        WeightConverter(
            source_patterns=[
                r"mlp\.experts\.w13_weight",
                r"mlp\.experts\.w13_weight_scale",
                r"mlp\.experts\.w13_weight_amax",
                r"mlp\.experts\.w13_weight_outer_scale_denominator",
            ],
            target_patterns=r"mlp.experts.gate_up_proj",
            operations=[Inkling2LoopDequantizeExperts(), Interleave(dim=1)],
        ),
        WeightConverter(
            source_patterns=[
                r"mlp\.experts\.w2_weight",
                r"mlp\.experts\.w2_weight_scale",
                r"mlp\.experts\.w2_weight_amax",
                r"mlp\.experts\.w2_weight_outer_scale_denominator",
            ],
            target_patterns=r"mlp.experts.down_proj",
            operations=[Inkling2LoopDequantizeExperts()],
        ),
    ]
    # upstream filters out the (quantized) inkling2 expert transforms
    inkling2_text = [
        transform
        for transform in _inkling2_text_mapping()
        if not transform._original_source_patterns[0].startswith(r"mlp\.experts\.w")
    ]
    loop_specific = [
        WeightRenaming(source_patterns=r"controllers\.attn\.", target_patterns=r"q_message_gate."),
        WeightRenaming(source_patterns=r"controllers\.k\.", target_patterns=r"k_message_gate."),
        WeightRenaming(source_patterns=r"controllers\.v\.", target_patterns=r"v_message_gate."),
        WeightRenaming(source_patterns=r"controllers\.mlp\.", target_patterns=r"mlp_message_gate."),
        WeightRenaming(
            source_patterns=r"_message_gate\.down_weight", target_patterns=r"_message_gate.down_proj.weight"
        ),
        WeightRenaming(
            source_patterns=r"_message_gate\.gain_weight", target_patterns=r"_message_gate.message_gate_proj.weight"
        ),
        WeightRenaming(
            source_patterns=r"_message_gate\.forget_weight", target_patterns=r"_message_gate.forget_gate_proj.weight"
        ),
        WeightConverter(
            source_patterns=[r"middle_cycle_cross_pass_queries", r"middle_cycle_cross_pass_kv_queries"],
            target_patterns=r"message_input.query",
            operations=[Inkling2LoopMergeMessageQueries()],
        ),
        *inkling2_loop_experts,
    ]
    return loop_specific + inkling2_text


_MAPPINGS = {
    "inkling2": _inkling2_mapping,
    "inkling2_text": _inkling2_text_mapping,
    "inkling2_loop": _inkling2_loop_mapping,
    "inkling2_loop_text": _inkling2_loop_text_mapping,
}


_REGISTERED = False


def register(force: bool = False) -> bool:
    """Register configs + conversion mappings. Idempotent unless `force`."""
    global _REGISTERED
    if _REGISTERED and not force:
        return True

    for model_type, cls in _MODEL_TYPES:
        try:
            AutoConfig.register(model_type, cls, exist_ok=True)
        except Exception as exc:  # pragma: no cover - defensive, surfaces real breakage
            raise RuntimeError(f"could not register config {model_type!r}: {exc}") from exc

    from transformers.conversion_mapping import register_checkpoint_conversion_mapping

    for model_type, factory in _MAPPINGS.items():
        register_checkpoint_conversion_mapping(model_type, factory(), overwrite=True)

    # The text wrapper nests `AutoModel.from_config(config.vision_config)`, so the
    # vision tower also needs a model class in the MODEL_MAPPING registry.
    from transformers import AutoModel
    from ..inkling2.modeling_inkling2 import Inkling2VisionModel

    AutoModel.register(Inkling2VisionConfig, Inkling2VisionModel, exist_ok=True)

    _REGISTERED = True
    return True


__all__ = ["register", "Inkling2LoopDequantizeExperts", "Inkling2UnpadVocab",
           "Inkling2LoopMergeMessageQueries", "Inkling2IndexOffsetWeightRename"]
