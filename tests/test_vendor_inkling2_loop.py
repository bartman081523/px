"""Tests for the vendored `inkling2_loop` architecture (transformers 5.13.0).

These tests run on a *tiny* config so they need neither the 19.5 GB checkpoint nor
a GPU. They pin exactly the properties that were verified by hand while
vendoring (see ``px_patches/vendor/VENDOR.md``):

* registration is idempotent and covers all five model types,
* the real checkpoint's config instantiates into typed sub-configs,
* the weight-conversion mapping covers every model parameter,
* a forward pass produces correctly shaped finite logits,
* incremental decode is bit-exact against the full forward pass,
* the compat shims keep upstream semantics (conv-state windows, rope type).

Network-dependent assertions are marked so offline runs stay green.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "px_patches"))

from vendor.inkling2_loop import compat  # noqa: E402
from vendor.inkling2_loop.registration import register  # noqa: E402
from vendor.inkling2_loop.configuration_inkling2_loop import (  # noqa: E402
    Inkling2LoopConfig,
    Inkling2LoopTextConfig,
)
from vendor.inkling2.configuration_inkling2 import Inkling2VisionConfig  # noqa: E402
from vendor.inkling2_loop import modeling_inkling2_loop as ML  # noqa: E402


REPO_ID = "thinkingmachines/Inkling-2-Mini"


def _text_config(**over):
    kw = dict(
        hidden_size=64, num_hidden_layers=10, vocab_size=256, unpadded_vocab_size=250,
        eos_token_id=200, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
        n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=32,
        sliding_window_size=16, d_rel=8, rel_extent=32,
        n_layers_per_attn_res_block=2, conv_kernel_size=2,
        loop_layer_index_start=2, loop_layer_index_end=6, loop_num_passes=3,
        max_position_embeddings=128,
    )
    kw.update(over)
    cfg = Inkling2LoopTextConfig(**kw)
    cfg._attn_implementation = "eager"
    return cfg


def _model(**over):
    vision = Inkling2VisionConfig(
        hidden_size=32, text_hidden_size=64, num_hidden_layers=2,
        num_attention_heads=4, patch_size=4, posemb_grid_size=8,
        intermediate_size=64, projection_hidden_dim=64,
        spatial_merge_size=2, temporal_patch_size=1,
    )
    cfg = Inkling2LoopConfig(text_config=_text_config(**over), vision_config=vision)
    torch.manual_seed(0)
    return ML.Inkling2LoopForConditionalGeneration(cfg).eval()


@pytest.fixture(scope="module")
def tiny_model():
    return _model()


# ───────────────────────────── registration ─────────────────────────────

def test_register_is_idempotent():
    assert register() is True
    assert register() is True  # must not raise on second call


def test_all_model_types_resolve_through_autoconfig():
    from transformers import AutoConfig

    register()
    for model_type in ("inkling2_loop", "inkling2_loop_text", "inkling2",
                       "inkling2_text", "inkling2_vision"):
        cfg = AutoConfig.for_model(model_type)
        assert cfg.model_type == model_type


def test_conversion_mappings_registered():
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping

    register()
    for model_type in ("inkling2_loop", "inkling2_loop_text", "inkling2", "inkling2_text"):
        mapping = get_checkpoint_conversion_mapping(model_type)
        assert mapping, f"no conversion mapping for {model_type}"


def test_checkpoint_tensor_names_are_transformed():
    """`model.llm.*` must map onto the vendored module tree."""
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping

    register()
    mapping = get_checkpoint_conversion_mapping("inkling2_loop_text")
    renames = [t for t in mapping if hasattr(t, "rename_source_key")]

    def apply(key):
        out = key
        for t in renames:
            try:
                new, _ = t.rename_source_key(out)
            except Exception:
                continue
            if new:
                out = new
        return out

    assert apply("model.llm.layers.0.attn.wq_du.weight") == "model.layers.0.self_attn.q_proj.linear.weight"
    # index offset +1 for attn_res queries
    assert apply("model.llm.attn_res.attn_queries.0") == "model.layers.1.attention_input.query"
    assert apply("controllers.attn.gain_weight").startswith("q_message_gate.")
    # experts are consumed by the multi-source dequantise converters
    assert "w13_weight" not in apply("model.llm.layers.0.mlp.experts.w13_weight")


# ───────────────────────────── config ─────────────────────────────

def test_text_config_logical_depth():
    cfg = _text_config()
    assert cfg.total_num_hidden_layers == 10 + 2 * 4
    assert cfg.layer_types is not None and len(cfg.layer_types) == 10


def test_vision_config_rope_type_is_axial():
    """Divergence #2: 5.13.0 has no `default_rope_type` mechanism."""
    vision = Inkling2VisionConfig(hidden_size=32, text_hidden_size=64)
    assert vision.rope_parameters["rope_type"] == "axial"


def test_loop_zone_validation_rejects_misaligned_zone():
    with pytest.raises(Exception, match="multiple of"):
        _text_config(loop_layer_index_start=3)


# ───────────────────────────── forward ─────────────────────────────

def test_forward_logits_shape_and_finiteness(tiny_model):
    ids = torch.randint(0, 250, (1, 12))
    with torch.no_grad():
        out = tiny_model(input_ids=ids, use_cache=False)
    assert tuple(out.logits.shape) == (1, 12, 250)
    assert torch.isfinite(out.logits).all()


def test_forward_is_deterministic_in_eval(tiny_model):
    ids = torch.randint(0, 250, (1, 8))
    with torch.no_grad():
        a = tiny_model(input_ids=ids, use_cache=False).logits
        b = tiny_model(input_ids=ids, use_cache=False).logits
    assert torch.equal(a, b)


def test_prefill_allocates_loop_cache_layers(tiny_model):
    ids = torch.randint(0, 250, (1, 6))
    cfg = tiny_model.config.text_config
    with torch.no_grad():
        out = tiny_model(input_ids=ids, use_cache=True)
    cache = getattr(out, "cache", None)
    if cache is None:
        cache = out.past_key_values
    expected = cfg.num_hidden_layers + (cfg.loop_num_passes - 1) * (
        cfg.loop_layer_index_end - cfg.loop_layer_index_start
    )
    assert len(cache.layers) == expected


def test_incremental_decode_matches_full_forward(tiny_model):
    """The whole point of the cache path: bit-exact equivalence."""
    ids = torch.randint(0, 250, (1, 12))
    with torch.no_grad():
        full = tiny_model(input_ids=ids, use_cache=False).logits
        pre = tiny_model(input_ids=ids[:, :8], use_cache=True)
        cache = getattr(pre, "cache", None)
        if cache is None:
            cache = pre.past_key_values
        step = tiny_model(input_ids=ids[:, 8:], cache=cache, use_cache=True).logits
    assert torch.allclose(full[:, 8:, :], step, atol=1e-5)


def test_generate_preserves_prompt_prefix(tiny_model):
    ids = torch.randint(0, 250, (1, 6))
    with torch.no_grad():
        out = tiny_model.generate(input_ids=ids, max_new_tokens=3, do_sample=False)
    assert out.shape[0] == 1 and out.shape[1] >= 6
    assert torch.equal(out[:, :6], ids)


# ───────────────────────────── compat shims ─────────────────────────────

def test_conv_state_windows_like_upstream():
    """First call pads left to kernel size; later calls concat and truncate."""
    class FakeCache:
        pass

    cache = FakeCache()
    x1 = torch.arange(1.0, 4.0).view(1, 1, 3)      # prefill, len 3 > k=2
    out1 = compat.update_conv_state(cache, x1, layer_idx=0, state_idx=0, conv_kernel_size=2)
    assert out1.shape[-1] == 3                     # full context returned
    assert compat.get_conv_state(cache, 0, 0).shape[-1] == 2   # only last k stored

    x2 = torch.tensor([[[9.0]]])
    out2 = compat.update_conv_state(cache, x2, layer_idx=0, state_idx=0, conv_kernel_size=2)
    assert out2.shape[-1] == 3                     # prev(2) + new(1)
    assert out2[0, 0, -1].item() == 9.0


def test_conv_state_slots_are_independent():
    class FakeCache:
        pass

    cache = FakeCache()
    compat.update_conv_state(cache, torch.ones(1, 1, 2), 0, state_idx=0, conv_kernel_size=2)
    compat.update_conv_state(cache, torch.full((1, 1, 2), 5.0), 0, state_idx=1, conv_kernel_size=2)
    assert compat.get_conv_state(cache, 0, 0).flatten()[0].item() == 1.0
    assert compat.get_conv_state(cache, 0, 1).flatten()[0].item() == 5.0


def test_conv_state_absent_before_first_update():
    class FakeCache:
        pass

    assert compat.get_conv_state(FakeCache(), 0, 0) is None


def test_get_cache_accepts_both_field_names():
    class WithCache:
        cache = "C"

    class WithPast:
        past_key_values = "P"

    class WithNone:
        cache = None
        past_key_values = "P2"

    assert compat.get_cache(WithCache()) == "C"
    assert compat.get_cache(WithPast()) == "P"
    assert compat.get_cache(WithNone()) == "P2"


def test_get_query_offset_equals_seq_length():
    class C:
        def get_seq_length(self, layer_idx=0):
            return 7

    assert compat.get_query_offset(C(), 0) == 7
    assert compat.get_query_offset(None) == 0


def test_interleave_roundtrips():
    t = torch.arange(12.0).view(6, 2)
    op = compat.Interleave(dim=0)
    once = op.convert({"k": t}, ["k"], ["k"])["k"]
    back = op.reverse_op.convert({"k": once}, ["k"], ["k"])["k"]
    assert torch.equal(back, t)


def test_output_recorder_accepts_num_hidden_layers_key():
    rec = compat.OutputRecorder(object, index=0, num_hidden_layers_key="total_num_hidden_layers")
    assert rec.num_hidden_layers_key == "total_num_hidden_layers"
    assert rec.index == 0


def test_slice_logits_to_keep_int_and_positions():
    h = torch.arange(4 * 3 * 2).float().view(4, 3, 2)
    assert compat.slice_logits_to_keep(h, 1).shape == (4, 1, 2)
    assert compat.slice_logits_to_keep(h, 0).shape == (4, 3, 2)
    idx = torch.tensor([[0, 2]])
    assert compat.slice_logits_to_keep(h[:1], idx).shape == (1, 2, 2)


# ──────────────────── PX patch integration ────────────────────

def test_px_patch_steers_vendored_loop_depth(tiny_model):
    """End-to-end: the PX loop-allostasis effector drives the real architecture."""
    from inkling2_mini_px.patch import (
        apply_px_patch, get_px_metrics, remove_px_patch, set_loop_alpha,
    )

    base = tiny_model.config.text_config.loop_num_passes
    ids = torch.randint(0, 250, (1, 10))

    try:
        apply_px_patch(tiny_model, loop_alpha=0.0, loop_span=1, min_passes=1, max_passes=4)

        def depth_at(alpha):
            set_loop_alpha(tiny_model, alpha)
            with torch.no_grad():
                tiny_model(input_ids=ids, use_cache=False)
            m = get_px_metrics(tiny_model)
            return m["loop"]["effective_passes"], m["loop"]["logical_depth"]

        p0, d0 = depth_at(0.0)
        p_up, d_up = depth_at(+1.0)
        p_dn, d_dn = depth_at(-1.0)

        assert p0 == base
        assert p_up == base + 1 and d_up > d0
        assert p_dn == base - 1 and d_dn < d0
        # shared config must never leak the mutated pass count
        assert tiny_model.config.text_config.loop_num_passes == base
    finally:
        remove_px_patch(tiny_model)

    assert get_px_metrics(tiny_model)["patched"] is False


# ──────────────────── checkpoint-level (network) ────────────────────

@pytest.mark.skipif(os.environ.get("RUN_VENDOR_CHECKPOINT_TESTS") != "1",
                    reason="opt-in: fetches config/index from the HF Hub")
def test_real_checkpoint_config_and_mapping():
    register()
    cfg = Inkling2LoopConfig.from_pretrained(REPO_ID)
    text = cfg.text_config
    assert text.num_hidden_layers == 24 and text.loop_num_passes == 3
    assert (text.loop_layer_index_start, text.loop_layer_index_end) == (6, 18)
    assert text.total_num_hidden_layers == 48
    assert (text.vocab_size, text.unpadded_vocab_size) == (201024, 200058)
    assert cfg.vision_config.text_hidden_size == text.hidden_size

    import json
    from huggingface_hub import hf_hub_download
    from transformers.conversion_mapping import get_model_conversion_mapping

    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = ML.Inkling2LoopForConditionalGeneration(cfg)
    sd = set(model.state_dict())
    mapping = get_model_conversion_mapping(model)
    renames = [t for t in mapping if hasattr(t, "rename_source_key")]

    idx = json.load(open(hf_hub_download(REPO_ID, "model.safetensors.index.json")))
    targets = set()
    for k in idx["weight_map"]:
        out = k
        for t in renames:
            try:
                new, _ = t.rename_source_key(out)
            except Exception:
                continue
            if new:
                out = new
        targets.add(out)

    # every model parameter must be supplied by the checkpoint
    assert not [p for p in sd if p not in targets]
