"""Unit tests for px_patches.inkling2_mini_px (no checkpoint required).

The real checkpoint is ~19.5 GB and needs an architecture absent from the
installed transformers, so the patch contract is pinned against a mock text
model that mirrors the structure the patch actually touches:

* ``config`` with the loop zone attributes,
* ``layers`` (ModuleList) so relay hooks have a real seam,
* a ``forward`` that records the ``loop_num_passes`` *visible during the call*.

That last part is the crux: loop allostasis only means anything if the value the
architecture reads mid-forward is the steered one, and if it is restored
afterwards.
"""

import torch
import torch.nn as nn
import pytest

from px_patches.inkling2_mini_px import loop_control
from px_patches.inkling2_mini_px.patch import (
    apply_px_patch,
    remove_px_patch,
    get_px_metrics,
    set_loop_alpha,
)
from px_patches.inkling2_mini_px.relay_inject import install_relay, remove_relay


# ─────────────────────────── fixtures ───────────────────────────

class _Cfg:
    def __init__(self, passes=3, start=6, end=18, layers=24):
        self.loop_num_passes = passes
        self.loop_layer_index_start = start
        self.loop_layer_index_end = end
        self.num_hidden_layers = layers
        self.hidden_size = 32
        self._name_or_path = "thinkingmachines/Inkling-2-Mini"


class _Layer(nn.Module):
    def forward(self, h, block_states=None, **kw):
        return h


class _TextModel(nn.Module):
    """Mock with the exact surface the patch resolves and mutates."""

    _px_allow_mock = True

    def __init__(self, passes=3, layers=24, start=6, end=18):
        super().__init__()
        self.config = _Cfg(passes, start, end, layers)
        self.layers = nn.ModuleList([_Layer() for _ in range(layers)])
        self.seen_passes = []

    def forward(self, h, cache=None, **kw):
        # what the real architecture does: read the pass count mid-forward
        self.seen_passes.append(self.config.loop_num_passes)
        return h


class _Wrapper(nn.Module):
    """Mirror Inkling2LoopForConditionalGeneration.model.language_model."""

    def __init__(self, text_model):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = text_model


@pytest.fixture
def text_model():
    return _TextModel()


@pytest.fixture
def model(text_model):
    return _Wrapper(text_model)


# ─────────────────── pure mapping (loop_control) ───────────────────

def test_alpha_zero_is_exact_noop():
    for base in (1, 2, 3, 4):
        assert loop_control.compute_loop_passes(base, 0.0, span=1) == base


def test_positive_alpha_adds_passes_negative_removes():
    # span=1, round-half-away-from-zero: |alpha| >= 0.5 is already a full step.
    assert loop_control.compute_loop_passes(3, +0.4, span=1) == 3
    assert loop_control.compute_loop_passes(3, +0.5, span=1) == 4
    assert loop_control.compute_loop_passes(3, -0.4, span=1) == 3
    assert loop_control.compute_loop_passes(3, -0.5, span=1) == 2


def test_mapping_is_symmetric_around_zero():
    for base, span in ((3, 1), (3, 2), (2, 1)):
        assert (loop_control.compute_loop_passes(base, +1.0, span=span)
                + loop_control.compute_loop_passes(base, -1.0, span=span)) == 2 * base


def test_passes_are_always_clamped_into_range():
    # base 3, span 9 can only really move within [1, 4]
    for alpha in (-1.0, -0.5, 0.0, 0.5, 1.0):
        p = loop_control.compute_loop_passes(3, alpha, span=9)
        assert 1 <= p <= 4


def test_nan_and_garbage_alpha_do_not_move_depth():
    assert loop_control.compute_loop_passes(3, float("nan")) == 3
    assert loop_control.compute_loop_passes(3, None) == 3
    assert loop_control.compute_loop_passes(3, "abc") == 3


def test_span_is_clamped_to_real_headroom():
    # resolve_span is deliberately *symmetric*: alpha must mean the same thing
    # in both directions, so the span is bounded by min(distance_down,
    # distance_up). base 3 in [1,4] -> min(2,1) = 1; base 2 -> min(1,2) = 1.
    assert loop_control.resolve_span(9, 3, 1, 4) == 1
    assert loop_control.resolve_span(9, 2, 1, 4) == 1
    # a genuinely symmetric window keeps its full width
    assert loop_control.resolve_span(9, 3, 1, 5) == 2


def test_degenerate_zone_has_zero_room():
    assert loop_control.resolve_span(5, 2, 2, 2) == 0


# ──────────────────────── prefill detection ────────────────────────

def test_prefill_detection():
    class _Cache:
        def __init__(self, n):
            self._n = n

        def get_seq_length(self):
            return self._n

    assert loop_control.is_prefill(None) is True
    assert loop_control.is_prefill(_Cache(0)) is True
    assert loop_control.is_prefill(_Cache(7)) is False


# ─────────────────────── patch installation ───────────────────────

def test_patch_makes_steered_passes_visible_mid_forward(model, text_model):
    apply_px_patch(model, loop_alpha=+1.0, loop_span=1, min_passes=1, max_passes=4)
    text_model(torch.zeros(1, 1, 4))
    assert text_model.seen_passes == [4], "architecture must read the steered depth"


def test_patch_restores_config_after_forward(model, text_model):
    apply_px_patch(model, loop_alpha=+1.0, loop_span=1)
    text_model(torch.zeros(1, 1, 4))
    # shared config object must not leak the mutation to other instances
    assert text_model.config.loop_num_passes == 3


def test_patch_restores_config_even_when_forward_raises(model, text_model):
    apply_px_patch(model, loop_alpha=+1.0, loop_span=1)

    def _boom(h, cache=None, **kw):
        raise RuntimeError("boom")

    text_model._px_base_forward = _boom
    text_model.forward = __import__("types").MethodType(
        __import__("px_patches.inkling2_mini_px.patch", fromlist=["x"])._make_wrapped_forward(
            text_model, _boom), text_model)
    with pytest.raises(RuntimeError):
        text_model(torch.zeros(1, 1, 4))
    assert text_model.config.loop_num_passes == 3


def test_prefill_locks_passes_and_decode_reuses_them(model, text_model):
    """The KV-cache offset depends on the pass count: it must not drift."""
    apply_px_patch(model, loop_alpha=+1.0, loop_span=1)

    class _Cache:
        def __init__(self, n):
            self._n = n

        def get_seq_length(self):
            return self._n

    text_model(torch.zeros(1, 4, 4), cache=_Cache(0))        # prefill
    text_model(torch.zeros(1, 1, 4), cache=_Cache(4))        # decode
    assert text_model.seen_passes == [4, 4]

    # changing alpha mid-decode must NOT change the locked depth
    set_loop_alpha(model, -1.0)
    text_model(torch.zeros(1, 1, 4), cache=_Cache(5))
    assert text_model.seen_passes == [4, 4, 4]


def test_alpha_change_takes_effect_at_next_prefill(model, text_model):
    apply_px_patch(model, loop_alpha=0.0, loop_span=1)
    text_model(torch.zeros(1, 1, 4))
    set_loop_alpha(model, -1.0)
    text_model(torch.zeros(1, 1, 4))
    assert text_model.seen_passes == [3, 2]


def test_set_loop_alpha_clamps(model, text_model):
    apply_px_patch(model)
    assert set_loop_alpha(model, 5.0) == 1.0
    assert set_loop_alpha(model, -5.0) == -1.0
    assert set_loop_alpha(model, float("nan")) == 0.0


def test_remove_px_patch_restores_pristine_forward(model, text_model):
    # NOTE: `obj.method is obj.method` is always False in Python (each access
    # builds a fresh bound-method object), so identity is the wrong invariant.
    # The real invariants are: no instance-level shadow is left behind, the
    # resolved underlying function is the original one, and behaviour is pristine.
    apply_px_patch(model, loop_alpha=+1.0)
    assert "forward" in text_model.__dict__, "patch must shadow forward on the instance"
    assert text_model.__dict__["forward"].__func__ is not _TextModel.forward

    remove_px_patch(model)

    assert "forward" not in text_model.__dict__, "no instance-level shadow may remain"
    assert text_model.forward.__func__ is _TextModel.forward
    assert not hasattr(text_model, "_px_config")
    text_model(torch.zeros(1, 1, 4))
    assert text_model.seen_passes == [3], "pristine depth must be restored"


def test_apply_is_idempotent(model, text_model):
    apply_px_patch(model, loop_alpha=+1.0)
    apply_px_patch(model, loop_alpha=-1.0)
    text_model(torch.zeros(1, 1, 4))
    assert text_model.seen_passes == [2], "second apply must not stack wrappers"


def test_patch_refuses_non_inkling_model():
    class _Other(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Cfg()
            self.layers = nn.ModuleList([_Layer()])

    with pytest.raises(TypeError, match="Inkling2Loop"):
        apply_px_patch(_Wrapper(_Other()))


def test_patch_refuses_config_without_loop_zone():
    class _BadCfg(_Cfg):
        def __init__(self):
            super().__init__()
            del self.loop_num_passes

    tm = _TextModel()
    tm.config = _BadCfg()
    with pytest.raises(AttributeError, match="loop zone"):
        apply_px_patch(_Wrapper(tm))


# ───────────────────────────── metrics ─────────────────────────────

def test_metrics_report_loop_and_relay_state(model):
    apply_px_patch(model, loop_alpha=+1.0, loop_span=1, min_passes=1, max_passes=4)
    model.model.language_model(torch.zeros(1, 1, 4))
    m = get_px_metrics(model)

    assert m["patched"] is True
    assert m["architecture"] == "inkling2_loop"
    assert m["loop"]["zone"] == [6, 18]
    assert m["loop"]["base_passes"] == 3
    assert m["loop"]["effective_passes"] == 4
    # 24 physical + (4-1) extra passes over 12 loop layers = 60
    assert m["loop"]["logical_depth"] == 24 + 3 * 12
    assert m["relay"]["active"] is False


def test_metrics_unpatched_model_is_safe(model):
    assert get_px_metrics(model)["patched"] is False


# ───────────────────────────── relay ─────────────────────────────

def test_relay_injects_on_decode_only(text_model):
    d = torch.ones(32) / (32 ** 0.5)
    install_relay(text_model, sign=+1, alpha_frac=0.5, layer=6, dwidth=(d, {"direction": "t"}))
    assert len(text_model._px_relay_handles) == 1

    layer = text_model.layers[6]

    # prefill (T>1): must pass through untouched
    h = torch.zeros(1, 3, 32)
    out = h
    for hook in layer._forward_hooks.values():
        r = hook(layer, (h,), h)
        out = h if r is None else r
    assert torch.allclose(h, torch.zeros(1, 3, 32))

    # decode (T=1): must add sign*alpha*||h||*d_unit
    h2 = torch.zeros(1, 1, 32)
    h2[0, 0, 0] = 1.0
    for hook in layer._forward_hooks.values():
        hook(layer, (h2,), h2)
    assert not torch.allclose(h2, torch.zeros(1, 1, 32))


def test_relay_sign_zero_is_inactive(text_model):
    install_relay(text_model, sign=0, alpha_frac=0.5, layer=6,
                  dwidth=(torch.ones(32), {}))
    assert getattr(text_model, "_px_relay_handles", None) in (None, [])
    assert getattr(text_model, "_px_relay_cfg", None) is None


def test_relay_remove_is_idempotent(text_model):
    install_relay(text_model, sign=+1, alpha_frac=0.5, layer=6,
                  dwidth=(torch.ones(32), {}))
    remove_relay(text_model)
    remove_relay(text_model)
    assert len(text_model.layers[6]._forward_hooks) == 0


def test_relay_clamps_out_of_range_layer(text_model):
    """Logical depth (48) exceeds physical layers (24): must clamp, not crash."""
    install_relay(text_model, sign=+1, alpha_frac=0.5, layer=40,
                  dwidth=(torch.ones(32), {}))
    assert text_model._px_relay_cfg["layer"] == 23
    assert text_model._px_relay_cfg["requested_layer"] == 40


def test_relay_handles_bare_tensor_output(text_model):
    """inkling2 decoder layers return a tensor, not a tuple."""
    install_relay(text_model, sign=+1, alpha_frac=1.0, layer=6,
                  dwidth=(torch.ones(32), {}))
    layer = text_model.layers[6]
    h = torch.ones(1, 1, 32)
    for hook in layer._forward_hooks.values():
        hook(layer, (h,), h)   # bare tensor return, must not raise
