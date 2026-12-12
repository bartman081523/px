"""patch.py — PX patch for Thinking Machines `Inkling-2-Mini` (inkling2_loop).

DESIGN: STEER, DON'T RE-IMPLEMENT
---------------------------------
Every other PX patch in this repo (``gemma3_270m_px_baseline``,
``gemma4_2b_px``, ``minicpm5_1b_px``) re-implements the decoder stack in a
``_px_forward`` so it can own the recursion loop. That is the right move for a
*flat* transformer: the loop does not exist, so PX has to invent it.

``inkling2_loop`` already ships a loop, a learned message gate, block-attention
residuals, short convolutions, hybrid sliding/full attention and a 128-expert
MoE with softcapped routing. Re-implementing that stack would mean duplicating
~1900 lines of upstream modelling code and silently diverging from the
checkpoint's own semantics — a straight regression in fidelity for zero gain.

So this patch uses the two minimal, faithful effectors instead:

1. **Loop-depth allostasis** (``loop_control.py``): the recursion depth is a
   scalar the text model re-reads from ``config.loop_num_passes`` on every
   forward, and re-allocates cache layers from. Setting it is weight-free,
   exactly reversible, and provably a no-op at ``alpha == 0``. It is locked at
   prefill (see cache-safety note in ``loop_control``) so KV-cache offsets can
   never desynchronise.
2. **Relay injection** (``relay_inject.py``): the same forward-hook mechanism as
   Gemma4, so ``ManifoldRelayHook`` and the whole telemetry/report pipeline keep
   working unchanged.

Neither effector touches weights, so the base checkpoint stays bit-identical at
rest, which is the invariant the evaluation suite depends on.

HARDWARE REALITY
----------------
Two separate constraints, both handled explicitly:

1. **Architecture** — ``inkling2_loop`` is not in the installed ``transformers``
   (5.13.0) nor in PyPI 5.20.2. It is vendored at ``px_patches/vendor/`` (pinned
   upstream commit + compat shim + the mandatory checkpoint→module weight
   conversion mapping). ``model_manager`` calls ``registration.register()``
   before loading. See ``px_patches/VENDOR.md``.
2. **VRAM** — the published checkpoint is ~19.5 GB ``modelopt``/``NVFP4`` and
   cannot fit a 12 GB card. The loader checks ``min_vram_gb`` *before* touching
   weights and fails with an actionable message.

``apply_px_patch`` itself never loads weights, so it works on any already-loaded
Inkling model. See ``README.md`` for the deployment routes.
"""

from __future__ import annotations

import types

import torch

try:  # package-relative (normal path: imported as px_patches.inkling2_mini_px.patch)
    from . import loop_control
    from .relay_inject import install_relay, remove_relay, load_dwidth
except ImportError:  # flat import (model_manager puts px_patches on sys.path)
    import loop_control  # type: ignore
    from relay_inject import install_relay, remove_relay, load_dwidth  # type: ignore


PX_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
PX_MODEL_TYPE = "inkling2_conditional"

# Config attribute names on Inkling2LoopTextConfig — resolved defensively so a
# future rename degrades to a clear error instead of a silent mis-steer.
_LOOP_START_ATTRS = ("loop_layer_index_start", "core_start")
_LOOP_END_ATTRS = ("loop_layer_index_end", "core_end")
_LOOP_PASSES_ATTRS = ("loop_num_passes", "num_passes")


def _cfg_get(config, names, default=None):
    for name in names:
        if hasattr(config, name):
            return getattr(config, name)
    return default


def _cfg_set(config, names, value):
    for name in names:
        if hasattr(config, name):
            setattr(config, name, value)
            return name
    raise AttributeError(f"none of {names} present on {type(config).__name__}")


def _resolve_text_model(model):
    """Find the Inkling2LoopTextModel inside the wrapper nesting.

    ``Inkling2LoopForConditionalGeneration.model`` is an ``Inkling2LoopModel``
    whose ``.language_model`` is the text model. ``Inkling2LoopForCausalLM``
    exposes it as ``.model`` directly.
    """
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model
    inner = getattr(model, "model", None)
    if inner is not None:
        if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
            return inner.language_model
        if hasattr(inner, "layers"):
            return inner
    if hasattr(model, "layers"):
        return model
    candidates = [m for _, m in model.named_modules()
                  if hasattr(m, "layers") and hasattr(m, "embed_tokens")]
    if candidates:
        return max(candidates, key=lambda m: len(m.layers))
    raise AttributeError("could not locate Inkling2 text model (no `.layers`)")


def _assert_architecture_supported(text_model):
    """Refuse to patch a model that cannot actually run.

    Two independent preconditions, both cheap and both fatal if missing:
    the architecture module must be importable, and the loop zone must be
    discoverable on the config. Guessing here would produce a patch that looks
    installed but silently does nothing.
    """
    cls_name = type(text_model).__name__
    if "inkling2" not in cls_name.lower():
        # Allow duck-typed test doubles (they carry the marker attribute).
        if not getattr(text_model, "_px_allow_mock", False):
            raise TypeError(
                f"inkling2_mini_px expects an Inkling2Loop text model, got {cls_name!r}. "
                "For tests, set `_px_allow_mock = True` on the stub."
            )

    config = getattr(text_model, "config", None)
    passes = _cfg_get(config, _LOOP_PASSES_ATTRS)
    start = _cfg_get(config, _LOOP_START_ATTRS)
    end = _cfg_get(config, _LOOP_END_ATTRS)
    if passes is None or start is None or end is None:
        raise AttributeError(
            "Inkling2 text config lacks the loop zone "
            f"(passes={passes!r}, start={start!r}, end={end!r}); "
            "this is not an inkling2_loop checkpoint."
        )
    if int(end) <= int(start):
        raise ValueError(f"degenerate loop zone [{start}, {end})")
    return int(passes), int(start), int(end)


def set_loop_alpha(model, alpha: float) -> float:
    """Set the signed loop-depth allostasis value in [-1, 1]."""
    text_model = _resolve_text_model(model)
    cfg = getattr(text_model, "_px_config", None)
    if cfg is None:
        raise RuntimeError("PX patch not applied; call apply_px_patch first")
    alpha = float(alpha)
    if alpha != alpha:  # NaN
        alpha = 0.0
    alpha = max(-1.0, min(1.0, alpha))
    cfg["loop_alpha"] = alpha
    return alpha


def _compute_passes(text_model) -> int:
    cfg = text_model._px_config
    return loop_control.compute_loop_passes(
        base_passes=cfg["base_passes"],
        alpha=cfg.get("loop_alpha", 0.0),
        span=cfg.get("loop_span", loop_control.DEFAULT_SPAN),
        min_passes=cfg.get("min_passes", loop_control.DEFAULT_MIN_PASSES),
        max_passes=cfg.get("max_passes", loop_control.DEFAULT_MAX_PASSES),
    )


def _make_wrapped_forward(text_model, original_forward):
    """Wrap (never replace) the architecture's own forward.

    The warp does exactly three things and always unwinds:

    1. at prefill: decide the pass count from ``loop_alpha`` and *lock* it;
    2. at decode: reuse the locked count (KV-cache offsets depend on it);
    3. in ``finally``: restore ``config.loop_num_passes`` so the shared config
       object never retains a mutated value visible to another model instance.
    """

    def _px_forward(self, *args, **kwargs):
        cfg = self._px_config
        cache = kwargs.get("cache")
        if cache is None and "past_key_values" in kwargs:
            cache = kwargs.get("past_key_values")

        config = self.config
        previous = _cfg_get(config, _LOOP_PASSES_ATTRS)

        if loop_control.is_prefill(cache):
            passes = _compute_passes(self)
            self._px_locked_passes = passes
            self._px_last_phase = "prefill"
        else:
            passes = getattr(self, "_px_locked_passes", None)
            if passes is None:
                # Decode without a preceding patched prefill (external cache).
                passes = _compute_passes(self)
                self._px_locked_passes = passes
            self._px_last_phase = "decode"

        self._px_effective_passes = int(passes)
        self._px_record = {
            "loop_alpha": float(cfg.get("loop_alpha", 0.0)),
            "base_passes": int(cfg["base_passes"]),
            "effective_passes": int(passes),
            "logical_depth": int(cfg["num_hidden_layers"]
                                 + (int(passes) - 1) * cfg["num_loop_layers"]),
            "phase": self._px_last_phase,
            "relay_sign": float(cfg.get("relay_sign", 0.0)),
            "relay_alpha": float(cfg.get("relay_alpha", 0.0)),
        }

        _cfg_set(config, _LOOP_PASSES_ATTRS, int(passes))
        try:
            return original_forward(self, *args, **kwargs)
        finally:
            _cfg_set(config, _LOOP_PASSES_ATTRS, previous)

    return _px_forward


def apply_px_patch(
    model,
    recur_start=None,
    recur_end=None,
    routing_mode="adaptive",
    gamma=None,
    loop_span=None,
    min_passes=None,
    max_passes=None,
    loop_alpha=0.0,
    subjective_enabled=False,
    relay_sign=None,
    relay_alpha=None,
    relay_layer=None,
    **kwargs,
):
    """Install the PX engines on an ``inkling2_loop`` model. Idempotent."""
    text_model = _resolve_text_model(model)
    base_passes, loop_start, loop_end = _assert_architecture_supported(text_model)

    if getattr(text_model, "_px_config", None) is not None:
        remove_px_patch(model)

    config = text_model.config
    num_layers = int(getattr(config, "num_hidden_layers", len(text_model.layers)))
    num_loop_layers = loop_end - loop_start

    cfg = {
        # recursion zone: informational + used by the report, not re-executed
        "recur_start": int(recur_start if recur_start is not None else loop_start),
        "recur_end": int(recur_end if recur_end is not None else loop_end),
        "num_loop_layers": num_loop_layers,
        "num_hidden_layers": num_layers,
        "routing_mode": routing_mode,
        "gamma": gamma,
        "subjective_enabled": bool(subjective_enabled),
        # loop-depth allostasis
        "base_passes": base_passes,
        "loop_alpha": float(loop_alpha),
        "loop_span": loop_span if loop_span is not None else loop_control.DEFAULT_SPAN,
        "min_passes": (min_passes if min_passes is not None
                       else loop_control.DEFAULT_MIN_PASSES),
        "max_passes": (max_passes if max_passes is not None
                       else loop_control.DEFAULT_MAX_PASSES),
        # relay
        "relay_sign": float(relay_sign) if relay_sign is not None else 0.0,
        "relay_alpha": float(relay_alpha) if relay_alpha is not None else 0.0,
        "relay_layer": int(relay_layer) if relay_layer is not None else loop_start,
    }
    # Clamp span to the real headroom so alpha maps onto a reachable range.
    cfg["loop_span"] = loop_control.resolve_span(
        cfg["loop_span"], base_passes, cfg["min_passes"], cfg["max_passes"]
    )

    text_model._px_config = cfg
    # Store the *unbound* function, not `text_model.forward`: the latter is a
    # bound method, so calling `original_forward(self, *args)` would pass `self`
    # twice ("got multiple values for argument ...").
    _original = getattr(text_model.forward, "__func__", text_model.forward)
    text_model._px_base_forward = _original
    text_model.forward = types.MethodType(
        _make_wrapped_forward(text_model, _original), text_model
    )
    _name = getattr(config, "_name_or_path", None)
    text_model._px_hf_id = _name if isinstance(_name, str) and _name else PX_MODEL_ID

    if cfg["relay_sign"] != 0:
        install_relay(
            text_model,
            sign=cfg["relay_sign"],
            alpha_frac=cfg["relay_alpha"] or 0.35,
            layer=cfg["relay_layer"],
            dwidth=kwargs.get("relay_dwidth"),
        )

    print(
        f"[inkling2-px] patch active: loop zone L{loop_start}-L{loop_end - 1} "
        f"x{base_passes} (span {cfg['loop_span']}, {min_passes if min_passes is not None else loop_control.DEFAULT_MIN_PASSES}"
        f"..{max_passes if max_passes is not None else loop_control.DEFAULT_MAX_PASSES} passes), "
        f"alpha={cfg['loop_alpha']:+.2f}, relay={'on' if cfg['relay_sign'] else 'off'}"
    )
    return model


def remove_px_patch(model) -> None:
    """Restore the pristine architecture state. Idempotent."""
    try:
        text_model = _resolve_text_model(model)
    except AttributeError:
        return

    base = getattr(text_model, "_px_base_forward", None)
    if base is not None:
        # `forward` was shadowed at instance level by types.MethodType. Deleting
        # the instance entry restores the class-level descriptor lookup exactly,
        # which is the only true "pristine" state (re-assigning a bound method
        # would leave a permanent instance-level shadow behind).
        if "forward" in getattr(text_model, "__dict__", {}):
            try:
                del text_model.forward
            except Exception:
                text_model.forward = base

    remove_relay(text_model)

    for attr in ("_px_config", "_px_base_forward", "_px_locked_passes",
                 "_px_effective_passes", "_px_last_phase", "_px_record"):
        if hasattr(text_model, attr):
            try:
                delattr(text_model, attr)
            except Exception:
                pass
    print("[inkling2-px] patch removed.")


def get_px_metrics(model) -> dict:
    """Report PX state. Never raises — the server polls this."""
    try:
        text_model = _resolve_text_model(model)
    except Exception:
        return {"patched": False}

    cfg = getattr(text_model, "_px_config", None)
    if cfg is None:
        return {"patched": False}

    record = dict(getattr(text_model, "_px_record", {}) or {})
    relay_cfg = getattr(text_model, "_px_relay_cfg", None)
    relay_handles = getattr(text_model, "_px_relay_handles", None) or []

    return {
        "patched": True,
        "architecture": "inkling2_loop",
        "hf_id": getattr(text_model, "_px_hf_id", PX_MODEL_ID),
        "loop": {
            "zone": [cfg["recur_start"], cfg["recur_end"]],
            "num_loop_layers": cfg["num_loop_layers"],
            "base_passes": cfg["base_passes"],
            "loop_alpha": cfg.get("loop_alpha", 0.0),
            "loop_span": cfg.get("loop_span", 0),
            "effective_passes": record.get("effective_passes", cfg["base_passes"]),
            "logical_depth": record.get("logical_depth",
                                        cfg["num_hidden_layers"] + (cfg["base_passes"] - 1) * cfg["num_loop_layers"]),
            "phase": record.get("phase"),
            "active_hooks": len(relay_handles),
        },
        "relay": {
            "active": bool(relay_handles),
            "sign": cfg.get("relay_sign", 0.0),
            "alpha_frac": cfg.get("relay_alpha", 0.0),
            "layer": relay_cfg.get("layer") if relay_cfg else cfg.get("relay_layer"),
            "direction": relay_cfg.get("direction") if relay_cfg else None,
        },
        "telemetry": getattr(text_model, "_px_telemetry_summary", {}) or {},
        "cognitive_signature": record,
        "subjective": cfg.get("subjective_enabled", False),
    }
