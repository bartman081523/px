"""loop_control.py — Loop-depth allostasis for Inkling-2-Mini.

WHY THIS SEAM
-------------
Inkling-2-Mini is *already* a looped transformer: physical layers
``[loop_layer_index_start, loop_layer_index_end)`` are executed
``loop_num_passes`` times per forward, with a learned message gate mixing the
previous pass's residual blocks into the current one. The text model reads
``config.loop_num_passes`` on every forward call, so recursion depth is a
first-class, weight-free control surface.

For a normal (non-looped) transformer the PX engine has to *implement* the
recursion loop itself (see ``gemma4_2b_px/patch.py::_px_forward``). Here that
would duplicate the architecture for no gain and risk silent divergence from
the checkpoint's own message-passing semantics. The honest, minimal effector is
therefore to *steer the existing loop depth* instead of re-implementing it.

CACHE SAFETY (hard constraint)
------------------------------
``Inkling2LoopTextModel.forward`` materialises KV cache layers for the loop
passes on the *first* pass only::

    if cache is not None and len(cache.layers) == config.num_hidden_layers:
        cache.layers += [deepcopy(l) for l in loop_cache[loop_start:loop_end]
                         * (config.loop_num_passes - 1)]

and then derives ``cache_offset`` from ``loop_num_passes`` for every subsequent
pass. Changing the pass count *after* that point desynchronises the cache
offsets. Consequently the pass count is **locked at prefill** and held constant
for the whole decode. This is enforced in ``patch.py``, not merely documented.
"""

from __future__ import annotations

DEFAULT_SPAN = 1
DEFAULT_MIN_PASSES = 1
DEFAULT_MAX_PASSES = 4


def resolve_span(span, base_passes: int, min_passes: int, max_passes: int) -> int:
    """Clamp ``span`` so the achievable window is valid.

    ``span`` is the number of extra passes reachable at ``|alpha| == 1``. A span
    larger than the distance to a bound is legal but useless, so it is clamped
    (not silently ignored) to keep ``alpha`` mapped onto the full real range.
    """
    base = int(base_passes)
    lo, hi = int(min_passes), int(max_passes)
    room = max(0, min(base - lo, hi - base))
    if span is None:
        span = DEFAULT_SPAN
    try:
        span = int(span)
    except (TypeError, ValueError):
        span = DEFAULT_SPAN
    return max(0, min(span, room))


def compute_loop_passes(
    base_passes: int,
    alpha: float,
    span: int = DEFAULT_SPAN,
    min_passes: int = DEFAULT_MIN_PASSES,
    max_passes: int = DEFAULT_MAX_PASSES,
) -> int:
    """Map a signed PX alpha in [-1, 1] onto an integer pass count.

    Convention (matches the PX relay): ``alpha > 0`` = wider / more recursion,
    ``alpha < 0`` = narrower / less recursion. ``alpha == 0`` reproduces the
    checkpoint's own depth exactly — the patch is a no-op at rest.
    """
    base = int(base_passes)
    lo, hi = int(min_passes), int(max_passes)
    base = max(lo, min(hi, base))

    try:
        a = float(alpha)
    except (TypeError, ValueError):
        a = 0.0
    if a != a:  # NaN
        a = 0.0
    a = max(-1.0, min(1.0, a))

    s = resolve_span(span, base, lo, hi)
    # round-half-away-from-zero keeps +/- symmetric (round() is banker's rounding)
    raw = a * s
    delta = int(raw + 0.5) if raw >= 0 else -int(-raw + 0.5)
    return max(lo, min(hi, base + delta))


def is_prefill(cache) -> bool:
    """True when ``cache`` carries no tokens yet (i.e. we are at prefill).

    Duck-typed on purpose: the patch must not import the architecture, and the
    caller may pass ``None`` (no cache) or a ``DynamicCache``.
    """
    if cache is None:
        return True
    getter = getattr(cache, "get_seq_length", None)
    if callable(getter):
        try:
            return int(getter() or 0) == 0
        except Exception:
            return True
    layers = getattr(cache, "layers", None)
    if layers is not None:
        try:
            return len(layers) == 0
        except TypeError:
            return True
    return True
