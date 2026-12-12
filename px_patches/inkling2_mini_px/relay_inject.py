"""relay_inject.py — PX relay for Inkling-2-Mini (forward-hook only).

Same contract as ``gemma4_2b_px/relay_inject.py`` so the server-side
``ManifoldRelayHook`` can install it unchanged:

    install_relay(text_model, sign=..., alpha_frac=..., layer=..., dwidth=...)
    remove_relay(text_model)
    load_dwidth(text_model)

Differences forced by the architecture:

* Decoder layers in ``inkling2_loop`` return a **bare tensor**, not a tuple.
  The hook reads ``o[0] if isinstance(o, (tuple, list)) else o``.
* The layer call signature takes ``block_states`` as the second positional
  argument. A forward hook is agnostic to that, which is why the relay is
  implemented as a hook and not as a re-implemented ``_px_forward``.
* Loop layers are executed ``loop_num_passes`` times per token, so the hook
  fires more than once per generated position. Injection is therefore *stateless
  and idempotent per call*: it always adds ``sign * alpha_frac * ||h|| * d_unit``
  to the current last position, never accumulates.

Prefill semantics are inherited verbatim from the Gemma4 relay: while
``seq_len > 1`` the prompt is not steered, only per-token decode steps. That
keeps the measured PX telemetry comparable across model families.
"""

from __future__ import annotations

import json
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

# hf_id_safe -> (dwidth_np unit, metadata dict) or None
_DWIDTH_CACHE: dict[str, object] = {}


def _relay_dir() -> str:
    env = os.environ.get("PX_RELAY_DIR")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, "..", "..", "px_manifolds"))


def _safe(hf_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(hf_id))


def _find_hf_id(text_model) -> str | None:
    cached = getattr(text_model, "_px_hf_id", None)
    if cached:
        return cached
    cand = getattr(getattr(text_model, "config", None), "_name_or_path", None)
    if isinstance(cand, str) and cand:
        text_model._px_hf_id = cand
        return cand
    return None


def load_dwidth(text_model):
    """Load the relay direction artefact for this model, if one exists.

    Returns ``(np.ndarray unit-normed, metadata)`` or ``None``. A missing
    artefact is normal: the relay then stays inactive while the rest of the PX
    engine (loop allostasis, telemetry) continues to run.
    """
    hf_id = _find_hf_id(text_model)
    if not hf_id:
        return None
    safe_id = _safe(hf_id)
    if safe_id in _DWIDTH_CACHE:
        return _DWIDTH_CACHE[safe_id]

    path = os.path.join(_relay_dir(), f"{safe_id}_relay_dwidth.json")
    if not os.path.exists(path):
        _DWIDTH_CACHE[safe_id] = None
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        vec = np.asarray(payload["dwidth"], dtype=np.float32).reshape(-1)
        meta = {k: v for k, v in payload.items() if k != "dwidth"}
        norm = float(np.linalg.norm(vec))
        if vec.size == 0 or norm < 1e-9:
            _DWIDTH_CACHE[safe_id] = None
            return None
        _DWIDTH_CACHE[safe_id] = (vec / norm, meta)
        return _DWIDTH_CACHE[safe_id]
    except Exception as exc:  # corrupt artefact must not kill the engine
        print(f"[inkling2-px-relay] failed to load {path}: {exc} -> relay inactive")
        _DWIDTH_CACHE[safe_id] = None
        return None


def _resolve_layer(text_model, layer: int) -> int:
    layers = getattr(text_model, "layers", None)
    if layers is None:
        raise AttributeError("text_model has no `.layers`")
    n = len(layers)
    if n == 0:
        raise IndexError("text_model.layers is empty")
    # Clamp into range: for inkling2 the logical depth (24 physical + 2 extra
    # loop passes over 12 layers = 48) exceeds the physical layer count, so a
    # relay layer registered for gemma-style models can be out of bounds here.
    return max(0, min(int(layer), n - 1))


def install_relay(text_model, *, sign, alpha_frac, layer, dwidth=None):
    """Install the PX relay forward hook. Idempotent; ``sign=0`` removes it."""
    remove_relay(text_model)

    if int(sign) == 0:
        print("[inkling2-px-relay] sign=0 -> relay inactive")
        return
    if dwidth is None:
        dwidth = load_dwidth(text_model)
    if dwidth is None:
        print("[inkling2-px-relay] no d_width artefact -> relay inactive")
        return

    dwidth_np, meta = dwidth
    d_unit = torch.tensor(np.asarray(dwidth_np, dtype=np.float32))
    sign_f = float(sign)
    alpha_f = float(alpha_frac)

    try:
        layer_idx = _resolve_layer(text_model, layer)
    except (IndexError, AttributeError) as exc:
        print(f"[inkling2-px-relay] cannot hook layer {layer}: {exc} -> relay inactive")
        return

    text_model._px_telemetry_history = []
    text_model._px_telemetry_summary = {}
    text_model._px_prev_lp = None
    text_model._px_first_lp = None
    text_model._px_geom_tracker = getattr(text_model, "_px_geom_tracker", None)

    def _hook(_m, _i, o):
        h = o[0] if isinstance(o, (tuple, list)) else o
        if not torch.is_tensor(h) or h.dim() != 3:
            return
        with torch.no_grad():
            t0 = time.perf_counter()
            lp = h[:, -1, :]
            nrm = float(lp.float().norm().item())
            if nrm < 1e-6:
                return

            x = lp[0].float()
            mean_x = torch.mean(x)
            var_x = torch.var(x, unbiased=False)
            kurt = float((torch.mean((x - mean_x) ** 4) / (var_x ** 2) - 3.0).item()) if var_x > 1e-8 else 0.0

            prev_lp = getattr(text_model, "_px_prev_lp", None)
            phi_step = float(F.cosine_similarity(lp[0:1].float(), prev_lp.float()).item()) if prev_lp is not None else 1.0
            text_model._px_prev_lp = lp[0:1].detach().clone()

            first_lp = getattr(text_model, "_px_first_lp", None)
            if first_lp is None:
                text_model._px_first_lp = lp[0:1].detach().clone()
                dist_step = 0.0
            else:
                dist_step = float(torch.norm(lp[0:1].float() - first_lp.float()).item())

            # Only steer decode steps, never the prompt (gemma4 parity).
            if h.shape[1] > 1:
                lat_ms = (time.perf_counter() - t0) * 1000.0
                text_model._px_telemetry_history.append({
                    "phase": "prefill",
                    "phi": round(phi_step, 4),
                    "kurtosis": round(kurt, 4),
                    "distance": round(dist_step, 4),
                    "latency_ms": round(lat_ms, 3),
                })
                return

            inj = torch.empty_like(lp, dtype=h.dtype, device=h.device)
            inj.copy_((sign_f * alpha_f * nrm) * d_unit.to(h.device, dtype=h.dtype))
            h[:, -1, :] = lp + inj

            geo = getattr(text_model, "_px_geom_tracker", None)
            if geo is not None:
                try:
                    geo.record_step(lp.float(), (lp + inj).float(), inj.float(), alpha_f)
                except Exception:
                    pass

            lat_ms = (time.perf_counter() - t0) * 1000.0
            text_model._px_telemetry_history.append({
                "phase": "decode",
                "phi": round(phi_step, 4),
                "kurtosis": round(kurt, 4),
                "distance": round(dist_step, 4),
                "latency_ms": round(lat_ms, 3),
            })

            hist = text_model._px_telemetry_history
            phis = [r["phi"] for r in hist]
            kurts = [r["kurtosis"] for r in hist]
            lats = [r["latency_ms"] for r in hist]
            text_model._px_telemetry_summary = {
                "phi": round(float(np.mean(phis)), 4) if phis else 1.0,
                "kurtosis": round(float(np.mean(kurts)), 4) if kurts else 0.0,
                "emancipation_trajectory": [r["distance"] for r in hist],
                "exact_latency_ms": round(float(np.mean(lats)), 3) if lats else 0.0,
                "steps": len(hist),
            }

    handle = text_model.layers[layer_idx].register_forward_hook(_hook)
    text_model._px_relay_handles = [handle]
    text_model._px_relay_cfg = {
        "sign": sign_f,
        "alpha_frac": alpha_f,
        "layer": layer_idx,
        "requested_layer": int(layer),
        "hf_id": _find_hf_id(text_model) or "?",
        "direction": meta.get("direction", "?"),
    }
    print(
        f"[inkling2-px-relay] ACTIVE sign={sign_f:+.1f} alpha_frac={alpha_f} "
        f"L{layer_idx} hf={text_model._px_relay_cfg['hf_id']} "
        f"dir={text_model._px_relay_cfg['direction']}"
    )


def remove_relay(text_model):
    """Remove all relay hooks. Best-effort and idempotent."""
    for h in getattr(text_model, "_px_relay_handles", None) or []:
        try:
            h.remove()
        except Exception:
            pass
    for attr in ("_px_relay_handles", "_px_relay_cfg", "_px_prev_lp", "_px_first_lp",
                 "_px_geom_tracker"):
        if hasattr(text_model, attr):
            try:
                delattr(text_model, attr)
            except Exception:
                pass
