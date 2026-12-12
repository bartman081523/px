"""Vendored `inkling2_loop` architecture for `thinkingmachines/Inkling-2-Mini`.

Pinned upstream sources + a 6-symbol compatibility shim, because the installed
``transformers`` (5.13.0) predates this architecture. See ``VENDOR.md``.

Imports are deliberately lazy: ``config`` never needs torch, and ``modeling``
pulls the full model stack. Callers that only want the config class should not
pay the modelling import cost.
"""

__all__ = [
    "Inkling2LoopConfig",
    "Inkling2LoopTextConfig",
    "register",
]


def __getattr__(name):
    if name in ("Inkling2LoopConfig", "Inkling2LoopTextConfig"):
        from . import configuration_inkling2_loop as _c

        return getattr(_c, name)
    if name == "register":
        from .registration import register

        return register
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
