"""Vendored `inkling2` (text v2 + vision tower) sources.

Only needed by the multimodal wrapper; the PX patch itself is text-only.
See VENDOR.md.
"""

__all__ = ["Inkling2Config", "Inkling2TextConfig", "Inkling2VisionConfig"]


def __getattr__(name):
    from . import configuration_inkling2 as _c

    return getattr(_c, name)
