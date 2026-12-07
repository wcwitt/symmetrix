"""Compatibility alias for the wheel's default native architecture."""

from ._architectures import load_native


_native = load_native()
__version__ = _native.__version__
__all__ = [
    name
    for name in vars(_native)
    if not (name.startswith("__") and name.endswith("__"))
]
globals().update({name: getattr(_native, name) for name in __all__})
