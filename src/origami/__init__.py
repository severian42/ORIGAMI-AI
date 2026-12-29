"""ORIGAMI · Bounded recursive self-improvement on local models.

Start with origami.api. The full historical import surface is resolved on demand.
"""

from importlib import import_module

from ._exports import EXPORTS as _EXPORTS

# These two functions share names with submodules. Keep their original bindings.
from .geometry import geometry
from .xray import xray

__version__ = "11.3.0"
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, symbol = _EXPORTS[name]
    value = getattr(import_module("." + module, __name__), symbol)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
