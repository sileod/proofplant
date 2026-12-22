"""Deprecated compatibility shim aliasing `semforge` (and `semforge.*`) to `proofplant`."""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import warnings

_OLD = "semforge"
_NEW = "proofplant"


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target_name: str):
        self._target_name = target_name

    def create_module(self, spec):
        target = importlib.import_module(self._target_name)
        sys.modules[spec.name] = target
        return target

    def exec_module(self, module):
        pass


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == _OLD or fullname.startswith(f"{_OLD}."):
            mapped = _NEW + fullname[len(_OLD):]
            try:
                real = importlib.util.find_spec(mapped)
            except ModuleNotFoundError:
                return None
            if real is None:
                return None
            return importlib.machinery.ModuleSpec(
                fullname,
                _AliasLoader(mapped),
                origin=real.origin,
                is_package=real.submodule_search_locations is not None,
            )
        return None


warnings.warn(
    f"The '{_OLD}' package has been renamed to '{_NEW}'; update imports to '{_NEW}'.",
    DeprecationWarning,
    stacklevel=2,
)

if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())

_target = importlib.import_module(_NEW)
sys.modules[__name__] = _target
