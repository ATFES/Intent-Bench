"""Declaration-only workload registration backed by compilerinfra_bench.SuiteRegistry."""

from __future__ import annotations

from functools import cache
import importlib
import pkgutil

from compilerinfra_bench import SuiteRegistry

from . import catalog as corpus_catalog
from . import workloads as workloads_pkg
from .exits import _BASELINE_DEVICE_KINDS
from .loading import load


@cache
def workloads() -> SuiteRegistry:
    suite = SuiteRegistry(loader=load, baseline_device_kinds=_BASELINE_DEVICE_KINDS)
    corpus_catalog.register(suite)
    for mod_info in sorted(pkgutil.iter_modules(workloads_pkg.__path__), key=lambda m: m.name):
        if mod_info.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{workloads_pkg.__name__}.{mod_info.name}")
        reg_fn = getattr(mod, "register", None)
        if callable(reg_fn):
            reg_fn(suite)
    return suite
