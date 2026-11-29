"""Shared pure helpers for domain workload modules."""

from __future__ import annotations

from functools import partial
import numpy as np

from compilerinfra_bench import transfer_to_device

from ..exits import resolve_backend_device, v2_implementation_names
from ..implementations.v2_program import bind as bind_v2, resolve_variant_symbol
from ..model import Implementation, Workload
from ..providers import provider_implementations


def bf16_tensor(rng, shape, scale=1.0):
    import torch

    arr = rng.standard_normal(shape, dtype=np.float32) * scale
    return torch.from_numpy(arr).to(torch.bfloat16)


def f16_tensor(rng, shape, scale=1.0):
    import torch

    arr = (rng.standard_normal(shape, dtype=np.float32) * scale).astype(np.float16)
    return torch.from_numpy(arr)


def transfer_tensors(args, device):
    import torch

    moved = transfer_to_device(args, device)
    return tuple(
        x.contiguous() if isinstance(x, torch.Tensor) else x for x in moved
    )


def register_group7_domain(suite, *, factory: str, specs: dict[str, dict]):
    """Declaratively register domain workloads into SuiteRegistry with caller source lines."""
    v2_exits = v2_implementation_names()
    for name, cfg in specs.items():
        wname = "group7/" + name
        suite.register(
            name=wname,
            family=cfg["family"],
            factory=factory,
            argument=name,
            tags=(wname,),
            implementations=v2_exits,
            oracle=cfg["oracle"],
            default_baseline=cfg.get("default_baseline"),
            source_file=cfg["source_file"],
            source_line=cfg["source_line"],
        )


def build_group7_workload(
    name: str,
    *,
    specs: dict[str, dict],
    inputs_fn,
    oracle_fn,
    tolerance_fn=None,
) -> Workload:
    cfg = specs[name]
    wname = "group7/" + name

    def prepare_v2(impl, case, data, env):
        device = resolve_backend_device(env, impl, tags=(wname,))
        backend = impl.partition(":")[2]
        symbol = resolve_variant_symbol(wname, name, case=case, env=env, device=device)
        return bind_v2(symbol, backend, transfer_tensors(data, device), env, device)

    impls = provider_implementations(wname)
    for impl in v2_implementation_names():
        impls[impl] = Implementation(impl, partial(prepare_v2, impl))
    return Workload(
        wname,
        cfg["cases"](),
        partial(inputs_fn, name),
        impls,
        oracle=partial(oracle_fn, name),
        tolerance=tolerance_fn,
        family=cfg["family"],
        default_baseline=cfg.get("default_baseline"),
    )
