"""Shared pure helpers for domain workload modules."""

from __future__ import annotations

from functools import partial
import numpy as np

from ..exits import resolve_backend_device, v2_implementation_names
from ..implementations.prepared import attach_device_timer
from ..implementations.v2_program import bind as bind_v2
from ..model import Implementation, Workload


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

    if device.startswith("mlu:"):
        import torch_mlu  # noqa: F401
    return tuple(
        x.to(device).contiguous() if isinstance(x, torch.Tensor) else x for x in args
    )


def register_group7_domain(suite, *, factory: str, specs: dict[str, dict]):
    """Declaratively register domain workloads into SuiteRegistry with caller source lines."""
    from ..references.aten_rows import registrations as aten_rows

    v2_exits = v2_implementation_names()
    for name, cfg in specs.items():
        wname = "group7/" + name
        aten_extra = list(aten_rows(wname).keys())
        suite.register(
            name=wname,
            family=cfg["family"],
            factory=factory,
            argument=name,
            implementations=[*cfg["baselines"], *aten_extra, *v2_exits],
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
    prepare_baseline_fn,
    tolerance_fn=None,
) -> Workload:
    cfg = specs[name]
    wname = "group7/" + name

    def prepare(impl, case, data, env):
        device = resolve_backend_device(env, impl)
        if impl.startswith("intent-v2:"):
            backend = impl.partition(":")[2]
            return bind_v2(name, backend, transfer_tensors(data, device), env, device)
        return attach_device_timer(prepare_baseline_fn(name, impl, case, data, env, device))

    impls = {
        impl: Implementation(impl, partial(prepare, impl))
        for impl in (*cfg["baselines"], *v2_implementation_names())
    }
    from ..references.aten_rows import registrations as aten_rows

    impls.update(aten_rows(wname))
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
