"""Shared pure helpers for domain workload modules."""

from __future__ import annotations

from functools import partial
import sys
from typing import Sequence
import numpy as np

from compilerinfra_bench import transfer_to_device

from ..exits import resolve_backend_device, v2_implementation_names
from ..implementations.v2_program import (
    bind as bind_v2,
    bind_definition,
    resolve_variant_symbol,
)
from ..model import Implementation, Workload
from ..providers import provider_implementations


def domain_spec(
    *,
    family: str,
    oracle: str,
    cases,
    workload_id: str | None = None,
    v2_symbol: str | None = None,
    v2_definition=None,
    v2_args=None,
    v2_exits: Sequence[str] | None = None,
    cpu_check=None,
    torch_oracle: bool = True,
    tags: Sequence[str] = (),
    default_baseline: str | None = None,
) -> dict:
    frame = sys._getframe(1)
    return {
        "family": family,
        "oracle": oracle,
        "cases": cases,
        "workload_id": workload_id,
        "v2_symbol": v2_symbol,
        "v2_definition": v2_definition,
        "v2_args": v2_args,
        "v2_exits": tuple(v2_exits) if v2_exits is not None else None,
        "cpu_check": cpu_check,
        "torch_oracle": torch_oracle,
        "tags": tuple(tags),
        "default_baseline": default_baseline,
        "source_file": frame.f_code.co_filename,
        "source_line": frame.f_lineno,
    }


def has_torch() -> bool:
    from importlib.util import find_spec

    try:
        return find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


def wrap_array(arr: np.ndarray):
    arr = np.ascontiguousarray(arr)
    if has_torch():
        import torch

        return torch.from_numpy(arr)
    return arr


def to_torch_data(data):
    import torch

    def conv(x):
        if not isinstance(x, np.ndarray):
            return x
        c = np.ascontiguousarray(x)
        if c.dtype.name == "bfloat16":
            return torch.from_numpy(c.view(np.uint16)).view(torch.bfloat16).clone()
        return torch.from_numpy(c)

    if isinstance(data, tuple):
        return tuple(conv(v) for v in data)
    if isinstance(data, list):
        return [conv(v) for v in data]
    return conv(data)


def bf16_tensor(rng, shape, scale=1.0, bias=0.0):
    arr = rng.standard_normal(shape, dtype=np.float32) * scale
    if has_torch():
        import torch

        t = torch.from_numpy(arr).to(torch.bfloat16)
        return t + bias if bias else t
    import ml_dtypes

    out = np.ascontiguousarray(arr.astype(ml_dtypes.bfloat16))
    return np.ascontiguousarray(out + ml_dtypes.bfloat16(bias)) if bias else out


def f16_tensor(rng, shape, scale=1.0):
    arr = (rng.standard_normal(shape, dtype=np.float32) * scale).astype(np.float16)
    return wrap_array(arr)


def transfer_tensors(args, device):
    if device == "cpu" and not has_torch():
        return tuple(
            np.ascontiguousarray(x) if isinstance(x, np.ndarray) else x for x in args
        )
    import torch

    moved = transfer_to_device(to_torch_data(args), device)
    return tuple(
        x.contiguous() if isinstance(x, torch.Tensor) else x for x in moved
    )


def _select_v2_exits(cfg: dict, all_v2_exits: list[str]) -> list[str]:
    allowed = cfg.get("v2_exits")
    if allowed is None:
        return list(all_v2_exits)
    allowed_set = set(allowed)
    return [impl for impl in all_v2_exits if impl in allowed_set]


def register_domain(suite, *, factory: str, specs: dict[str, dict]):
    """Declaratively register domain workloads into SuiteRegistry with caller source lines."""
    v2_exits = v2_implementation_names()
    for name, cfg in specs.items():
        wname = cfg.get("workload_id") or name
        all_tags = (wname, *cfg.get("tags", ()))
        suite.register(
            name=wname,
            family=cfg["family"],
            factory=factory,
            argument=name,
            tags=all_tags,
            implementations=_select_v2_exits(cfg, v2_exits),
            oracle=cfg["oracle"],
            default_baseline=cfg.get("default_baseline"),
            source_file=cfg["source_file"],
            source_line=cfg["source_line"],
        )


def build_domain_workload(
    name: str,
    *,
    specs: dict[str, dict],
    inputs_fn,
    oracle_fn,
    tolerance_fn=None,
) -> Workload:
    cfg = specs[name]
    wname = cfg.get("workload_id") or name
    all_tags = (wname, *cfg.get("tags", ()))
    is_torch_oracle = bool(cfg.get("torch_oracle", True))

    def oracle_bound(case, data):
        if is_torch_oracle:
            data = to_torch_data(data)
        return oracle_fn(name, case, data)

    oracle_bound._torch_oracle = is_torch_oracle

    def prepare_v2(impl, case, data, env):
        device = resolve_backend_device(env, impl, tags=all_tags)
        if device == "cpu" and (cpu_check := cfg.get("cpu_check")) is not None:
            cpu_check(env)
        backend = impl.partition(":")[2]
        raw_symbol = cfg.get("v2_symbol") or name
        symbol = resolve_variant_symbol(wname, raw_symbol, case=case, env=env, device=device)
        v2_data = transfer_tensors(data, device)
        if v2_args_fn := cfg.get("v2_args"):
            v2_data = v2_args_fn(*v2_data)
        if (v2_def_fn := cfg.get("v2_definition")) is not None:
            defn = v2_def_fn(symbol, env)
            return bind_definition(defn, backend, v2_data, env, device, author_program=symbol)
        return bind_v2(symbol, backend, v2_data, env, device)

    impls = provider_implementations(all_tags, oracle=oracle_bound)
    def inputs(case, seed):
        from ._variant_inputs import cast_primary
        from .semantics import SEMANTICS

        data = inputs_fn(name, case, seed)
        if "dtype" in case.parameters:
            return cast_primary(data, SEMANTICS[wname].dtype, case.parameters["dtype"])
        return data

    for impl in _select_v2_exits(cfg, v2_implementation_names()):
        impls[impl] = Implementation(impl, partial(prepare_v2, impl))
    return Workload(
        wname,
        cfg["cases"](),
        inputs,
        impls,
        oracle=oracle_bound,
        tolerance=tolerance_fn,
        family=cfg["family"],
        default_baseline=cfg.get("default_baseline"),
    )
