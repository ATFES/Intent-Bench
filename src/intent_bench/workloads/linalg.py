"""Dense contractions, linear solve, and spatial convolution workloads."""

from __future__ import annotations

import math
import sys
import numpy as np

from ..model import Case
from ._domain_common import (
    build_group7_workload,
    register_group7_domain,
)


def _spec(*, family: str, oracle: str, cases):
    frame = sys._getframe(1)
    return {
        "family": family,
        "oracle": oracle,
        "cases": cases,
        "default_baseline": None,
        "source_file": frame.f_code.co_filename,
        "source_line": frame.f_lineno,
    }


SPECS = {
    "gemm_nt": _spec(
        family="linalg",
        oracle="intent_bench.workloads.linalg:_oracle",
        cases=lambda: [Case("2048x2048x2048-f16", dict(m=2048, n=2048, k=2048))],
    ),
    "triangular_solve": _spec(
        family="linalg",
        oracle="intent_bench.workloads.linalg:_oracle",
        cases=lambda: [Case("32x128x64-f32", dict(batch=32, n=128, rhs=64))],
    ),
    "depthwise_conv2d": _spec(
        family="convolution",
        oracle="intent_bench.workloads.linalg:_oracle",
        cases=lambda: [
            Case(
                "8x128x56x56-k3-f32",
                dict(batch=8, channels=128, height=56, width=56),
            )
        ],
    ),
}


def register(suite):
    register_group7_domain(suite, factory="intent_bench.workloads.linalg:build", specs=SPECS)


def _inputs(name, case, seed):
    import torch

    p = case.parameters
    rng = np.random.default_rng(seed)

    if name == "gemm_nt":
        m, n, k = p["m"], p["n"], p["k"]
        lhs = (rng.standard_normal((m, k), dtype=np.float32) * 0.25).astype(np.float16)
        rhs = (rng.standard_normal((n, k), dtype=np.float32) * 0.25).astype(np.float16)
        return (torch.from_numpy(lhs), torch.from_numpy(rhs))

    if name == "triangular_solve":
        b, n, k = p["batch"], p["n"], p["rhs"]
        raw = rng.standard_normal((b, n, n), dtype=np.float32) * (0.4 / math.sqrt(n))
        diag = rng.uniform(1.5, 2.5, size=(b, n)).astype(np.float32)
        l_np = np.tril(raw, -1)
        idx = np.arange(n)
        l_np[:, idx, idx] = diag
        rhs = rng.standard_normal((b, n, k), dtype=np.float32)
        return (torch.from_numpy(l_np), torch.from_numpy(rhs))

    if name == "depthwise_conv2d":
        b, c, h, w = p["batch"], p["channels"], p["height"], p["width"]
        x = rng.standard_normal((b, c, h, w), dtype=np.float32) * 0.5
        weight = rng.standard_normal((c, 3, 3), dtype=np.float32) * 0.3
        bias = rng.standard_normal((c,), dtype=np.float32) * 0.1
        return (
            torch.from_numpy(x),
            torch.from_numpy(weight),
            torch.from_numpy(bias),
        )

    raise KeyError(name)


def _oracle(name, case, data):
    import torch
    import torch.nn.functional as F

    if name == "gemm_nt":
        lhs, rhs = data
        return (lhs.float() @ rhs.float().T).to(torch.float16)

    if name == "triangular_solve":
        l, rhs = data
        return torch.linalg.solve_triangular(l, rhs, upper=False)

    if name == "depthwise_conv2d":
        x, weight, bias = data
        return F.conv2d(x, weight[:, None, :, :], bias, padding=1, groups=x.shape[1])

    raise KeyError(name)


def build(name):
    return build_group7_workload(
        name,
        specs=SPECS,
        inputs_fn=_inputs,
        oracle_fn=_oracle,
    )
