"""Dense contractions, linear solve, and spatial convolution workloads."""

from __future__ import annotations

import math
import sys
import numpy as np

from ..model import Case
from ._domain_common import (
    bf16_tensor,
    build_domain_workload,
    domain_spec,
    f16_tensor,
    register_domain,
    wrap_array,
)
from .weft import check_execution


SPECS = {
    "gemm_nt": domain_spec(
        workload_id="group7/gemm_nt",
        family="linalg",
        oracle="intent_bench.workloads.linalg:_oracle",
        cases=lambda: [Case("2048x2048x2048-f16", dict(m=2048, n=2048, k=2048))],
    ),
    "triangular_solve": domain_spec(
        workload_id="group7/triangular_solve",
        family="linalg",
        oracle="intent_bench.workloads.linalg:_oracle",
        cases=lambda: [Case("32x128x64-f32", dict(batch=32, n=128, rhs=64))],
    ),
    "depthwise_conv2d": domain_spec(
        workload_id="group7/depthwise_conv2d",
        family="convolution",
        oracle="intent_bench.workloads.linalg:_oracle",
        cases=lambda: [
            Case(
                "8x128x56x56-k3-f32",
                dict(batch=8, channels=128, height=56, width=56),
            )
        ],
    ),
    "qkv_projection": domain_spec(
        workload_id="corpus/mojo/qkv_projection",
        family="contraction",
        oracle="intent_bench.references.pytorch_cpu:qkv_projection",
        cases=lambda: [Case("P3-T4096-K4096-N4096-f16-8cores-host", dict(tokens=4096, hidden=4096, proj=4096))],
    ),
    "moe_expert_projection": domain_spec(
        workload_id="corpus/triton/moe_expert_projection",
        v2_symbol="expert_projection",
        family="ragged",
        default_baseline="triton",
        oracle="intent_bench.references.pytorch_cpu:routed_expert_projection_bf16",
        cases=lambda: [Case("T2048-E8-top2-4096x14336-bf16", dict(tokens=2048, hidden=4096, out=14336, experts=8, topk=2))],
    ),
    "i8_gemv_bias": domain_spec(
        workload_id="corpus/weft/i8_gemv_bias",
        v2_symbol="int8_gemm",
        v2_exits=("intent-v2:weft",),
        cpu_check=lambda env: check_execution(env, True),
        torch_oracle=False,
        family="contraction",
        oracle="intent_bench.workloads.linalg:_oracle",
        cases=lambda: [Case("M1-N4096-K4096-i8-i32-IME1-1core", dict(m=1, n=4096, k=4096))],
    ),
    "i8_gemm_bias": domain_spec(
        workload_id="corpus/weft/i8_gemm_bias",
        v2_symbol="int8_gemm",
        v2_exits=("intent-v2:weft",),
        cpu_check=lambda env: check_execution(env, True),
        torch_oracle=False,
        family="contraction",
        oracle="intent_bench.workloads.linalg:_oracle",
        cases=lambda: [Case("M128-N4096-K4096-i8-i32-IME1-1core", dict(m=128, n=4096, k=4096))],
    ),
}


def register(suite):
    register_domain(suite, factory="intent_bench.workloads.linalg:build", specs=SPECS)


def _inputs(name, case, seed):
    p = case.parameters
    rng = np.random.default_rng(seed)

    if name == "gemm_nt":
        m, n, k = p["m"], p["n"], p["k"]
        lhs = (rng.standard_normal((m, k), dtype=np.float32) * 0.25).astype(np.float16)
        rhs = (rng.standard_normal((n, k), dtype=np.float32) * 0.25).astype(np.float16)
        return (wrap_array(lhs), wrap_array(rhs))

    if name == "triangular_solve":
        b, n, k = p["batch"], p["n"], p["rhs"]
        raw = rng.standard_normal((b, n, n), dtype=np.float32) * (0.4 / math.sqrt(n))
        diag = rng.uniform(1.5, 2.5, size=(b, n)).astype(np.float32)
        l_np = np.tril(raw, -1)
        idx = np.arange(n)
        l_np[:, idx, idx] = diag
        rhs = rng.standard_normal((b, n, k), dtype=np.float32)
        return (wrap_array(l_np), wrap_array(rhs))

    if name == "depthwise_conv2d":
        b, c, h, w = p["batch"], p["channels"], p["height"], p["width"]
        x = rng.standard_normal((b, c, h, w), dtype=np.float32) * 0.5
        weight = rng.standard_normal((c, 3, 3), dtype=np.float32) * 0.3
        bias = rng.standard_normal((c,), dtype=np.float32) * 0.1
        return (
            wrap_array(x),
            wrap_array(weight),
            wrap_array(bias),
        )

    if name == "qkv_projection":
        t, k, n = p["tokens"], p["hidden"], p["proj"]
        x = f16_tensor(rng, (t, k), 1.0)
        packed = f16_tensor(rng, (3, k, n), 1.0)
        return (x, packed)

    if name == "moe_expert_projection":
        tokens, hidden, out_dim, experts, _topk = p["tokens"], p["hidden"], p["out"], p["experts"], p["topk"]
        x = bf16_tensor(rng, (tokens, hidden), 1.0)
        weight = bf16_tensor(rng, (experts, out_dim, hidden), 1.0)
        ids = np.stack(
            (
                np.arange(tokens, dtype=np.int32) % experts,
                (np.arange(tokens, dtype=np.int32) + 1) % experts,
            ),
            axis=1,
        )
        flat = ids.ravel()
        routes = np.argsort(flat, kind="stable").astype(np.int32)
        offsets = np.concatenate(
            (
                np.zeros(1, dtype=np.int32),
                np.bincount(flat, minlength=experts).cumsum(dtype=np.int32),
            )
        )
        return (x, wrap_array(offsets), wrap_array(routes), weight)

    if name in ("i8_gemv_bias", "i8_gemm_bias"):
        m, n, k = p["m"], p["n"], p["k"]
        return (
            rng.integers(-128, 128, (m, k), dtype="int8"),
            rng.integers(-128, 128, (k, n), dtype="int8"),
            rng.integers(-1024, 1024, (n,), dtype="int32"),
        )

    raise KeyError(name)


def _oracle(name, case, data):
    if name in ("i8_gemv_bias", "i8_gemm_bias"):
        a, b, bias = (t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t) for t in data)
        return (a.astype("float64") @ b.astype("float64") + bias.astype("float64")).astype("int32")

    import torch
    import torch.nn.functional as F

    if name == "gemm_nt":
        lhs, rhs = data
        acc = torch.float64 if lhs.dtype == torch.float64 else torch.float32
        return (lhs.to(acc) @ rhs.to(acc).transpose(-1, -2)).to(lhs.dtype)

    if name == "triangular_solve":
        l, rhs = data
        if l.dtype in (torch.float16, torch.bfloat16):
            return torch.linalg.solve_triangular(l.float(), rhs.float(), upper=False).to(l.dtype)
        return torch.linalg.solve_triangular(l, rhs, upper=False)

    if name == "depthwise_conv2d":
        x, weight, bias = data
        return F.conv2d(x, weight[:, None, :, :], bias, padding=1, groups=x.shape[1])

    if name == "qkv_projection":
        from ..references.pytorch_cpu import qkv_projection

        return qkv_projection(*data)

    if name == "moe_expert_projection":
        from ..references.pytorch_cpu import routed_expert_projection_bf16

        return routed_expert_projection_bf16(*data)

    raise KeyError(name)


def build(name):
    return build_domain_workload(
        name,
        specs=SPECS,
        inputs_fn=_inputs,
        oracle_fn=_oracle,
    )
