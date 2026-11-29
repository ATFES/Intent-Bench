"""Normalization and loss reduction workloads and mathematical oracles."""

from __future__ import annotations

import sys
import numpy as np

from ..model import Case
from ._domain_common import (
    bf16_tensor,
    build_group7_workload,
    register_group7_domain,
)


def _spec(*, family: str, oracle: str, cases, default_baseline: str | None = None):
    frame = sys._getframe(1)
    return {
        "family": family,
        "oracle": oracle,
        "cases": cases,
        "default_baseline": default_baseline,
        "source_file": frame.f_code.co_filename,
        "source_line": frame.f_lineno,
    }


SPECS = {
    "cross_entropy": _spec(
        family="loss",
        default_baseline="triton",
        oracle="intent_bench.references.aten_rows:cross_entropy",
        cases=lambda: [Case("4096x32768-bf16", dict(rows=4096, vocab=32768))],
    ),
    "log_softmax_kl": _spec(
        family="loss",
        oracle="intent_bench.references.aten_rows:log_softmax_kl",
        cases=lambda: [Case("2048x4096-f32", dict(rows=2048, vocab=4096))],
    ),
    "layer_norm_welford": _spec(
        family="normalization",
        oracle="intent_bench.references.aten_rows:welford_norm",
        cases=lambda: [Case("4096x4096-f32", dict(rows=4096, cols=4096, eps=1e-5))],
    ),
    "qk_norm_rope": _spec(
        family="normalization",
        default_baseline="inductor",
        oracle="intent_bench.workloads.reductions:_oracle",
        cases=lambda: [Case("4x32x8x2048x128-bf16", dict(batch=4, seq=2048))],
    ),
}


def register(suite):
    register_group7_domain(suite, factory="intent_bench.workloads.reductions:build", specs=SPECS)


def _inputs(name, case, seed):
    import torch

    p = case.parameters
    rng = np.random.default_rng(seed)

    if name == "cross_entropy":
        m, v = p["rows"], p["vocab"]
        logits = bf16_tensor(rng, (m, v), 1.0)
        targets = torch.from_numpy(rng.integers(0, v, size=(m,), dtype=np.int32))
        grad_loss = torch.from_numpy(rng.uniform(0.1, 1.5, size=(m,)).astype(np.float32))
        return (logits, targets, grad_loss)

    if name == "log_softmax_kl":
        m, v = p["rows"], p["vocab"]
        logits = torch.from_numpy(rng.standard_normal((m, v), dtype=np.float32))
        scores = rng.standard_normal((m, v), dtype=np.float32) * 0.8
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        return (logits, torch.from_numpy(probs.astype(np.float32)))

    if name == "layer_norm_welford":
        r, c, eps = p["rows"], p["cols"], p["eps"]
        return (
            torch.from_numpy(rng.standard_normal((r, c), dtype=np.float32)),
            torch.from_numpy(rng.standard_normal((c,), dtype=np.float32) * 0.5 + 1.0),
            torch.from_numpy(rng.standard_normal((c,), dtype=np.float32) * 0.1),
            float(eps),
        )

    if name == "qk_norm_rope":
        b, s = p["batch"], p["seq"]
        return (
            bf16_tensor(rng, (b, 32, s, 128), 1.0),
            bf16_tensor(rng, (b, 8, s, 128), 1.0),
            bf16_tensor(rng, (128,), 0.5) + 1.0,
            bf16_tensor(rng, (128,), 0.5) + 1.0,
            bf16_tensor(rng, (s, 64), 0.5),
            bf16_tensor(rng, (s, 64), 0.5),
            1.0 / 128.0,
            1e-6,
        )

    raise KeyError(name)


def _oracle(name, case, data):
    import torch

    if name == "cross_entropy":
        from ..references.aten_rows import cross_entropy

        return cross_entropy(*data)

    if name == "log_softmax_kl":
        from ..references.aten_rows import log_softmax_kl

        return log_softmax_kl(*data)

    if name == "layer_norm_welford":
        from ..references.aten_rows import welford_norm

        return welford_norm(*data)

    if name == "qk_norm_rope":
        q, k, qw, kw, cos, sin, inv_d, eps = data

        def norm_rope(x, w):
            xf = x.float()
            wf = w.float()
            var = (xf * xf).sum(dim=-1, keepdim=True) * inv_d
            xn = xf * torch.rsqrt(var + eps) * wf
            x0, x1 = xn[..., :64], xn[..., 64:]
            cf = cos.float()[None, None, :, :]
            sf = sin.float()[None, None, :, :]
            y0 = (x0 * cf - x1 * sf).to(torch.bfloat16)
            y1 = (x1 * cf + x0 * sf).to(torch.bfloat16)
            return torch.cat((y0, y1), dim=-1)

        return norm_rope(q, qw), norm_rope(k, kw)

    raise KeyError(name)


def build(name):
    return build_group7_workload(
        name,
        specs=SPECS,
        inputs_fn=_inputs,
        oracle_fn=_oracle,
    )
