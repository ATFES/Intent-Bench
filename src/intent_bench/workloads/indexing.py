"""Indexing, selection, and routing workloads, mathematical oracles, and baselines."""

from __future__ import annotations

import sys
import numpy as np

from compilerinfra_bench import IndexLookupSpec

from ..model import Case, PreparedCall
from ._domain_common import (
    build_group7_workload,
    register_group7_domain,
    transfer_tensors,
)


def _spec(*, family: str, baselines: tuple[str, ...], oracle: str, cases, default_baseline: str | None = None):
    frame = sys._getframe(1)
    return {
        "family": family,
        "baselines": baselines,
        "oracle": oracle,
        "cases": cases,
        "default_baseline": default_baseline,
        "source_file": frame.f_code.co_filename,
        "source_line": frame.f_lineno,
    }


SPECS = {
    "embedding_bag": _spec(
        family="irregular",
        baselines=("aten:cpu", "inductor", "torch"),
        oracle="intent_bench.workloads.indexing:_oracle",
        cases=lambda: [
            Case(
                "4096x256-v32768-f32",
                dict(bags=4096, vocab=32768, dim=256, max_bag=32),
            )
        ],
    ),
    "index_add": _spec(
        family="irregular",
        baselines=("aten:cpu", "inductor", "torch"),
        oracle="intent_bench.workloads.indexing:_oracle",
        cases=lambda: [
            Case(
                "4096x256-n16384-f32",
                dict(rows=4096, updates=16384, dim=256),
            )
        ],
    ),
    "topk_rows": _spec(
        family="selection",
        baselines=("torch", "aten:cpu"),
        default_baseline="torch",
        oracle="intent_bench.workloads.indexing:_oracle",
        cases=lambda: [Case("1024x4096-k8-f32", dict(rows=1024, cols=4096, k=8))],
    ),
    "radix_pass": _spec(
        family="routing",
        baselines=("aten:cpu", "torch"),
        oracle="intent_bench.workloads.indexing:_oracle",
        cases=lambda: [Case("128x4096-b8-i32", dict(rows=128, cols=4096, divisor=256))],
    ),
}


def register(suite):
    register_group7_domain(suite, factory="intent_bench.workloads.indexing:build", specs=SPECS)


def _inputs(name, case, seed):
    import torch

    p = case.parameters
    rng = np.random.default_rng(seed)

    if name == "embedding_bag":
        bags, vocab, dim, max_bag = p["bags"], p["vocab"], p["dim"], p["max_bag"]
        table = torch.from_numpy(rng.standard_normal((vocab, dim), dtype=np.float32))
        lengths = rng.integers(0, max_bag + 1, size=(bags,), dtype=np.int32)
        offsets = np.empty((bags + 1,), dtype=np.int32)
        offsets[0] = 0
        np.cumsum(lengths, dtype=np.int32, out=offsets[1:])
        total = int(offsets[-1])
        indices = torch.from_numpy(rng.integers(0, vocab, size=(total,), dtype=np.int32))
        return (table, indices, torch.from_numpy(offsets))

    if name == "index_add":
        rows, updates, dim = p["rows"], p["updates"], p["dim"]
        base = torch.from_numpy(rng.standard_normal((rows, dim), dtype=np.float32))
        src = torch.from_numpy(rng.standard_normal((updates, dim), dtype=np.float32))
        hot = updates // 4
        idx_np = np.concatenate(
            (
                rng.integers(0, min(rows, 64), size=(hot,), dtype=np.int32),
                rng.integers(0, rows, size=(updates - hot,), dtype=np.int32),
            )
        )
        rng.shuffle(idx_np)
        return (base, torch.from_numpy(idx_np), src)

    if name == "topk_rows":
        m, v = p["rows"], p["cols"]
        base = rng.standard_normal((m, v), dtype=np.float32)
        jitter = np.arange(v, dtype=np.float32)[None, :] * 1e-6
        return (torch.from_numpy((base + jitter).astype(np.float32)),)

    if name == "radix_pass":
        rows, cols, divisor = p["rows"], p["cols"], p["divisor"]
        keys = torch.from_numpy(rng.integers(0, 1 << 24, size=(rows, cols), dtype=np.int32))
        vals_np = np.broadcast_to(np.arange(cols, dtype=np.int32)[None, :], (rows, cols)).copy()
        return (keys, torch.from_numpy(vals_np), int(divisor))

    raise KeyError(name)


def _oracle(name, case, data):
    import torch
    import torch.nn.functional as F

    if name == "embedding_bag":
        table, indices, offsets = data
        return F.embedding_bag(indices.long(), table, offsets.long(), mode="mean", include_last_offset=True)

    if name == "index_add":
        base, indices, src = data
        return base.clone().index_add_(0, indices.long(), src)

    if name == "topk_rows":
        (logits,) = data
        arr = logits.detach().cpu().numpy()
        idx = np.argsort(-arr, axis=-1, kind="stable")[:, :8].astype(np.int32)
        vals = np.take_along_axis(arr, idx, axis=-1)
        return torch.from_numpy(vals).to(logits.device), torch.from_numpy(idx).to(logits.device)

    if name == "radix_pass":
        keys, values, divisor = data
        k_np = keys.numpy()
        v_np = values.numpy()
        digits = (k_np // divisor) % 256
        order = np.argsort(digits, axis=-1, kind="stable")
        out_k = np.take_along_axis(k_np, order, axis=-1).astype(np.int32)
        out_v = np.take_along_axis(v_np, order, axis=-1).astype(np.int32)
        offsets = np.zeros((k_np.shape[0], 257), dtype=np.int32)
        for r in range(k_np.shape[0]):
            hist = np.bincount(digits[r], minlength=256).astype(np.int32)
            np.cumsum(hist, dtype=np.int32, out=offsets[r, 1:])
        return (
            torch.from_numpy(out_k),
            torch.from_numpy(out_v),
            torch.from_numpy(offsets),
        )

    raise KeyError(name)


def _prepare_baseline(name, impl, case, data, env, device):
    import torch
    import torch.nn.functional as F

    args = transfer_tensors(data, device)
    state: dict[str, object] = {}

    if name == "embedding_bag":
        table, indices, offsets = args

        def eager_eb(tab, idx, off):
            return F.embedding_bag(idx, tab, off, mode="mean", include_last_offset=True)

        fn = torch.compile(eager_eb) if impl == "inductor" else eager_eb

        def launch():
            state["out"] = fn(table, indices, offsets)

        return PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=args,
            metadata={
                "library": f"PyTorch {'Inductor' if impl == 'inductor' else 'ATen'} embedding_bag ({device})"
            },
        )

    if name == "index_add":
        base, indices, src = args
        indices_i64 = indices.to(torch.int64)

        def eager_ia(b_in, idx_in, s_in):
            return torch.index_add(b_in, 0, idx_in, s_in)

        fn = torch.compile(eager_ia) if impl == "inductor" else eager_ia

        def launch():
            state["out"] = fn(base, indices_i64, src)

        return PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=(args, indices_i64),
            metadata={
                "library": f"PyTorch {'Inductor' if impl == 'inductor' else 'ATen'} index_add ({device})"
            },
        )

    if name == "topk_rows":
        (logits,) = args

        def launch():
            vals, idx = torch.topk(logits, 8, dim=-1, largest=True, sorted=True)
            state["out"] = (vals, idx.to(torch.int32))

        return PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=args,
            metadata={"library": f"PyTorch ATen topk ({device})"},
        )

    if name == "radix_pass":
        keys, values, divisor = args
        rows = keys.shape[0]
        zeros_col = torch.zeros((rows, 1), device=device, dtype=torch.int32)

        def launch():
            digits = torch.remainder(torch.div(keys, divisor, rounding_mode="floor"), 256)
            order = torch.argsort(digits, dim=-1, stable=True)
            out_k = torch.gather(keys, 1, order)
            out_v = torch.gather(values, 1, order)
            hist = torch.zeros((rows, 256), device=device, dtype=torch.int32)
            ones = torch.ones_like(keys, dtype=torch.int32)
            hist.scatter_add_(1, digits.to(torch.int64), ones)
            off = torch.cat((zeros_col, torch.cumsum(hist, dim=-1, dtype=torch.int32)), dim=-1)
            state["out"] = (out_k, out_v, off)

        return PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=(args, zeros_col),
            metadata={"library": f"PyTorch ATen/CUB stable radix pass ({device})"},
        )

    raise KeyError((name, impl))


def build(name):
    tol_spec = (
        (lambda case, data: (None, IndexLookupSpec(data[0], axis=-1, unique=True)))
        if name == "topk_rows"
        else None
    )
    return build_group7_workload(
        name,
        specs=SPECS,
        inputs_fn=_inputs,
        oracle_fn=_oracle,
        prepare_baseline_fn=_prepare_baseline,
        tolerance_fn=tol_spec,
    )
