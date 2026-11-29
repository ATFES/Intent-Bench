"""Attention and streaming recurrence workloads and mathematical oracles."""

from __future__ import annotations

import math
import sys
import numpy as np

from ..model import Case
from ._domain_common import (
    bf16_tensor,
    build_group7_workload,
    f16_tensor,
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
    "sliding_window_attention": _spec(
        family="attention",
        default_baseline="cutile",
        oracle="intent_bench.workloads.attention:_oracle",
        cases=lambda: [
            Case(
                "2x32x8x4096x128-w1024-f16",
                dict(batch=2, q_heads=32, kv_heads=8, seq=4096, head_dim=128, window=1024),
            )
        ],
    ),
    "alibi_attention": _spec(
        family="attention",
        default_baseline="torch",
        oracle="intent_bench.workloads.attention:_oracle",
        cases=lambda: [
            Case(
                "2x32x8x2048x128-bf16",
                dict(batch=2, q_heads=32, kv_heads=8, seq=2048, head_dim=128),
            )
        ],
    ),
    "attention_unscaled_max": _spec(
        family="attention",
        default_baseline="cutile",
        oracle="intent_bench.workloads.attention:_oracle",
        cases=lambda: [
            Case(
                "2x32x8x2048x128-bf16",
                dict(batch=2, q_heads=32, kv_heads=8, seq=2048, head_dim=128),
            )
        ],
    ),
    "retention_recurrence": _spec(
        family="recurrence",
        oracle="intent_bench.references.aten_rows:ordered_retention",
        cases=lambda: [
            Case(
                "2x512x8x64-bf16",
                dict(batch=2, seq=512, heads=8, head_dim=64),
            )
        ],
    ),
}


def register(suite):
    register_group7_domain(suite, factory="intent_bench.workloads.attention:build", specs=SPECS)


def _inputs(name, case, seed):
    import torch

    p = case.parameters
    rng = np.random.default_rng(seed)
    if name == "sliding_window_attention":
        b, hq, hk, s, d, w = (
            p["batch"],
            p["q_heads"],
            p["kv_heads"],
            p["seq"],
            p["head_dim"],
            p["window"],
        )
        return (
            f16_tensor(rng, (b, hq, s, d), 0.5),
            f16_tensor(rng, (b, hk, s, d), 0.5),
            f16_tensor(rng, (b, hk, s, d), 0.5),
            1.0 / math.sqrt(d),
            int(w),
        )
    if name == "alibi_attention":
        b, hq, hk, s, d = (
            p["batch"],
            p["q_heads"],
            p["kv_heads"],
            p["seq"],
            p["head_dim"],
        )
        slopes = (2.0 ** (-8.0 * np.arange(1, hq + 1, dtype=np.float32) / hq)).astype(np.float32)
        return (
            bf16_tensor(rng, (b, hq, s, d), 0.5),
            bf16_tensor(rng, (b, hk, s, d), 0.5),
            bf16_tensor(rng, (b, hk, s, d), 0.5),
            torch.from_numpy(slopes),
            1.0 / math.sqrt(d),
        )
    if name == "attention_unscaled_max":
        b, hq, hk, s, d = (
            p["batch"],
            p["q_heads"],
            p["kv_heads"],
            p["seq"],
            p["head_dim"],
        )
        return (
            bf16_tensor(rng, (b, hq, s, d), 0.5),
            bf16_tensor(rng, (b, hk, s, d), 0.5),
            bf16_tensor(rng, (b, hk, s, d), 0.5),
            1.0 / math.sqrt(d),
        )
    if name == "retention_recurrence":
        b, t, h, d = p["batch"], p["seq"], p["heads"], p["head_dim"]
        gamma = (1.0 - 2.0 ** (-5.0 - np.arange(h, dtype=np.float32))).astype(np.float32)
        return (
            bf16_tensor(rng, (b, t, h, d), 0.5),
            bf16_tensor(rng, (b, t, h, d), 0.5),
            bf16_tensor(rng, (b, t, h, d), 0.5),
            torch.from_numpy(gamma),
            1.0 / math.sqrt(d),
        )
    raise KeyError(name)


def _oracle(name, case, data):
    import torch

    if name == "sliding_window_attention":
        q, k, v, scale, window = data
        qf, kf, vf = q.float(), k.float(), v.float()
        group = q.shape[1] // k.shape[1]
        kf = kf.repeat_interleave(group, dim=1)
        vf = vf.repeat_interleave(group, dim=1)
        s = q.shape[2]
        q_idx = torch.arange(s)[:, None]
        k_idx = torch.arange(k.shape[2])[None, :]
        mask = (k_idx <= q_idx) & (k_idx > (q_idx - window))
        scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(torch.float16).float()
        return torch.matmul(probs, vf).to(torch.float16)

    if name == "alibi_attention":
        q, k, v, slopes, scale = data
        qf, kf, vf = q.float(), k.float(), v.float()
        group = q.shape[1] // k.shape[1]
        kf = kf.repeat_interleave(group, dim=1)
        vf = vf.repeat_interleave(group, dim=1)
        s = q.shape[2]
        q_idx = torch.arange(s, dtype=torch.float32)[:, None]
        k_idx = torch.arange(k.shape[2], dtype=torch.float32)[None, :]
        bias = slopes[:, None, None] * (k_idx - q_idx)[None, :, :]
        causal = k_idx <= q_idx
        scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale + bias[None, :, :, :]
        scores = scores.masked_fill(~causal[None, None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(torch.bfloat16).float()
        return torch.matmul(probs, vf).to(torch.bfloat16)

    if name == "attention_unscaled_max":
        q, k, v, scale = data
        qf, kf, vf = q.float(), k.float(), v.float()
        group = q.shape[1] // k.shape[1]
        kf = kf.repeat_interleave(group, dim=1)
        vf = vf.repeat_interleave(group, dim=1)
        s = q.shape[2]
        q_idx = torch.arange(s)[:, None]
        k_idx = torch.arange(k.shape[2])[None, :]
        scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
        scores = scores.masked_fill(~(k_idx <= q_idx)[None, None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(torch.bfloat16).float()
        return torch.matmul(probs, vf).to(torch.bfloat16)

    if name == "retention_recurrence":
        from ..references.aten_rows import ordered_retention

        return ordered_retention(*data)

    raise KeyError(name)


def build(name):
    return build_group7_workload(
        name,
        specs=SPECS,
        inputs_fn=_inputs,
        oracle_fn=_oracle,
    )
