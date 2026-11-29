"""Attention and streaming recurrence workloads, mathematical oracles, and baselines."""

from __future__ import annotations

import math
import sys
import numpy as np

from ..model import Case, PreparedCall
from ._domain_common import (
    bf16_tensor,
    build_group7_workload,
    f16_tensor,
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
    "sliding_window_attention": _spec(
        family="attention",
        baselines=("cutile", "torch", "aten:cpu"),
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
        baselines=("torch", "aten:cpu"),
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
        baselines=("cutile", "torch", "aten:cpu"),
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
        baselines=("inductor", "aten:cpu", "torch"),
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


def _prepare_baseline(name, impl, case, data, env, device):
    import torch
    import torch.nn.functional as F

    args = transfer_tensors(data, device)
    state: dict[str, object] = {}

    if name == "sliding_window_attention":
        q, k, v, scale, window = args
        if impl == "cutile":
            from ..corpus import PROJECT_ROOT
            from ..implementations.context import Context
            from ..source_support import tilegym_source

            ctx = Context(env.compiler, PROJECT_ROOT, None, "cutile", environment=env)
            module = tilegym_source(
                ctx,
                "corpus/gpu/baselines/cutile/tilegym/attention/sliding_window/swa_attention.py",
                "group7_swa",
            )

            def launch():
                state["out"] = module.tile_swa_attention(
                    q, k, v, window_size=window, scaling=scale, is_causal=True
                )

            return PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, module),
                metadata={"library": "NVIDIA TileGym tile_swa_attention"},
            )
        s = q.shape[2]
        q_idx = torch.arange(s, device=device)[:, None]
        k_idx = torch.arange(k.shape[2], device=device)[None, :]
        mask = (k_idx <= q_idx) & (k_idx > (q_idx - window))

        def launch():
            state["out"] = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, scale=scale, enable_gqa=True
            )

        return PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=(args, mask),
            metadata={"library": f"PyTorch SDPA ({device})"},
        )

    if name == "alibi_attention":
        q, k, v, slopes, scale = args
        s = q.shape[2]
        q_idx = torch.arange(s, device=device, dtype=torch.float32)[:, None]
        k_idx = torch.arange(k.shape[2], device=device, dtype=torch.float32)[None, :]
        bias = slopes[:, None, None] * (k_idx - q_idx)[None, :, :]
        bias = bias.masked_fill(~(k_idx <= q_idx)[None, :, :], float("-inf")).to(q.dtype)
        bias4d = bias.unsqueeze(0).contiguous()

        def launch():
            state["out"] = F.scaled_dot_product_attention(
                q, k, v, attn_mask=bias4d, scale=scale, enable_gqa=True
            )

        return PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=(args, bias4d),
            metadata={"library": f"PyTorch SDPA ALiBi ({device})"},
        )

    if name == "attention_unscaled_max":
        q, k, v, scale = args
        if impl == "cutile":
            from ..corpus import PROJECT_ROOT
            from ..implementations.context import Context
            from ..source_support import tilegym_source

            ctx = Context(env.compiler, PROJECT_ROOT, None, "cutile", environment=env)
            module = tilegym_source(
                ctx,
                "corpus/gpu/baselines/cutile/tilegym/attention/dense/attention.py",
                "group7_fmha_variant",
            )

            def launch():
                state["out"] = module.tile_fmha(q, k, v, scaling=scale, is_causal=True)

            return PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, module),
                metadata={"library": "NVIDIA TileGym causal GQA FMHA"},
            )

        def launch():
            state["out"] = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=scale, enable_gqa=True
            )

        return PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=args,
            metadata={"library": f"PyTorch Flash/cuDNN SDPA ({device})"},
        )

    if name == "retention_recurrence":
        q, k, v, gamma, scale = args
        t = q.shape[1]
        pos = torch.arange(t, device=device, dtype=torch.float32)
        diff = pos[:, None] - pos[None, :]
        causal = diff >= 0

        def eager_retnet(q_in, k_in, v_in, gamma_in):
            log_g = torch.log(gamma_in)[:, None, None]
            decay_mat = torch.where(
                causal[None, :, :],
                torch.exp(log_g * diff[None, :, :].clamp_min(0.0)),
                torch.zeros((gamma_in.shape[0], t, t), device=device, dtype=torch.float32),
            )
            tail_decay = torch.exp(log_g[:, 0, 0][:, None] * (float(t - 1) - pos[None, :]))
            qf = q_in.float().permute(0, 2, 1, 3) * scale
            kf = k_in.float().permute(0, 2, 1, 3)
            vf = v_in.float().permute(0, 2, 1, 3)
            scores = torch.matmul(qf, kf.transpose(-1, -2)) * decay_mat[None, :, :, :]
            out = torch.matmul(scores, vf).permute(0, 2, 1, 3).to(torch.bfloat16)
            k_dec = kf * tail_decay[None, :, :, None]
            final = torch.matmul(k_dec.transpose(-1, -2), vf)
            return out, final

        fn = torch.compile(eager_retnet) if impl == "inductor" else eager_retnet

        def launch():
            state["out"] = fn(q, k, v, gamma)

        return PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=(args, pos, diff, causal),
            metadata={
                "library": f"PyTorch {'Inductor' if impl == 'inductor' else 'ATen BLAS'} RetNet retention ({device})"
            },
        )

    raise KeyError((name, impl))


def build(name):
    return build_group7_workload(
        name,
        specs=SPECS,
        inputs_fn=_inputs,
        oracle_fn=_oracle,
        prepare_baseline_fn=_prepare_baseline,
    )
