"""Normalization and loss reduction workloads, mathematical oracles, and baselines."""

from __future__ import annotations

import sys
import numpy as np

from ..model import Case, PreparedCall
from ._domain_common import (
    bf16_tensor,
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
    "cross_entropy": _spec(
        family="loss",
        baselines=("triton", "torch", "inductor", "aten:cpu"),
        default_baseline="triton",
        oracle="intent_bench.references.aten_rows:cross_entropy",
        cases=lambda: [Case("4096x32768-bf16", dict(rows=4096, vocab=32768))],
    ),
    "log_softmax_kl": _spec(
        family="loss",
        baselines=("inductor", "aten:cpu", "torch"),
        oracle="intent_bench.references.aten_rows:log_softmax_kl",
        cases=lambda: [Case("2048x4096-f32", dict(rows=2048, vocab=4096))],
    ),
    "layer_norm_welford": _spec(
        family="normalization",
        baselines=("aten:cpu", "inductor", "ggml", "torch"),
        oracle="intent_bench.references.aten_rows:welford_norm",
        cases=lambda: [Case("4096x4096-f32", dict(rows=4096, cols=4096, eps=1e-5))],
    ),
    "qk_norm_rope": _spec(
        family="normalization",
        baselines=("inductor", "torch", "aten:cpu"),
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


def _prepare_baseline(name, impl, case, data, env, device):
    import torch
    import torch.nn.functional as F

    if impl == "ggml" and name == "layer_norm_welford":
        from ..implementations.native_libraries import ggml

        x, gain, offset, eps = data
        return ggml(
            "layer_norm",
            None,
            (
                x.numpy(),
                gain.numpy(),
                offset.numpy(),
                1.0 / x.shape[-1],
                float(eps),
            ),
            env,
        )

    args = transfer_tensors(data, device)
    state: dict[str, object] = {}

    if name == "cross_entropy":
        logits, targets, grad_loss = args
        targets_i64 = targets.to(torch.int64)
        if impl == "triton":
            from ..corpus import PROJECT_ROOT
            from ..corpus._common.loading import load_module

            runtime = load_module(
                PROJECT_ROOT
                / "corpus/gpu/baselines/triton/liger-kernel/loss/cross_entropy/cross_entropy_runtime.py",
                "group7_liger_cross_entropy",
            )
            source = runtime.source
            rows, vocab = logits.shape
            block = min(source.MAX_FUSED_SIZE, source.triton.next_power_of_2(vocab))
            loss_buf = torch.empty((rows,), device=device, dtype=torch.float32)

            def launch():
                grad_buf = logits.clone()
                source.liger_cross_entropy_kernel[(rows,)](
                    X_ptr=grad_buf,
                    X_stride=grad_buf.stride(0),
                    Y_ptr=targets_i64,
                    Y_stride=targets_i64.stride(0),
                    weight_ptr=None,
                    loss_ptr=loss_buf,
                    z_loss_ptr=None,
                    loss_stride=loss_buf.stride(0),
                    token_accuracy_ptr=None,
                    token_accuracy_stride=0,
                    predicted_tokens_ptr=None,
                    predicted_tokens_stride=0,
                    n_cols=vocab,
                    n_non_ignore=rows,
                    sum_non_ignore_weight=rows,
                    ignore_index=-100,
                    weight_sum=0.0,
                    lse_square_scale=0.0,
                    label_smoothing=0.0,
                    reduction="sum",
                    softcap=None,
                    RETURN_Z_LOSS=False,
                    RETURN_TOKEN_ACCURACY=False,
                    RETURN_PREDICTED_TOKENS=False,
                    BLOCK_SIZE=block,
                    HAS_WEIGHT=False,
                    HAS_SOFTCAPPING=False,
                    HAS_GRADIENTS=True,
                    num_warps=32,
                )
                grad_buf.mul_(grad_loss[:, None].to(grad_buf.dtype))
                state["out"] = (loss_buf, grad_buf)

            return PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, targets_i64, loss_buf),
                metadata={"library": "Liger fused Triton cross-entropy"},
            )

        def eager_ce(x, t, g):
            req = x.detach().requires_grad_(True)
            loss = F.cross_entropy(req.float(), t, reduction="none")
            (dx,) = torch.autograd.grad(loss, req, grad_outputs=g)
            return loss, dx

        fn = torch.compile(eager_ce) if impl == "inductor" else eager_ce

        def launch():
            state["out"] = fn(logits, targets_i64, grad_loss)

        return PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=(args, targets_i64),
            metadata={"library": f"PyTorch {'Inductor' if impl == 'inductor' else 'ATen'} cross-entropy"},
        )

    if name == "log_softmax_kl":
        logits, target = args

        def eager_lskl(x, p):
            lp = F.log_softmax(x, dim=-1)
            kl = F.kl_div(lp, p, reduction="none").sum(dim=-1)
            return lp, kl

        fn = torch.compile(eager_lskl) if impl == "inductor" else eager_lskl

        def launch():
            state["out"] = fn(logits, target)

        return PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=args,
            metadata={
                "library": f"PyTorch {'Inductor fused' if impl == 'inductor' else 'ATen'} log_softmax+kl_div ({device})"
            },
        )

    if name == "layer_norm_welford":
        x, gain, offset, eps = args
        norm_shape = (x.shape[-1],)

        def eager_ln(x_in, g_in, b_in):
            return F.layer_norm(x_in, norm_shape, g_in, b_in, eps)

        fn = torch.compile(eager_ln) if impl == "inductor" else eager_ln

        def launch():
            state["out"] = fn(x, gain, offset)

        return PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=args,
            metadata={
                "library": f"PyTorch {'Inductor' if impl == 'inductor' else 'ATen'} LayerNorm ({device})"
            },
        )

    if name == "qk_norm_rope":
        q, k, qw, kw, cos, sin, inv_d, eps = args
        if inv_d != 1.0 / q.shape[-1]:
            raise ValueError("native RMSNorm requires the reciprocal feature width")

        def eager_qk(q_in, k_in, qw_in, kw_in, cos_in, sin_in):
            qn = F.rms_norm(q_in.float(), (128,), qw_in.float(), eps)
            kn = F.rms_norm(k_in.float(), (128,), kw_in.float(), eps)
            cf = cos_in.float()[None, None, :, :]
            sf = sin_in.float()[None, None, :, :]
            q0, q1 = qn[..., :64], qn[..., 64:]
            k0, k1 = kn[..., :64], kn[..., 64:]
            qo = torch.cat((q0 * cf - q1 * sf, q1 * cf + q0 * sf), dim=-1).to(torch.bfloat16)
            ko = torch.cat((k0 * cf - k1 * sf, k1 * cf + k0 * sf), dim=-1).to(torch.bfloat16)
            return qo, ko

        fn = torch.compile(eager_qk) if impl == "inductor" else eager_qk

        def launch():
            state["out"] = fn(q, k, qw, kw, cos, sin)

        return PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=args,
            metadata={
                "library": f"PyTorch {'Inductor fused' if impl == 'inductor' else 'ATen'} QK-RMSNorm+RoPE"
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
