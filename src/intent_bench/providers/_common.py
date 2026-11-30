"""Zero-SDK provider claim factories and shared PyTorch/Inductor group7 kernels."""

from __future__ import annotations

from functools import partial
from typing import Sequence

from compilerinfra_bench import ProviderClaim, SemanticTier, attach_device_call


def program_claim(
    program_name: str,
    implementation: str,
    device_kinds: tuple[str, ...],
    description: str,
    *,
    semantic_tiers: Sequence[SemanticTier] = (),
) -> ProviderClaim:
    def _prepare(case, values, env):
        from ..workloads.programs import prepare_program_reference

        return prepare_program_reference(
            program_name,
            values,
            env,
            implementation,
            allow_subnormal_ftz=bool(case.parameters.get("allow_subnormal_ftz")),
        )

    return ProviderClaim(
        tag="program/" + program_name,
        implementation=implementation,
        device_kinds=device_kinds,
        prepare=_prepare,
        description=description,
        semantic_tiers=tuple(semantic_tiers),
    )


def side_entry_claim(
    workload_name: str,
    provider_target: str,
    implementation: str,
    device_kinds: tuple[str, ...],
    entry: str,
    *,
    description: str = "",
    semantic_tiers: Sequence[SemanticTier] = (),
) -> ProviderClaim:
    def _prepare(case, payload, env):
        from ..side_workload import prepare_side_entry

        return prepare_side_entry(workload_name, provider_target, implementation, entry, case, payload, env)

    return ProviderClaim(
        tag=workload_name,
        implementation=implementation,
        device_kinds=device_kinds,
        prepare=_prepare,
        description=description,
        semantic_tiers=tuple(semantic_tiers),
    )


def prepare_pytorch_group7(name: str, impl: str, case, data, env):
    import numpy as np
    import torch
    import torch.nn.functional as F

    from ..exits import resolve_backend_device
    from ..model import PreparedCall
    from ..workloads._domain_common import transfer_tensors
    from ..workloads.quantization import AWQ_SHIFTS, E2M1_TABLE

    device = resolve_backend_device(env, impl, tags=("group7/" + name,))
    args = transfer_tensors(data, device)
    state: dict[str, object] = {}
    is_inductor = impl == "inductor"

    if name == "sliding_window_attention":
        q, k, v, scale, window = args
        s = q.shape[2]
        q_idx = torch.arange(s, device=device)[:, None]
        k_idx = torch.arange(k.shape[2], device=device)[None, :]
        mask = (k_idx <= q_idx) & (k_idx > (q_idx - window))

        def launch():
            state["out"] = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, scale=scale, enable_gqa=True
            )

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, mask),
                metadata={"library": f"PyTorch SDPA ({device})"},
            )
        )

    if name == "alibi_attention":
        q, k, v, slopes, scale = args
        s = q.shape[2]
        q_idx = torch.arange(s, device=device, dtype=torch.float32)[:, None]
        k_idx = torch.arange(k.shape[2], device=device, dtype=torch.float32)[None, :]
        bias = slopes[:, None, None] * (k_idx - q_idx)[None, :, :]
        # CPU SDPA accepts the same FP32 additive bias as the author program.
        bias = bias.masked_fill(~(k_idx <= q_idx)[None, :, :], float("-inf"))
        if device != "cpu":
            bias = bias.to(q.dtype)
        bias4d = bias.unsqueeze(0).contiguous()

        def launch():
            state["out"] = F.scaled_dot_product_attention(
                q, k, v, attn_mask=bias4d, scale=scale, enable_gqa=True
            )

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, bias4d),
                metadata={"library": f"PyTorch SDPA ALiBi ({device})"},
            )
        )

    if name == "attention_unscaled_max":
        q, k, v, scale = args

        def launch():
            state["out"] = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=scale, enable_gqa=True
            )

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={"library": f"PyTorch scaled_dot_product_attention ({device})"},
            )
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

        fn = torch.compile(eager_retnet) if is_inductor else eager_retnet

        def launch():
            state["out"] = fn(q, k, v, gamma)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, pos, diff, causal),
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen BLAS'} RetNet retention ({device})"
                },
            )
        )

    if name == "embedding_bag":
        table, indices, offsets = args
        bags = case.parameters["bags"]
        if offsets.shape[0] == bags + 1:
            total_idx = int(offsets[-1].item())
            indices_valid = indices[:total_idx] if total_idx < indices.shape[0] else indices
            offsets_start = offsets[:-1]
            include_last = False
        else:
            indices_valid = indices
            offsets_start = offsets
            include_last = True

        def eager_eb(tab, idx, off):
            return F.embedding_bag(idx, tab, off, mode="mean", include_last_offset=include_last)

        fn = torch.compile(eager_eb) if is_inductor else eager_eb

        def launch():
            state["out"] = fn(table, indices_valid, offsets_start)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, indices_valid, offsets_start),
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen'} embedding_bag ({device})"
                },
            )
        )

    if name == "index_add":
        base, indices, src = args
        indices_i64 = indices.to(torch.int64)

        def eager_ia(b_in, idx_in, s_in):
            return torch.index_add(b_in, 0, idx_in, s_in)

        fn = torch.compile(eager_ia) if is_inductor else eager_ia

        def launch():
            state["out"] = fn(base, indices_i64, src)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, indices_i64),
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen'} index_add ({device})"
                },
            )
        )

    if name == "topk_rows":
        (logits,) = args

        def launch():
            vals, idx = torch.topk(logits, 8, dim=-1, largest=True, sorted=True)
            state["out"] = (vals, idx.to(torch.int32))

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={"library": f"PyTorch ATen topk ({device})"},
            )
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

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, zeros_col),
                metadata={"library": f"PyTorch ATen/CUB stable radix pass ({device})"},
            )
        )

    if name == "gemm_nt":
        lhs, rhs = args

        def eager_linear(a_in, b_in):
            return F.linear(a_in, b_in)

        fn = torch.compile(eager_linear) if is_inductor else eager_linear

        def launch():
            state["out"] = fn(lhs, rhs)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen/cuBLASLt/CNNL'} F.linear ({device})"
                },
            )
        )

    if name == "triangular_solve":
        l, rhs = args

        def launch():
            state["out"] = torch.linalg.solve_triangular(l, rhs, upper=False)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={"library": f"PyTorch ATen/LAPACK solve_triangular ({device})"},
            )
        )

    if name == "depthwise_conv2d":
        x, weight, bias = args
        c = x.shape[1]
        w4d = weight.unsqueeze(1).contiguous()

        def eager_dw(x_in, w_in, b_in):
            return F.conv2d(x_in, w_in, b_in, stride=1, padding=1, groups=c)

        fn = torch.compile(eager_dw) if is_inductor else eager_dw

        def launch():
            state["out"] = fn(x, w4d, bias)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, w4d),
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen/cuDNN/CNNL'} depthwise conv2d ({device})"
                },
            )
        )

    if name == "q6k_gemv":
        records, x = args
        n, g, _ = records.shape

        def eager_q6k(rec_u8, x_in):
            rec_i32 = rec_u8.to(torch.int32)
            ql = rec_i32[:, :, 0:128].view(n, g, 2, 64)
            qh = rec_i32[:, :, 128:192].view(n, g, 2, 32)
            sc = ((rec_i32[:, :, 192:208] ^ 128) - 128).to(torch.float32).view(n, g, 2, 8)
            d_lo = rec_i32[:, :, 208]
            d_hi = rec_i32[:, :, 209]
            d_u16 = (d_lo | (d_hi << 8)).to(torch.int16).view(torch.float16).to(torch.float32)
            q1 = (((ql[:, :, :, 0:32] & 15) | (((qh >> 0) & 3) << 4)) - 32).to(torch.float32)
            q2 = (((ql[:, :, :, 32:64] & 15) | (((qh >> 2) & 3) << 4)) - 32).to(torch.float32)
            q3 = ((((ql[:, :, :, 0:32] >> 4) & 15) | (((qh >> 4) & 3) << 4)) - 32).to(torch.float32)
            q4 = ((((ql[:, :, :, 32:64] >> 4) & 15) | (((qh >> 6) & 3) << 4)) - 32).to(torch.float32)
            q_all = torch.stack((q1, q2, q3, q4), dim=3).reshape(n, g, 2, 8, 16)
            w = (q_all * sc.unsqueeze(-1)).reshape(n, g, 256) * d_u16.unsqueeze(-1)
            abs_x = x_in.abs()
            peak = abs_x.amax(dim=-1, keepdim=True)
            first_idx = torch.where(
                abs_x == peak,
                torch.arange(256, device=x_in.device).unsqueeze(0),
                torch.full_like(abs_x, 256, dtype=torch.long),
            ).amin(dim=-1, keepdim=True)
            extreme = torch.gather(x_in, -1, first_idx)
            inv = torch.where(peak == 0, torch.zeros_like(extreme), -127.0 / extreme)
            ds = torch.where(peak == 0, torch.zeros_like(extreme), 1.0 / inv)
            x_q8 = torch.clamp(torch.round(x_in * inv), -128.0, 127.0) * ds
            return torch.mv(w.reshape(n, g * 256), x_q8.reshape(g * 256))

        fn = torch.compile(eager_q6k) if is_inductor else eager_q6k

        def launch():
            state["out"] = fn(records, x)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen'} Q6_K dequant+mv ({device})"
                },
            )
        )

    if name == "mxfp4_gemm":
        a, sa, b, sb = args
        m, g, _ = a.shape
        n = b.shape[2]
        lut = torch.tensor(E2M1_TABLE.astype(np.float32), device=device, dtype=torch.float32)

        def eager_mxfp4(a_u8, sa_u8, b_u8, sb_u8):
            ai = a_u8.to(torch.int32)
            bi = b_u8.to(torch.int32)
            a_c = torch.stack((ai & 15, (ai >> 4) & 15), dim=-1).reshape(m, g, 32)
            b_c = torch.stack((bi & 15, (bi >> 4) & 15), dim=2).reshape(g, 32, n)
            sa_f = torch.ldexp(
                torch.ones_like(sa_u8, dtype=torch.float32),
                sa_u8.to(torch.int32) - 127,
            )
            sb_f = torch.ldexp(
                torch.ones_like(sb_u8, dtype=torch.float32),
                sb_u8.to(torch.int32) - 127,
            )
            af = (lut[a_c] * sa_f.unsqueeze(-1)).reshape(m, g * 32)
            bf = (lut[b_c] * sb_f.unsqueeze(1)).reshape(g * 32, n)
            return torch.matmul(af, bf)

        fn = torch.compile(eager_mxfp4) if is_inductor else eager_mxfp4

        def launch():
            state["out"] = fn(a, sa, b, sb)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, lut),
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen/BLAS'} MXFP4 dequant+matmul ({device})"
                },
            )
        )

    if name == "awq_int4_gemm":
        x, qweight, scales, qzeros = args
        k, _ = qweight.shape
        g, n = scales.shape
        group_size = k // g
        shifts = torch.tensor(AWQ_SHIFTS, device=device, dtype=torch.int32)

        def eager_awq(x_h, qw_i32, sc_h, qz_i32):
            w_u4 = (torch.bitwise_right_shift(qw_i32.unsqueeze(-1), shifts) & 15).reshape(
                g, group_size, n
            )
            z_u4 = (torch.bitwise_right_shift(qz_i32.unsqueeze(-1), shifts) & 15).reshape(
                g, 1, n
            )
            w_h = ((w_u4 - z_u4).to(torch.float16) * sc_h.unsqueeze(1)).reshape(k, n)
            return torch.matmul(x_h, w_h)

        fn = torch.compile(eager_awq) if is_inductor else eager_awq

        def launch():
            state["out"] = fn(x, qweight, scales, qzeros)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, shifts),
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen/BLAS'} AWQ int4 dequant+matmul ({device})"
                },
            )
        )

    if name == "cross_entropy":
        logits, targets, grad_loss = args
        targets_i64 = targets.to(torch.int64)

        def eager_ce(x, t, g):
            req = x.detach().requires_grad_(True)
            loss = F.cross_entropy(req.float(), t, reduction="none")
            (dx,) = torch.autograd.grad(loss, req, grad_outputs=g)
            return loss, dx

        fn = torch.compile(eager_ce) if is_inductor else eager_ce

        def launch():
            state["out"] = fn(logits, targets_i64, grad_loss)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, targets_i64),
                metadata={"library": f"PyTorch {'Inductor' if is_inductor else 'ATen'} cross-entropy"},
            )
        )

    if name == "log_softmax_kl":
        logits, target = args

        def eager_lskl(x, p):
            lp = F.log_softmax(x, dim=-1)
            kl = F.kl_div(lp, p, reduction="none").sum(dim=-1)
            return lp, kl

        fn = torch.compile(eager_lskl) if is_inductor else eager_lskl

        def launch():
            state["out"] = fn(logits, target)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={
                    "library": f"PyTorch {'Inductor fused' if is_inductor else 'ATen'} log_softmax+kl_div ({device})"
                },
            )
        )

    if name == "layer_norm_welford":
        x, gain, offset, eps = args
        norm_shape = (x.shape[-1],)

        def eager_ln(x_in, g_in, b_in):
            return F.layer_norm(x_in, norm_shape, g_in, b_in, eps)

        fn = torch.compile(eager_ln) if is_inductor else eager_ln

        def launch():
            state["out"] = fn(x, gain, offset)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={
                    "library": f"PyTorch {'Inductor' if is_inductor else 'ATen'} LayerNorm ({device})"
                },
            )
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

        fn = torch.compile(eager_qk) if is_inductor else eager_qk

        def launch():
            state["out"] = fn(q, k, qw, kw, cos, sin)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=args,
                metadata={
                    "library": f"PyTorch {'Inductor fused' if is_inductor else 'ATen'} QK-RMSNorm+RoPE"
                },
            )
        )

    raise KeyError((name, impl))


def group7_claim(
    name: str,
    impl: str,
    device_kinds: tuple[str, ...],
    description: str = "",
    *,
    semantic_tiers: Sequence[SemanticTier] = (),
) -> ProviderClaim:
    return ProviderClaim(
        tag="group7/" + name,
        implementation=impl,
        device_kinds=device_kinds,
        prepare=partial(prepare_pytorch_group7, name, impl),
        description=description,
        semantic_tiers=tuple(semantic_tiers),
    )


def prepare_oracle_pytorch(impl: str, case, data, env, *, oracle, tags: Sequence[str] = ()):
    import torch

    from ..exits import resolve_backend_device
    from ..model import PreparedCall
    from ..workloads._domain_common import transfer_tensors

    device = resolve_backend_device(env, impl, tags=tags)
    args = transfer_tensors(data, device)
    is_inductor = impl == "inductor"
    tensor_mask = tuple(isinstance(x, torch.Tensor) for x in args)
    tensor_args = tuple(x for x, is_t in zip(args, tensor_mask) if is_t)

    def eager_tensors(*moved_tensors):
        it = iter(moved_tensors)
        full = tuple(next(it) if is_t else orig for orig, is_t in zip(args, tensor_mask))
        return oracle(case, full)

    fn = torch.compile(eager_tensors) if is_inductor else eager_tensors
    state: dict[str, object] = {}

    def launch():
        state["out"] = fn(*tensor_args)

    return attach_device_call(
        PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=args,
            metadata={
                "library": f"PyTorch {'Inductor' if is_inductor else 'ATen'} ({device})"
            },
        )
    )
