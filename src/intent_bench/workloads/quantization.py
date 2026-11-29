"""Quantized projection and block-scaled matrix multiplication workloads."""

from __future__ import annotations

import sys
import numpy as np

from ..model import Case, PreparedCall
from ._domain_common import (
    build_group7_workload,
    register_group7_domain,
    transfer_tensors,
)

AWQ_SHIFTS = (0, 16, 4, 20, 8, 24, 12, 28)
E2M1_TABLE = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=np.float64,
)


def _spec(*, family: str, baselines: tuple[str, ...], oracle: str, cases):
    frame = sys._getframe(1)
    return {
        "family": family,
        "baselines": baselines,
        "oracle": oracle,
        "cases": cases,
        "default_baseline": None,
        "source_file": frame.f_code.co_filename,
        "source_line": frame.f_lineno,
    }


SPECS = {
    "q6k_gemv": _spec(
        family="quantized",
        baselines=("ggml", "inductor", "aten:cpu", "torch"),
        oracle="intent_bench.workloads.quantization:_oracle",
        cases=lambda: [Case("4096x4096-q6k", dict(n=4096, k=4096))],
    ),
    "mxfp4_gemm": _spec(
        family="quantized",
        baselines=("inductor", "aten:cpu", "torch"),
        oracle="intent_bench.workloads.quantization:_oracle",
        cases=lambda: [Case("512x4096x4096-mxfp4", dict(m=512, n=4096, k=4096))],
    ),
    "awq_int4_gemm": _spec(
        family="quantized",
        baselines=("inductor", "aten:cpu", "torch"),
        oracle="intent_bench.workloads.quantization:_oracle",
        cases=lambda: [
            Case(
                "256x4096x4096-g128-awq",
                dict(m=256, n=4096, k=4096, group_size=128),
            )
        ],
    ),
}


def register(suite):
    register_group7_domain(suite, factory="intent_bench.workloads.quantization:build", specs=SPECS)


def _inputs(name, case, seed):
    import torch

    p = case.parameters
    rng = np.random.default_rng(seed)

    if name == "q6k_gemv":
        n, k = p["n"], p["k"]
        g = k // 256
        records = rng.integers(0, 256, size=(n, g, 210), dtype=np.uint8)
        scales_i8 = rng.integers(-16, 17, size=(n, g, 16), dtype=np.int8)
        records[:, :, 192:208] = scales_i8.view(np.uint8)
        d_f16 = rng.uniform(0.002, 0.01, size=(n, g)).astype("<f2")
        records[:, :, 208:210] = d_f16.view(np.uint8).reshape(n, g, 2)
        x = rng.uniform(-1.0, 1.0, size=(g, 256)).astype(np.float32)
        return (torch.from_numpy(records), torch.from_numpy(x))

    if name == "mxfp4_gemm":
        m, n, k = p["m"], p["n"], p["k"]
        g = k // 32
        a = rng.integers(0, 256, size=(m, g, 16), dtype=np.uint8)
        b = rng.integers(0, 256, size=(g, 16, n), dtype=np.uint8)
        sa = rng.integers(123, 130, size=(m, g), dtype=np.uint8)
        sb = rng.integers(123, 130, size=(g, n), dtype=np.uint8)
        return (
            torch.from_numpy(a),
            torch.from_numpy(sa),
            torch.from_numpy(b),
            torch.from_numpy(sb),
        )

    if name == "awq_int4_gemm":
        m, n, k, group_size = p["m"], p["n"], p["k"], p["group_size"]
        g = k // group_size
        np_cols = n // 8
        x = (rng.standard_normal((m, k), dtype=np.float32) * 0.5).astype(np.float16)
        w_u4 = rng.integers(0, 16, size=(k, np_cols, 8), dtype=np.uint32)
        z_u4 = rng.integers(6, 10, size=(g, np_cols, 8), dtype=np.uint32)
        qw = np.zeros((k, np_cols), dtype=np.uint32)
        qz = np.zeros((g, np_cols), dtype=np.uint32)
        for lane, sh in enumerate(AWQ_SHIFTS):
            qw |= w_u4[:, :, lane] << np.uint32(sh)
            qz |= z_u4[:, :, lane] << np.uint32(sh)
        scales = rng.uniform(0.005, 0.03, size=(g, n)).astype(np.float16)
        return (
            torch.from_numpy(x),
            torch.from_numpy(qw.view(np.int32)),
            torch.from_numpy(scales),
            torch.from_numpy(qz.view(np.int32)),
        )

    raise KeyError(name)


def _dequant_q6k_spec(records_np: np.ndarray) -> np.ndarray:
    """Independent GGUF block_q6_K specification decoder (210B -> 256 float64 values)."""
    n, g, _ = records_np.shape
    ql = records_np[:, :, 0:128]
    qh = records_np[:, :, 128:192]
    scales = records_np[:, :, 192:208].view(np.int8).astype(np.float64)
    d = records_np[:, :, 208:210].copy().view("<f2").reshape(n, g).astype(np.float64)
    out = np.empty((n, g, 256), dtype=np.float64)
    for half in range(2):
        ql_h = ql[:, :, 64 * half : 64 * (half + 1)]
        qh_h = qh[:, :, 32 * half : 32 * (half + 1)]
        sc_h = scales[:, :, 8 * half : 8 * (half + 1)]
        q1 = ((ql_h[:, :, 0:32] & 0xF) | (((qh_h >> 0) & 3) << 4)).astype(np.int32) - 32
        q2 = ((ql_h[:, :, 32:64] & 0xF) | (((qh_h >> 2) & 3) << 4)).astype(np.int32) - 32
        q3 = ((ql_h[:, :, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int32) - 32
        q4 = ((ql_h[:, :, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int32) - 32
        for isub in range(2):
            sl = slice(16 * isub, 16 * (isub + 1))
            base = 128 * half
            out[:, :, base + 0 + sl.start : base + 0 + sl.stop] = (
                d[:, :, None] * sc_h[:, :, isub + 0, None] * q1[:, :, sl]
            )
            out[:, :, base + 32 + sl.start : base + 32 + sl.stop] = (
                d[:, :, None] * sc_h[:, :, isub + 2, None] * q2[:, :, sl]
            )
            out[:, :, base + 64 + sl.start : base + 64 + sl.stop] = (
                d[:, :, None] * sc_h[:, :, isub + 4, None] * q3[:, :, sl]
            )
            out[:, :, base + 96 + sl.start : base + 96 + sl.stop] = (
                d[:, :, None] * sc_h[:, :, isub + 6, None] * q4[:, :, sl]
            )
    return out


def _e8m0_to_f64(exp_u8: np.ndarray) -> np.ndarray:
    e = exp_u8.astype(np.int32)
    out = np.ldexp(1.0, e - 127)
    return np.where(e == 255, np.nan, out)


def _oracle(name, case, data):
    import torch

    is_fp64 = torch.empty((), dtype=torch.float32).dtype == torch.float64

    if name == "q6k_gemv":
        from ..references.quantization import q8_fields

        records, x = data
        w_f64 = _dequant_q6k_spec(records.numpy())
        scale, codes = q8_fields(x.detach().cpu().numpy().astype(np.float32))
        if is_fp64:
            x_q8_f64 = codes.astype(np.float64) * scale[:, None].astype(np.float64)
            res64 = np.einsum("ngk,gk->n", w_f64, x_q8_f64, dtype=np.float64)
            return torch.from_numpy(res64)
        x_q8_f32 = codes.astype(np.float32) * scale[:, None].astype(np.float32)
        res32 = np.einsum("ngk,gk->n", w_f64.astype(np.float32), x_q8_f32, dtype=np.float32)
        return torch.from_numpy(res32)

    if name == "mxfp4_gemm":
        a, sa, b, sb = (t.numpy() for t in data)
        m, g, _ = a.shape
        n = b.shape[2]
        a_codes = np.empty((m, g, 32), dtype=np.uint8)
        a_codes[:, :, 0::2] = a & 0xF
        a_codes[:, :, 1::2] = (a >> 4) & 0xF
        b_codes = np.empty((g, 32, n), dtype=np.uint8)
        b_codes[:, 0::2, :] = b & 0xF
        b_codes[:, 1::2, :] = (b >> 4) & 0xF
        a_f64 = E2M1_TABLE[a_codes] * _e8m0_to_f64(sa)[:, :, None]
        b_f64 = E2M1_TABLE[b_codes] * _e8m0_to_f64(sb)[:, None, :]
        if is_fp64:
            res64 = np.einsum(
                "mk,kn->mn",
                a_f64.reshape(m, g * 32),
                b_f64.reshape(g * 32, n),
                dtype=np.float64,
            )
            return torch.from_numpy(res64)
        res32 = np.einsum(
            "mk,kn->mn",
            a_f64.astype(np.float32).reshape(m, g * 32),
            b_f64.astype(np.float32).reshape(g * 32, n),
            dtype=np.float32,
        )
        return torch.from_numpy(res32)

    if name == "awq_int4_gemm":
        x_t, qweight_t, scales_t, qzeros_t = data
        qweight, qzeros = qweight_t.numpy(), qzeros_t.numpy()
        scales_np = scales_t.detach().cpu().to(torch.float16).numpy()
        k, np_cols = qweight.shape
        g, n = scales_np.shape
        group_size = k // g
        qw_u32 = qweight.view(np.uint32)
        qz_u32 = qzeros.view(np.uint32)
        w_u4 = np.empty((k, np_cols, 8), dtype=np.int32)
        z_u4 = np.empty((g, np_cols, 8), dtype=np.int32)
        for lane, sh in enumerate(AWQ_SHIFTS):
            w_u4[:, :, lane] = ((qw_u32 >> np.uint32(sh)) & np.uint32(0xF)).astype(np.int32)
            z_u4[:, :, lane] = ((qz_u32 >> np.uint32(sh)) & np.uint32(0xF)).astype(np.int32)
        w_u4 = w_u4.reshape(g, group_size, n)
        z_u4 = z_u4.reshape(g, 1, n)
        w_f16 = ((w_u4 - z_u4).astype(np.float32) * scales_np[:, None, :].astype(np.float32)).astype(np.float16)
        w_mat = torch.from_numpy(w_f16.reshape(k, n)).to(x_t.device)
        return (x_t.float() @ w_mat.float()).to(torch.float16)

    raise KeyError(name)


def _prepare_baseline(name, impl, case, data, env, device):
    import torch

    if impl == "ggml" and name == "q6k_gemv":
        from ..implementations.native_libraries import ggml

        records, x = data
        g, blk = x.shape
        packed = ggml(
            "q6_projection_packed",
            case,
            (records.numpy(), x.numpy().reshape(1, g * blk)),
            env,
        )
        orig_result = packed.result
        packed.result = lambda: torch.from_numpy(orig_result()).reshape(-1)
        return packed

    args = transfer_tensors(data, device)
    state: dict[str, object] = {}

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

        fn = torch.compile(eager_q6k) if impl == "inductor" else eager_q6k

        def launch():
            state["out"] = fn(records, x)

        return PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=args,
            metadata={
                "library": f"PyTorch {'Inductor' if impl == 'inductor' else 'ATen'} Q6_K dequant+mv ({device})"
            },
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

        fn = torch.compile(eager_mxfp4) if impl == "inductor" else eager_mxfp4

        def launch():
            state["out"] = fn(a, sa, b, sb)

        return PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=(args, lut),
            metadata={
                "library": f"PyTorch {'Inductor' if impl == 'inductor' else 'ATen/BLAS'} MXFP4 dequant+matmul ({device})"
            },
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

        fn = torch.compile(eager_awq) if impl == "inductor" else eager_awq

        def launch():
            state["out"] = fn(x, qweight, scales, qzeros)

        return PreparedCall(
            launch,
            lambda: state["out"],
            device=device,
            owners=(args, shifts),
            metadata={
                "library": f"PyTorch {'Inductor' if impl == 'inductor' else 'ATen/BLAS'} AWQ int4 dequant+matmul ({device})"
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
