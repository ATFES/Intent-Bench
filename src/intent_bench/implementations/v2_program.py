"""Bind the installed V2 kernel to the existing author's exact input buffers."""
from functools import partial
import re

from compilerinfra_bench import SentinelGuard, seed_sentinel

from ..exits import resolve_backend_device, v2_exit_names
from ..model import Implementation, PreparedCall


CATALOG = {"rotary_embedding_equivalent_index", "qkv_projection", "selective_state_scan"}
CONTRACTIONS = {"gemm", "batched_gemm", "ragged_gemm", "int8_gemm", "fp8_gemm", "q4_projection", "mamba_chunk_state"}
RECURRENCES = {"cholesky", "causal_convolution", "gated_delta", "causal_linear_attention"}
MIXED = {"attention", "paged_decode"}


def registrations(name):
    if (
        name not in CONTRACTIONS
        and name not in CATALOG
        and name not in RECURRENCES
        and name not in MIXED
        and name
        not in {
            "relu",
            "transpose",
            "swiglu",
            "dropout",
            "adamw",
            "rope",
            "softmax",
            "layer_norm",
            "batch_norm",
            "group_norm_backward",
            "cumsum",
            "embedding",
            "csr_spmv",
            "jagged_mean",
            "histogram",
            "nonzero",
            "moe_alignment",
        }
    ):
        return {}
    return {
        "intent-v2:" + backend: Implementation(
            "intent-v2:" + backend, partial(prepare, name, backend)
        )
        for backend in v2_exit_names()
    }


def prepare(name, backend, case, values, env):
    device = resolve_backend_device(env, backend, is_v2_exit=True)
    if name in CATALOG:
        args = values.arguments
        if device != "cpu":
            if device.startswith("mlu:"):
                import torch_mlu
            args = tuple(v.to(device) for v in args)
        call = bind(name, backend, args, env, device)
        if device.startswith("cuda:"):
            result = call.result
            call.result = lambda: result().cpu()
        return call
    args = author_arguments(values, device)
    if name == "moe_alignment":
        from intent.examples.kernels.routing.moe_align import BLOCK_SIZE, EXPERT_BLOCKS
        import numpy as np

        if device == "cpu":
            blocks = np.full(EXPERT_BLOCKS, -1, dtype=np.int32)
        else:
            import torch

            blocks = torch.full((EXPERT_BLOCKS,), -1, device=device, dtype=torch.int32)
        call = bind("moe_alignment_into", backend, (*args, blocks), env, device)
        raw_result = call.result

        def _check_moe_tail():
            out = raw_result()
            if isinstance(out, dict):
                experts, total = out["expert_blocks"], out["total_padded"]
            else:
                _, experts, total = out
            active = int(total.reshape(-1)[0]) // BLOCK_SIZE
            tail_len = int(experts.shape[0]) - active
            mask = np.zeros(int(experts.shape[0]), dtype=bool)
            if tail_len > 0:
                mask[active:] = True
            return experts, mask

        guard = call.sentinel_guard or SentinelGuard()
        call.sentinel_guard = guard
        orig_verify = guard.verify

        def _verify_with_tail():
            checked, err = orig_verify()
            if err is not None:
                return checked, err
            experts, mask = _check_moe_tail()
            temp = SentinelGuard()
            temp.expect_unwritten(experts, mask, np.int32(-1), label="expert_blocks[active:]")
            n, tail_err = temp.verify()
            return checked + n, tail_err

        guard.verify = _verify_with_tail
        result = call.result

        def output():
            routes, experts, total = result()
            return {"route_ids": routes, "expert_blocks": experts, "total_padded": total, "block_size": BLOCK_SIZE}

        call.result = output
        call.metadata["caller_output"] = "expert_blocks"
        return call
    symbol = (
        "batched_gemm_subnormal_ftz"
        if name == "batched_gemm" and case.parameters.get("allow_subnormal_ftz")
        else name
    )
    call = bind(symbol, backend, args, env, device)
    if name == "nonzero":
        result = call.result
        call.result = lambda: dict(zip(("indices", "counts"), result(), strict=True))
    return call


def author_arguments(values, device):
    from intent.examples.programs.inputs import Array

    if device == "cpu":
        args = [x.to_numpy() if isinstance(x, Array) else x for x in values["arguments"]]
    else:
        import torch

        if device.startswith("mlu:"):
            import torch_mlu
        dtypes = {
            "f16": torch.float16,
            "bf16": torch.bfloat16,
            "f32": torch.float32,
            "i32": torch.int32,
            "i64": torch.int64,
            "i8": torch.int8,
            "u8": torch.uint8,
        }
        if any(isinstance(x, Array) and x.dtype == "f8e4m3fn" for x in values["arguments"]):
            dtypes["f8e4m3fn"] = torch.float8_e4m3fn

        def transfer(x):
            if not isinstance(x, Array):
                return x
            if device.startswith("mlu") and x.dtype == "f8e4m3fn":
                raw = torch.frombuffer(x.data, dtype=torch.uint8).reshape(x.shape).to(device)
                return raw.view(dtypes[x.dtype])
            return torch.frombuffer(x.data, dtype=dtypes[x.dtype]).reshape(x.shape).to(device)

        args = [transfer(x) for x in values["arguments"]]
    return args


def _parse_ir_permissions(ir_text: str) -> list[str]:
    found: list[str] = []
    if "kir.author_fastmath" in ir_text:
        found.append("kir.author_fastmath")
    for m in re.finditer(r'"denormal-fp-math"\s*=\s*"([^"]+)"', ir_text):
        val = m.group(1)
        if val not in ("ieee", "ieee,ieee") and f"denormal-fp-math={val}" not in found:
            found.append(f"denormal-fp-math={val}")
    for m in re.finditer(r'kir\.normalization\s*=\s*"([^"]+)"', ir_text):
        val = m.group(1)
        if val != "source" and f"kir.normalization={val}" not in found:
            found.append(f"kir.normalization={val}")
    if "allow_subnormal_ftz" in ir_text:
        found.append("allow_subnormal_ftz")
    for m in re.finditer(r"fastmath<([^>]+)>", ir_text):
        flags = m.group(1)
        if flags != "none" and f"fastmath<{flags}>" not in found:
            found.append(f"fastmath<{flags}>")
    return found


def extract_v2_permissions(kernel, call, args, backend: str) -> dict:
    """Read active numerical permissions and citations from artifact receipt or parsed IR."""
    receipt = getattr(call, "receipt", None) or getattr(getattr(call, "artifact", None), "receipt", None)
    if isinstance(receipt, dict):
        for key in ("numerical_permissions", "permissions", "effective_permissions"):
            if isinstance(receipt.get(key), dict):
                return dict(receipt[key])
    cached = getattr(kernel, "_bench_permissions_cache", None)
    if cached is not None:
        return dict(cached)

    members = []
    if hasattr(kernel, "args"):
        members.append((kernel, args, None))
    elif hasattr(kernel, "bind"):
        steps, _ = kernel.bind(*args)
        for _, member in steps:
            if hasattr(member, "kernel"):
                members.append((member.kernel, member.inputs, member.outputs))

    fastmath = "none"
    denormal_mode = "ieee,ieee"
    deviations = []
    seen_devs = set()
    ir_perms: list[str] = []
    for mk, m_in, m_out in members:
        with mk.compilation_target(*m_in, outputs=m_out) as target:
            ex = target.describe().get("exits", {}).get(backend, {})
            num = ex.get("numerical", {})
            if num.get("fastmath", "none") != "none":
                fastmath = num["fastmath"]
            if num.get("denormal_mode", "ieee,ieee") not in ("ieee", "ieee,ieee"):
                denormal_mode = num["denormal_mode"]
            for ref in ex.get("semantic_references", ()):
                if ref.get("reference_default") and ref.get("effective") != ref.get("reference_default"):
                    if ref["id"] not in seen_devs:
                        seen_devs.add(ref["id"])
                        deviations.append(
                            {
                                "id": ref["id"],
                                "effective": ref["effective"],
                                "reference_default": ref["reference_default"],
                                "citation": ref.get("citation", ""),
                                "reason": ref.get("reason", ""),
                                "source": ref.get("source", ""),
                            }
                        )
            raw_ir = mk.root if mk.root is not None else mk.compiler.root_ir(mk.source)
            for item in _parse_ir_permissions(raw_ir.decode("utf-8", errors="replace")):
                if item not in ir_perms:
                    ir_perms.append(item)

    result = {
        "backend": backend,
        "fastmath": fastmath,
        "denormal_mode": denormal_mode,
        "ir_permissions": ir_perms,
        "deviations": deviations,
    }
    try:
        kernel._bench_permissions_cache = result
    except Exception:
        pass
    return result


def _try_allocate_sentinel_outputs(kernel, args, device: str, guard: SentinelGuard):
    if not hasattr(kernel, "args"):
        return None
    outs = [a for a in kernel.args if a["direction"] == "Out"]
    if not outs:
        return None
    if str(device).startswith("mlu") and any(o["dtype"] == "f8e4m3fn" for o in outs):
        return None
    non_outs = [a for a in kernel.args if a["direction"] != "Out"]
    if len(non_outs) != len(args):
        return None
    dim_map = {}
    sample = None
    for spec, val in zip(non_outs, args):
        if spec["direction"] == "Scalar":
            continue
        if sample is None:
            sample = val
        for axis, extent in zip(spec["dims"], val.shape):
            if not isinstance(axis, int):
                dim_map[axis] = int(extent)
    if sample is None:
        return None
    shapes = []
    for out_spec in outs:
        resolved = []
        for d in out_spec["dims"]:
            if isinstance(d, int):
                resolved.append(d)
            elif d in dim_map:
                resolved.append(dim_map[d])
            else:
                return None
        shapes.append((resolved, out_spec["dtype"], out_spec["name"]))
    import numpy as np

    if isinstance(sample, np.ndarray):
        bufs = [guard.allocate_numpy(sh, dt, label=nm) for sh, dt, nm in shapes]
    else:
        bufs = [guard.allocate_torch(sh, dt, sample.device, label=nm) for sh, dt, nm in shapes]
    return bufs[0] if len(bufs) == 1 else tuple(bufs)


def bind(name, backend, args, env, device):
    from intentdsl import examples

    mutable = {
        "adamw": (1, 2, 3),
        "rope": (0, 1),
        "batch_norm": (3, 4),
        "cholesky": (0,),
        "moe_alignment_into": (1,),
    }.get(name, ())
    return bind_definition(
        getattr(examples, name),
        backend,
        args,
        env,
        device,
        author_program=name,
        mutable_indices=mutable,
    )


def bind_definition(
    definition,
    backend: str,
    args,
    env,
    device: str,
    *,
    author_program: str | None = None,
    mutable_indices: tuple[int, ...] = (),
    configuration=None,
    extra_metadata: dict | None = None,
):
    import intentdsl

    options = env.options.get("compilerinfra", {})
    math_kwargs = {k: options[k] for k in ("fpmath_mode", "fast_math", "denormal_fp_math", "numerics") if k in options}
    cfg = options.get("configuration") if configuration is None else configuration
    kernel = intentdsl.jit(
        definition,
        backend=backend,
        library=options.get("library"),
        configuration=cfg,
        **math_kwargs,
    )
    original = [(args[i], args[i].clone() if hasattr(args[i], "clone") else args[i].copy()) for i in mutable_indices]
    guard = SentinelGuard()
    prebound_outputs = _try_allocate_sentinel_outputs(kernel, args, device, guard)

    measured = {"artifact_file": options["artifact_file"]} if options.get("artifact_file") else {}
    if prebound_outputs is not None:
        call = kernel.prepare(*args, outputs=prebound_outputs, **measured)
    else:
        call = kernel.prepare(*args, **measured)
    if "row_id" in options:
        call = call.bind_row(options["row_id"])

    input_ids = {
        id(v)
        for v in args
        if not isinstance(v, (int, float, bool))
    }

    def _seed_program_outputs():
        out = call.result()
        leaves = out if isinstance(out, (tuple, list)) else (out,)
        for leaf in leaves:
            if id(leaf) not in input_ids:
                seed_sentinel(leaf)

    def reset():
        for dest, value in original:
            if device == "cpu" and not hasattr(dest, "copy_"):
                dest[...] = value
            else:
                dest.copy_(value)
        if prebound_outputs is not None:
            guard.reset()
        else:
            _seed_program_outputs()

    metadata = {}
    if author_program is not None:
        metadata["author_program"] = author_program
    if extra_metadata:
        metadata.update(extra_metadata)

    def compile_fn():
        call.compile()
        metadata["cold_compile"] = call.compilation_report()

    execute = getattr(call, "execute", call.launch)
    prepared = PreparedCall(
        execute,
        call.result,
        device=device,
        compile=compile_fn,
        tuning_report=call.tuning_report,
        reset=reset,
        metadata=metadata,
        sentinel_guard=guard,
        permissions=lambda: extract_v2_permissions(kernel, call, args, backend),
    )
    if device == "cpu":
        from .native_sampling import sample_timer
        from .native_sequence import NativeSequence

        timer = None

        def measure(settings):
            nonlocal timer
            if timer is None:
                timer = NativeSequence((call,))
            return sample_timer(timer, settings, reset if original else (lambda: None), metadata=metadata)

        prepared.native_measure = measure
        prepared.close = lambda: timer and timer.close()
        prepared.timing = "cpu_native_monotonic"
    elif device.startswith("mlu:"):
        from .mlu_rows import timer
        import torch

        stream = torch.mlu.current_stream(device)
        prepared.synchronize = stream.synchronize
        prepared.native_measure = lambda settings: timer(execute, stream, settings, reset if original else None)
        prepared.timing = "cnrt_notifier"
        from ..workloads.programs import _tree

        prepared.result = lambda: _tree(call.result(), lambda v: v.cpu())
    return prepared
