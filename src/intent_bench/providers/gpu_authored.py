"""Authored CUDA GPU reference provider (Triton tutorials / Liger / TritonBench / NVIDIA TileGym)."""

from __future__ import annotations

from functools import partial

from compilerinfra_bench import ProviderClaim, ReferenceProvider, SemanticTier, attach_device_call

from ..model import EnvironmentUnavailable, PreparedCall
from ._common import program_claim

_PROGRAM_TRITON = (
    ("softmax", "Triton fused-softmax tutorial"),
    ("embedding", "Liger embedding lookup"),
    ("layer_norm", "Triton layer-norm tutorial"),
    ("gemm", "Triton matrix-multiplication tutorial"),
    ("swiglu", "Liger fused SwiGLU"),
    ("rope", "Liger RoPE, including layout conversion and InOut writeback"),
    ("jagged_mean", "TritonBench jagged mean"),
    ("paged_decode", "vLLM split-K paged GQA decode, including merge"),
    ("mamba_chunk_state", "state-spaces/mamba chunk state, FP32 states"),
    ("ragged_gemm", "Triton grouped TMA GEMM, including required weight transpose"),
    ("causal_convolution", "Meta Applied AI fused causal depthwise convolution and SiLU"),
    ("nonzero", "Triton kernels stable masked compaction, including mask packing and row counts"),
    ("causal_linear_attention", "TritonBench chunk linear attention, FP32 output and final state"),
)

_PROGRAM_CUTILE = (
    ("relu", "NVIDIA TileGym ReLU"),
    ("batched_gemm", "NVIDIA TileGym batched GEMM"),
    ("dropout", "NVIDIA TileGym xorshift dropout"),
    ("attention", "NVIDIA TileGym causal grouped-query FMHA"),
    ("gated_delta", "NVIDIA TileGym recurrent gated delta, including final state"),
    ("ragged_gemm", "NVIDIA TileGym grouped GEMM, unequal groups and prebound output slices"),
    ("moe_alignment", "NVIDIA TileGym MoE alignment, including workspace initialization and all stages"),
    ("fp8_gemm", "NVIDIA cuTile block-scaled E4M3 GEMM with E8M0 scales"),
)


def _prepare_elementwise_gpu(name: str, impl: str, case, inputs, env):
    import torch
    from ..implementations.gpu import prepare

    (x,) = inputs
    device = env.device
    if device == "auto":
        device = "cuda:0"
    if not device.startswith("cuda"):
        raise EnvironmentUnavailable(f"{impl} requires --device cuda:N")
    return prepare(name, impl, torch.from_numpy(x).to(device))


def _prepare_group7_gpu(name: str, impl: str, case, data, env):
    import torch
    from ..corpus import PROJECT_ROOT
    from ..corpus._common.loading import load_module
    from ..exits import resolve_backend_device
    from ..implementations.context import Context
    from ..source_support import tilegym_source
    from ..workloads._domain_common import transfer_tensors

    device = resolve_backend_device(env, impl, tags=("group7/" + name,))
    args = transfer_tensors(data, device)
    state: dict[str, object] = {}

    if name == "sliding_window_attention" and impl == "cutile":
        q, k, v, scale, window = args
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

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, module),
                metadata={"library": "NVIDIA TileGym tile_swa_attention"},
            )
        )

    if name == "attention_unscaled_max" and impl == "cutile":
        q, k, v, scale = args
        ctx = Context(env.compiler, PROJECT_ROOT, None, "cutile", environment=env)
        module = tilegym_source(
            ctx,
            "corpus/gpu/baselines/cutile/tilegym/attention/dense/attention.py",
            "group7_fmha_variant",
        )

        def launch():
            state["out"] = module.tile_fmha(q, k, v, scaling=scale, is_causal=True)

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, module),
                metadata={"library": "NVIDIA TileGym causal GQA FMHA"},
            )
        )

    if name == "cross_entropy" and impl == "triton":
        logits, targets, grad_loss = args
        targets_i64 = targets.to(torch.int64)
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

        return attach_device_call(
            PreparedCall(
                launch,
                lambda: state["out"],
                device=device,
                owners=(args, targets_i64, loss_buf),
                metadata={"library": "Liger fused Triton cross-entropy"},
            )
        )

    raise KeyError((name, impl))


PROVIDER = ReferenceProvider(
    name="gpu_authored",
    description="Authored Triton, Liger, TritonBench, and NVIDIA TileGym CUDA reference kernels.",
    implementation_descriptions={
        "triton": "Native Triton implementation.",
        "cutile": "Native cuTile implementation.",
    },
    claims=(
        *(
            program_claim(
                name,
                "triton",
                ("cuda",),
                desc,
                semantic_tiers=(
                    (
                        SemanticTier(
                            tier="welford",
                            implementation="triton",
                            device_kinds=("cuda",),
                            scoreboard_primary=False,
                            note="Centered variance; author program explicitly specifies raw moments E[x^2]-E[x]^2",
                        ),
                    )
                    if name == "layer_norm"
                    else ()
                ),
            )
            for name, desc in _PROGRAM_TRITON
        ),
        *(program_claim(name, "cutile", ("cuda",), desc) for name, desc in _PROGRAM_CUTILE),
        ProviderClaim(
            tag="group7/sliding_window_attention",
            implementation="cutile",
            device_kinds=("cuda",),
            prepare=partial(_prepare_group7_gpu, "sliding_window_attention", "cutile"),
        ),
        ProviderClaim(
            tag="group7/attention_unscaled_max",
            implementation="cutile",
            device_kinds=("cuda",),
            prepare=partial(_prepare_group7_gpu, "attention_unscaled_max", "cutile"),
        ),
        ProviderClaim(
            tag="group7/cross_entropy",
            implementation="triton",
            device_kinds=("cuda",),
            prepare=partial(_prepare_group7_gpu, "cross_entropy", "triton"),
        ),
        ProviderClaim(
            tag="softmax",
            implementation="triton",
            device_kinds=("cuda",),
            prepare=partial(_prepare_elementwise_gpu, "softmax", "triton"),
        ),
        ProviderClaim(
            tag="softmax",
            implementation="cutile",
            device_kinds=("cuda",),
            prepare=partial(_prepare_elementwise_gpu, "softmax", "cutile"),
        ),
        ProviderClaim(
            tag="relu",
            implementation="triton",
            device_kinds=("cuda",),
            prepare=partial(_prepare_elementwise_gpu, "relu", "triton"),
        ),
        ProviderClaim(
            tag="relu",
            implementation="cutile",
            device_kinds=("cuda",),
            prepare=partial(_prepare_elementwise_gpu, "relu", "cutile"),
        ),
    ),
)
