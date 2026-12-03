"""Shape parameters of the registered input factories, including packed units."""
from ..variants import ShapeSemantics


SEMANTICS = {}
FLOATS = ("float16", "bfloat16", "float32", "float64")


def declare(names, dtype, *, feature="", reduction="", batch="", rank=None,
            dtypes=None, multiples=None, **defaults):
    if dtypes is None:
        dtypes = FLOATS[:3] if dtype in FLOATS else ()
    axes = {key: role for role, keys in (
        ("batch", batch), ("feature", feature), ("reduction", reduction)
    ) for key in keys.split()}
    for name in names.split():
        SEMANTICS[name] = ShapeSemantics(
            axes=axes, dtype=dtype, defaults=defaults, multiples=multiples or {},
            batch_axis=rank, dtypes=dtypes,
        )


declare("softmax", "float16", batch="rows", reduction="columns", rank="rows", dtypes=FLOATS)
declare("relu", "float16", batch="rows", feature="columns", rank="rows", dtypes=FLOATS)
declare("weighted_rms_norm", "float32", batch="rows", reduction="columns", rank="rows", dtypes=FLOATS)
declare("cpu/relu cpu/swiglu cpu/adamw", "float32", batch="rows", feature="columns", rank="rows", dtypes=FLOATS)
declare("cpu/prefix_sum", "float32", batch="rows", reduction="columns", rank="rows", dtypes=FLOATS)
declare("cpu/embedding cpu/transpose cpu/jagged_mean", "float32", feature="rows columns")
declare("cpu/csr_spmv", "float32", batch="rows", reduction="columns")
declare("cpu/histogram", "int64", reduction="rows", feature="columns")
declare("mlu/gelu mlu/relu", "float16", batch="rows", feature="columns")
declare("mlu/softmax mlu/layer_norm mlu/matmul", "float16", batch="rows", reduction="columns")
declare("advanced/scaled_fp8_gemm", "float8_e4m3fn", feature="size")
declare("advanced/fused_linear_cross_entropy advanced/mamba3_siso_step", "bfloat16", batch="size")
declare("advanced/mamba3_siso_forward", "bfloat16", reduction="size")
declare("advanced/flash_attention_bias advanced/flash_varlen_attention advanced/chunk_retention "
        "advanced/flash_attention_inline advanced/flash_attention_select "
        "advanced/flash_attention_full_causal_stream advanced/paged_gqa_f16_reduction", "float16", reduction="size")

declare("group7/sliding_window_attention", "float16", batch="batch", feature="head_dim", reduction="seq")
declare("group7/alibi_attention group7/retention_recurrence",
        "bfloat16", batch="batch", reduction="seq", feature="head_dim")
declare("group7/attention_unscaled_max", "bfloat16", batch="batch", reduction="seq", feature="head_dim", rank="batch")
declare("corpus/cutile/grouped_flash_decode", "bfloat16", reduction="seq", seq=8192)
declare("corpus/mojo/paged_mla_decode_partials", "float16", reduction="pages", pages=512)
declare("corpus/triton/flash_attention_backward", "float16", reduction="seq", seq=2048)
declare("corpus/weft/causal_attention_f32 corpus/weft/causal_linear_attention_f32",
        "float32", batch="batch", reduction="seq", feature="head_dim")
declare("group7/embedding_bag", "float32", batch="bags", reduction="max_bag", feature="vocab dim")
declare("group7/index_add", "float32", feature="rows dim", reduction="updates")
declare("group7/topk_rows", "float32", batch="rows", reduction="cols")
declare("group7/radix_pass", "int32", batch="rows", feature="cols")
declare("corpus/triton/flaggems_histogram", "float32", reduction="samples")
declare("corpus/mojo/rotary_embedding_equivalent_index", "float16", batch="tokens", feature="dim",
        multiples={"dim": 2})
declare("group7/gemm_nt", "float16", feature="m n", reduction="k")
declare("group7/triangular_solve", "float32", batch="batch", reduction="n", feature="rhs")
declare("group7/depthwise_conv2d", "float32", batch="batch", feature="height width channels")
declare("corpus/mojo/qkv_projection", "float16", batch="tokens", feature="proj", reduction="hidden")
declare("corpus/triton/moe_expert_projection", "bfloat16", batch="tokens", feature="out", reduction="hidden")
declare("corpus/weft/i8_gemv_bias corpus/weft/i8_gemm_bias", "int8", feature="n m", reduction="k")
declare("group7/q6k_gemv", "mixed", feature="n", reduction="k", multiples={"k":256})
declare("group7/mxfp4_gemm", "mixed", feature="m n", reduction="k", multiples={"k":32})
declare("group7/awq_int4_gemm", "mixed", feature="m n", reduction="k", multiples={"k":128, "n":8})
declare("corpus/weft/q4_k_projection corpus/weft/q4_k_projection_ime", "mixed", feature="n",
        reduction="k", multiples={"k":256})
declare("corpus/mojo/selective_state_scan", "float32", batch="batch", reduction="length")
declare("group7/cross_entropy", "bfloat16", batch="rows", reduction="vocab", rank="rows")
declare("group7/log_softmax_kl", "float32", batch="rows", reduction="vocab", rank="rows")
declare("group7/layer_norm_welford", "float32", batch="rows", reduction="cols", rank="rows")
declare("group7/qk_norm_rope", "bfloat16", batch="batch", feature="seq")
declare("rms_norm_backward", "bfloat16", batch="rows", reduction="cols", rank="rows")
declare("corpus/triton/fused_add_rms_norm corpus/mojo/dropout_residual_rms_norm "
        "corpus/mojo/layer_norm_backward", "bfloat16", batch="rows", reduction="cols")
declare("rvv/gemm", "float32", feature="m n", reduction="k")
declare("rvv/rms_norm", "float32", batch="m", reduction="k")
declare("rvv/q4_projection", "mixed", feature="m n", reduction="k", multiples={"k":256})
declare("rvv/q4_dot rvv/q8_quantize", "mixed", reduction="k", multiples={"k":256})

# Program inputs whose original Case only names the author profile.
declare("program/relu", "float16", batch="rows", feature="cols", rank="rows", dtypes=FLOATS, rows=64, cols=1024)
declare("program/softmax", "float16", batch="rows", reduction="cols", rank="rows", dtypes=FLOATS, rows=64, cols=1024)
declare("program/transpose", "float16", feature="rows cols", rows=127, cols=257)
declare("program/embedding", "bfloat16", feature="vocab dim", batch="tokens", vocab=1024, dim=128, tokens=4096)
declare("program/layer_norm", "float32", batch="rows", reduction="cols", rank="rows", dtypes=FLOATS, rows=64, cols=1024)
declare("program/gemm", "float16", feature="m n", reduction="k", rank="", dtypes=FLOATS, m=128, n=192, k=256)
declare("program/batched_gemm", "bfloat16", batch="groups", feature="m n", reduction="k", rank="groups",
        dtypes=FLOATS, groups=4, m=128, n=192, k=256)
declare("program/histogram", "float32", reduction="samples", samples=65536)
declare("program/swiglu", "bfloat16", batch="rows", feature="cols", rank="rows", rows=64, cols=1024)
declare("program/rope", "float16", batch="groups", feature="seq dim", groups=2, seq=128, dim=128, multiples={"dim":2})
declare("program/jagged_mean", "float32", feature="dim", batch="segments", segments=512, dim=128)
declare("program/cumsum", "float32", batch="rows", reduction="cols", rows=64, cols=1024)
declare("program/batch_norm", "float16", batch="groups", feature="channels", reduction="length", groups=4, channels=16, length=128)
declare("program/group_norm_backward", "float16", batch="groups", reduction="length", groups=32, length=1024)
declare("program/adamw", "float32", feature="size", size=65536)
declare("program/cholesky", "float32", batch="groups", reduction="order", groups=16, order=16)
declare("program/dropout", "float16", batch="rows", feature="cols", rows=64, cols=1024)
declare("program/attention", "bfloat16", batch="groups", reduction="seq", feature="dim", groups=2, seq=256, dim=64)
declare("program/paged_decode", "float16", reduction="pages", feature="dim", pages=32, dim=64)
declare("program/mamba_chunk_state", "bfloat16", batch="groups", reduction="chunks", groups=2, chunks=4)
declare("program/gated_delta", "bfloat16", batch="groups", reduction="seq", groups=2, seq=128)
declare("program/csr_spmv", "float32", batch="rows", rows=32768)
declare("program/ragged_gemm", "float16", reduction="k", feature="n", k=256, n=192)
declare("program/int8_gemm", "int8", feature="m n", reduction="k", m=128, n=192, k=256)
declare("program/causal_convolution", "float16", batch="groups", feature="channels length", groups=2, channels=16, length=256)
declare("program/moe_alignment", "int32", batch="tokens", tokens=4096)
declare("program/nonzero", "float32", batch="rows", feature="cols", rows=64, cols=4096)
declare("program/causal_linear_attention", "float32", batch="groups", reduction="seq", groups=2, seq=256)
declare("program/fp8_gemm", "mixed", feature="m n", reduction="blocks", m=128, n=128, blocks=8)
declare("program/q4_projection", "mixed", feature="rows", reduction="blocks", rows=128, blocks=4)
