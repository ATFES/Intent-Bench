"""PyTorch Inductor and AOTInductor reference provider."""

from __future__ import annotations

from functools import partial

from compilerinfra_bench import ProviderClaim, ReferenceProvider

from ._common import group7_claim, prepare_oracle_pytorch, program_claim

_INDUCTOR_GROUP7 = (
    "retention_recurrence",
    "embedding_bag",
    "index_add",
    "gemm_nt",
    "depthwise_conv2d",
    "q6k_gemv",
    "mxfp4_gemm",
    "awq_int4_gemm",
    "cross_entropy",
    "log_softmax_kl",
    "layer_norm_welford",
    "qk_norm_rope",
)

PROVIDER = ReferenceProvider(
    name="inductor",
    description="PyTorch TorchInductor and native AOTInductor reference provider.",
    implementation_descriptions={
        "inductor": "PyTorch TorchInductor compiled reference.",
        "inductor:cpu": "PyTorch AOTInductor CPU kernel; native package execution with prebound output.",
    },
    claims=(
        ProviderClaim(
            tag="inductor:oracle",
            implementation="inductor",
            device_kinds=("cpu", "cuda"),
            prepare=partial(prepare_oracle_pytorch, "inductor"),
        ),
        *(group7_claim(name, "inductor", ("cpu", "cuda")) for name in _INDUCTOR_GROUP7),
        program_claim(
            "dropout",
            "inductor:cpu",
            ("cpu",),
            "Native AOTInductor fused xorshift dropout with the same RNG and FP16 rounding",
        ),
    ),
)
