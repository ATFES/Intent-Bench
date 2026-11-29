"""vLLM / SGLang native CPU reference provider."""

from __future__ import annotations

from compilerinfra_bench import ReferenceProvider

from ._common import program_claim

PROVIDER = ReferenceProvider(
    name="vllm_cpu",
    description="Native vLLM / SGLang CPU C++ reference kernels.",
    implementation_descriptions={
        "vllm:cpu": "Native vLLM CPU implementation; required initialization and all stages are timed.",
    },
    claims=(
        program_claim(
            "moe_alignment",
            "vllm:cpu",
            ("cpu",),
            "vLLM/SGLang native CPU MoE alignment, including workspace clearing and padding",
        ),
    ),
)
