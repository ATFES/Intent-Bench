"""NVIDIA CUB CUDA device primitives reference provider."""

from __future__ import annotations

from compilerinfra_bench import ProviderClaim, ReferenceProvider

from ._common import program_claim, side_entry_claim

PROVIDER = ReferenceProvider(
    name="cub",
    description="NVIDIA CUB C++ device primitives.",
    implementation_descriptions={
        "cub": "NVIDIA CUB device primitives, compiled for the executing GPU.",
    },
    claims=(
        program_claim(
            "histogram",
            "cub",
            ("cuda",),
            "NVIDIA CUB DeviceHistogram, including initialization and merge",
        ),
        side_entry_claim(
            "corpus/triton/flaggems_histogram",
            "triton",
            "cub",
            ("cuda",),
            "intent_bench.sides.triton_flaggems_histogram_cub:prepare",
        ),
    ),
)
