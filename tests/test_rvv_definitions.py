"""Exercise RVV author capture in core CI and native verification with an installed Intent."""

import os
from pathlib import Path

import pytest

from intent_bench.workloads import rvv


@pytest.fixture
def intent(monkeypatch):
    if root := os.environ.get("INTENT_ROOT"):
        monkeypatch.syspath_prepend(str(Path(root) / "frontend" / "python"))
        import intentdsl

        return intentdsl
    return pytest.importorskip("intentdsl")


@pytest.fixture(params=rvv.NAMES)
def roots(request, intent):
    name = request.param
    definition = rvv._resolve_rvv_v2_definition(rvv.V2_SYMBOLS[name], None)
    dimensions = {
        "gemm": dict(M=2, K=16, N=3),
        "rms_norm": dict(M=2, N=16),
        "q4_projection": dict(M=2, N=3, G=4),
        "q4_dot": dict(N=3, G=4),
        "q8_quantize": dict(G=4),
    }
    return intent.canonical_ir(definition), intent.canonical_ir(
        definition, dimensions=dimensions[name]
    )


def test_rvv_author_capture(roots):
    for ir in roots:
        assert b"kir.structured" in ir


def test_rvv_canonical(intent, roots):
    from compilerinfra import Compiler

    try:
        library = intent.library_path()
    except FileNotFoundError:
        if os.environ.get("INTENTDSL_LIBRARY"):
            raise
        pytest.skip("native verification requires an Intent build")

    with Compiler(str(library)) as compiler:
        for ir in roots:
            compiler.compile(ir, exit="weft", through="kir@canonical")
