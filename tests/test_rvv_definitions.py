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


def test_rvv_q4_projection_fp64_reference_accepts_2d_and_3d():
    import numpy as np

    rng = np.random.default_rng(7)
    weights = rng.integers(0, 256, size=(5, 3, 144), dtype=np.uint8)
    act_2d = rng.standard_normal((2, 3 * 256)).astype(np.float32)
    act_3d = act_2d.reshape(2, 3, 256)
    ref_2d = rvv.q4_projection_fp64_reference(None, (weights, act_2d))
    ref_3d = rvv.q4_projection_fp64_reference(None, (weights, act_3d))
    assert ref_2d.dtype == np.float64
    assert ref_2d.shape == (2, 5)
    np.testing.assert_array_equal(ref_2d, ref_3d)


def test_program_reference_works_without_torch_float8_dtypes(monkeypatch):
    torch = pytest.importorskip("torch")
    from intent_bench.environments import load_environment
    from intent_bench.workloads import programs

    for attr in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu"):
        monkeypatch.delattr(torch, attr, raising=False)
    env = load_environment(None, device="cpu", threads=1)
    for prog_name in ("layer_norm", "gemm", "softmax"):
        w = programs.build(prog_name)
        case = w.cases[0]
        inp = w.inputs(case, 0)
        call = programs.prepare_program_reference(prog_name, inp, env, "oracle")
        call.launch()
        assert call.result() is not None
