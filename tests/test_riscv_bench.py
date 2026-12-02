from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest


def test_aten_cpu_cxx20_march_probe_flock_and_mtime_reuse(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from intent_bench.implementations import aten_cpu

    aten_cpu.library.cache_clear()
    aten_cpu._supports_march_native.cache_clear()

    calls: list[list[str]] = []
    timeouts: list[int | float | None] = []
    lock_events: list[int] = []

    orig_flock = aten_cpu.fcntl.flock

    def tracked_flock(fd, op):
        lock_events.append(op)
        return orig_flock(fd, op)

    def fake_run(cmd, *, input=None, text=False, capture_output=False, timeout=None, **kwargs):
        calls.append(list(cmd))
        timeouts.append(timeout)
        if "-E" in cmd and "-march=native" in cmd:
            # Simulate RISC-V GCC rejecting -march=native.
            return SimpleNamespace(returncode=1, stdout="", stderr="unrecognized -march=native")
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_bytes(b"fake-elf")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    class DummyLib:
        def __getattr__(self, name):
            return SimpleNamespace(argtypes=None, restype=None)

    monkeypatch.setattr(aten_cpu.fcntl, "flock", tracked_flock)
    monkeypatch.setattr(aten_cpu.subprocess, "run", fake_run)
    monkeypatch.setattr(aten_cpu.C, "CDLL", lambda path: DummyLib())

    _, build1 = aten_cpu.library(tmp_path, "riscv64-linux-gnu-g++", vllm=True)
    assert build1 == tmp_path / "build/native/aten-cpu-vllm"
    assert (build1 / "aten.so").is_file()
    assert (build1 / "command.json").is_file()
    assert (tmp_path / "build/native/aten-cpu-vllm.lock").is_file()
    assert aten_cpu.fcntl.LOCK_EX in lock_events
    compile_cmds = [c for c in calls if "-shared" in c]
    assert len(compile_cmds) == 1
    assert "-std=c++20" in compile_cmds[0]
    assert "-march=native" not in compile_cmds[0]
    assert timeouts[-1] == 600

    # Clearing in-process @cache must reuse on-disk aten.so via command.json + st_mtime_ns without recompiling.
    aten_cpu.library.cache_clear()
    calls.clear()
    lock_events.clear()
    _, build2 = aten_cpu.library(tmp_path, "riscv64-linux-gnu-g++", vllm=True)
    assert build2 == build1
    assert [c for c in calls if "-shared" in c] == []
    assert lock_events == []

    # Changing command.json triggers a clean locked rebuild.
    (build1 / "command.json").write_text(json.dumps({"head": ["stale"], "tail": [], "dnnl_prefix": None}))
    aten_cpu.library.cache_clear()
    calls.clear()
    aten_cpu.library(tmp_path, "riscv64-linux-gnu-g++", vllm=True)
    assert len([c for c in calls if "-shared" in c]) == 1

    aten_cpu.library.cache_clear()
    aten_cpu._supports_march_native.cache_clear()


def test_ggml_and_weft_source_sub_tick_repeat_calibration():
    from compilerinfra_bench import sample_timer
    from intent_bench.implementations.native_libraries import _GgmlOperator

    # Simulate V100 800 ns rdtime clock returning 0.0 ms for repeat < 8 and 0.008 ms for repeat >= 8.
    seen_repeats: list[int] = []

    class FakeLib:
        def bench_measure(self, ctx, repeat):
            seen_repeats.append(int(repeat))
            return 0.0 if repeat < 8 else 0.008

        def bench_error(self):
            return b"unexpected ggml error"

    op = object.__new__(_GgmlOperator)
    op.lib = FakeLib()
    op.context = 1
    op._closed = False
    op._repeat = None

    samples = op.measure(samples=3, warmup=1, cache="warm")
    assert len(samples) == 3
    assert all(s == pytest.approx(0.008) for s in samples)
    assert op._repeat == 8

    # Negative return from bench_measure still surfaces native error immediately.
    class ErrorLib:
        def bench_measure(self, ctx, repeat):
            return -1.0

        def bench_error(self):
            return b"ggml graph failed"

    op.lib = ErrorLib()
    op._repeat = None
    with pytest.raises(RuntimeError, match="ggml graph failed"):
        op.measure(samples=1, warmup=0, cache="warm")

    # Verify repeat-capable timer wrapper (used by triton_weft_source and aten_cpu).
    timer_repeats: list[int] = []
    wrapped = SimpleNamespace(
        run=lambda repeat=1: (timer_repeats.append(repeat) or (0.0 if repeat < 4 else 0.02)),
        supports_repeat=True,
    )
    tmeta: dict[str, object] = {}
    tsamples = sample_timer(wrapped, SimpleNamespace(samples=2, warmup=1, cache="warm"), None, metadata=tmeta)
    assert tsamples == [0.02, 0.02]
    assert tmeta["timer_repeat"] == 4
    assert 4 in timer_repeats


def test_riscv_workloads_and_ime_exclusions(monkeypatch):
    from intent_bench.exits import override_product_exits
    from intent_bench.model import Environment, EnvironmentUnavailable
    from intent_bench.registry import build_registry
    from intent_bench.suites import _build_suites
    from intent_bench.workloads import weft as weft_mod

    with override_product_exits({"weft": {"device_kind": "cpu"}}):
        reg = build_registry()
        assert "rvv" in _build_suites()
        assert _build_suites()["rvv"] == {"weft"}
        assert "ggml" in reg["relu"].implementations
        assert "intent-v2:weft" in reg["relu"].implementations

        for rvv_name in ("gemm", "q4_projection", "rms_norm", "q4_dot", "q8_quantize"):
            decl = reg[f"rvv/{rvv_name}"]
            assert "ggml" in decl.implementations
            assert "intent-v2:weft" in decl.implementations
            assert decl.default_baseline == "ggml"

        for weft_name in (
            "i8_gemv_bias",
            "i8_gemm_bias",
            "causal_attention_f32",
            "causal_linear_attention_f32",
            "q4_k_projection",
            "q4_k_projection_ime",
        ):
            decl = reg[f"corpus/weft/{weft_name}"]
            assert "weft" in decl.implementations
            assert "intent-v2:weft" in decl.implementations

    # Verify multi-thread exclusion and non-IME vs IME target checks.
    with pytest.raises(EnvironmentUnavailable, match="single CPU worker"):
        weft_mod.check_execution(Environment(device="cpu", threads=4), False)

    fake_driver_mod = SimpleNamespace(
        WeftDriver=type(
            "FakeWeftDriver",
            (),
            {"get_current_target": lambda self: SimpleNamespace(arch="riscv64", matrix_extension="none")},
        )
    )
    fake_triton = SimpleNamespace(backends=SimpleNamespace(weft=SimpleNamespace(driver=fake_driver_mod)))
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setitem(sys.modules, "triton.backends", fake_triton.backends)
    monkeypatch.setitem(sys.modules, "triton.backends.weft", fake_triton.backends.weft)
    monkeypatch.setitem(sys.modules, "triton.backends.weft.driver", fake_driver_mod)

    with pytest.raises(EnvironmentUnavailable, match="matrix extension"):
        weft_mod.check_execution(Environment(device="cpu", threads=1), True)
    weft_mod.check_execution(Environment(device="cpu", threads=1), False)

    fake_driver_mod.WeftDriver = type(
        "FakeWeftDriverIME",
        (),
        {"get_current_target": lambda self: SimpleNamespace(arch="riscv64", matrix_extension="spacemit-ime1")},
    )
    weft_mod.check_execution(Environment(device="cpu", threads=1), True)


def test_causal_attention_f32_definition_canonical():
    intent = pytest.importorskip("intentdsl")
    from compilerinfra import Compiler
    from intent_bench.workloads.attention import _resolve_causal_attention_f32

    defn = _resolve_causal_attention_f32("causal_attention_f32", None)
    ir_sym = intent.canonical_ir(defn)
    ir_dim = intent.canonical_ir(defn, dimensions=dict(B=2, Q=16, K=16, D=8, DV=8))
    assert b"kir.structured" in ir_sym
    assert b"kir.structured" in ir_dim

    try:
        library = intent.library_path()
    except FileNotFoundError:
        pytest.skip("native verification requires an Intent build")

    with Compiler(str(library)) as compiler:
        compiler.compile(ir_sym, exit="weft", through="kir@canonical")
        compiler.compile(ir_dim, exit="weft", through="kir@canonical")


def test_torch_free_worker_inputs_and_deferred_oracle_validation(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("ml_dtypes")

    # 1. Verify domain workload inputs construct cleanly when `torch` is completely blocked.
    probe = """
import builtins, importlib.abc, sys
import numpy as np

class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'")
        return None

sys.meta_path.insert(0, BlockTorch())

from intent_bench.workloads import attention, indexing, linalg, quantization, recurrences, reductions
from intent_bench.workloads._domain_common import transfer_tensors

for mod, names in (
    (attention, ("alibi_attention", "causal_attention_f32", "causal_linear_attention_f32")),
    (indexing, ("topk_rows", "radix_pass", "embedding_bag")),
    (linalg, ("gemm_nt", "moe_expert_projection", "i8_gemv_bias")),
    (quantization, ("q6k_gemv", "mxfp4_gemm", "q4_k_projection", "q4_k_projection_ime")),
    (recurrences, ("selective_state_scan",)),
    (reductions, ("layer_norm_welford", "qk_norm_rope", "layer_norm_backward")),
):
    for name in names:
        wl = mod.build(name)
        data = wl.inputs(wl.cases[0], 0)
        moved = transfer_tensors(data, "cpu")
        assert any(isinstance(x, np.ndarray) for x in moved), name

# Pure-NumPy Weft corpus oracles must also run without torch.
for mod, name in ((linalg, "i8_gemv_bias"), (attention, "causal_attention_f32"), (quantization, "q4_k_projection")):
    wl = mod.build(name)
    data = wl.inputs(wl.cases[0], 0)
    out = wl.oracle(wl.cases[0], data)
    assert out is not None

assert "torch" not in sys.modules
"""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run([sys.executable, "-c", probe], check=True, env=env)

    # 2. Verify `--defer-oracle` on a torch-blocked worker + `validate_run_directory` on local torch env.
    custom_wl = tmp_path / "torch_oracle_wl.py"
    custom_wl.write_text(
        "import numpy as np\n"
        "from intent_bench import Case, Implementation, PreparedCall, Workload\n"
        "from intent_bench.workloads._domain_common import bf16_tensor, to_torch_data\n"
        "def _inputs(case, seed):\n"
        "    rng = np.random.default_rng(seed)\n"
        "    return (bf16_tensor(rng, (4, 16), 0.5),)\n"
        "def _oracle(case, data):\n"
        "    import torch\n"
        "    (x,) = to_torch_data(data)\n"
        "    return (x.float() * 2.0).to(torch.bfloat16)\n"
        "_oracle._torch_oracle = True\n"
        "def _prep(case, data, env):\n"
        "    import ml_dtypes\n"
        "    (x,) = data\n"
        "    arr = x if isinstance(x, np.ndarray) else x.detach().view(np.uint16).numpy().view(ml_dtypes.bfloat16)\n"
        "    out = (arr.astype(np.float32) * 2.0).astype(ml_dtypes.bfloat16)\n"
        "    return PreparedCall(lambda: None, lambda: out, scopes=('operator', 'host_call'))\n"
        "bench = Workload('bf16_scale', [Case('small')], _inputs, {'cand': Implementation('cand', _prep)}, oracle=_oracle)\n",
        encoding="utf-8",
    )
    defer_dir = tmp_path / "deferred_run"
    defer_script = (
        "import importlib.abc, sys\n"
        "class BlockTorch(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'torch' or fullname.startswith('torch.'):\n"
        "            raise ModuleNotFoundError(\"No module named 'torch'\")\n"
        "        return None\n"
        "sys.meta_path.insert(0, BlockTorch())\n"
        "from pathlib import Path\n"
        "from intent_bench.model import Environment, Measurement\n"
        "from intent_bench.request import RunRequest\n"
        "from intent_bench.service import execute_local\n"
        f"req = RunRequest({str(custom_wl) + ':bench'!r}, ('cand',), "
        f"environment=Environment(device='cpu', output_root=Path({str(tmp_path)!r})), "
        f"measurement=Measurement(scope='host_call', samples=2, warmup=0), "
        f"output=Path({str(defer_dir)!r}), defer_oracle=True)\n"
        "outcome = execute_local(req)\n"
        "assert outcome.exit_code == 0\n"
        "assert 'torch' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", defer_script], check=True, env=env)

    from intent_bench.model import Environment
    from intent_bench.oracle import validate_run_directory
    from intent_bench.results import read

    before_rows = read(defer_dir)
    assert before_rows[0]["status"] == "unchecked"
    assert "oracle_capture" in before_rows[0]["metadata"]

    oracle_env = Environment(name="local-oracle", device="cpu", output_root=tmp_path / "oracle_state")
    validated = validate_run_directory(defer_dir, oracle_env)
    assert validated.exit_code == 0
    after_rows = read(defer_dir)
    assert after_rows[0]["status"] == "passed"
    assert after_rows[0]["correctness"] == "passed"
    assert after_rows[0]["metadata"]["numerical_verdict"]["passed"] is True


def test_worker_affinity_falls_back_to_weft_core_bind_cpus(monkeypatch):
    import types
    from intent_bench import worker

    bound_calls: list[list[int]] = []
    affinity_state = {0}

    fake_cpu = types.ModuleType("weft_core.cpu")

    def fake_bind_cpus(cpus):
        bound_calls.append(list(cpus))
        affinity_state.update(cpus)

    fake_cpu.bind_cpus = fake_bind_cpus
    fake_pkg = types.ModuleType("weft_core")
    fake_pkg.cpu = fake_cpu
    monkeypatch.setitem(sys.modules, "weft_core", fake_pkg)
    monkeypatch.setitem(sys.modules, "weft_core.cpu", fake_cpu)
    monkeypatch.setattr(worker.os, "sched_getaffinity", lambda pid: set(affinity_state))
    monkeypatch.setattr(worker.os, "sched_setaffinity", lambda pid, cpus: affinity_state.clear() or affinity_state.update(cpus))

    worker.bootstrap_worker_process({"environment": {"device": "cpu", "threads": 2, "cpus": [2, 3]}})
    assert bound_calls == [[2, 3]]
    assert affinity_state == {2, 3}


def test_rvv_and_program_q4_projection_dual_oracle_fp64(monkeypatch):
    from intent_bench.engine import execute_dual_oracle
    from intent_bench.implementations import native_libraries
    from intent_bench.model import Environment, PreparedCall
    from intent_bench.workloads import programs, rvv
    from intent_bench.workloads.weft import q4_projection_reference

    wl = rvv.build("q4_projection")
    assert wl.fp64_oracle is not None

    prog_wl = programs.build("q4_projection")
    assert prog_wl.fp64_oracle is not None

    rng = np.random.default_rng(7)
    n, g, m = 8, 2, 3
    weights = rng.integers(0, 256, size=(n, g, 144), dtype=np.uint8)
    weights[..., :2] = np.array([0.01], dtype="<f2").view(np.uint8)
    weights[..., 2:4] = np.array([0.005], dtype="<f2").view(np.uint8)
    activation = rng.uniform(-1.0, 1.0, size=(m, g * 256)).astype(np.float32)

    seen_dtypes: list[np.dtype] = []

    def fake_ggml(operation, case, data, env, *, reference=False):
        seen_dtypes.append(np.asarray(data[1]).dtype)
        assert np.asarray(data[1]).dtype == np.float32
        out = np.stack(
            [q4_projection_reference(data[0], row.reshape(g, 256), fp64=False) for row in data[1]],
            axis=0,
        )
        return PreparedCall(lambda: None, lambda: out, device="cpu")

    monkeypatch.setattr(native_libraries, "ggml", fake_ggml)
    expected, fp64_expected, _ = execute_dual_oracle(
        wl, wl.cases[0], (weights, activation), Environment(device="cpu")
    )
    assert seen_dtypes == [np.dtype(np.float32)]
    assert expected.shape == (m, n)
    assert expected.dtype == np.float32
    assert fp64_expected.shape == (m, n)
    assert fp64_expected.dtype == np.float64
    np.testing.assert_allclose(expected, fp64_expected, rtol=1e-4, atol=1e-4)
