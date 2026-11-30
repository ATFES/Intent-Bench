from __future__ import annotations

import numpy as np

from ..loading import intent_environment
from ..model import Case, EnvironmentUnavailable, Implementation, Workload
from ..providers import provider_implementations


def _numpy(name, x):
    if name == "softmax":
        value = x if x.dtype == np.float64 else x.astype(np.float32)
        exp = np.exp(value - value.max(axis=-1, keepdims=True))
        return (exp / exp.sum(axis=-1, keepdims=True)).astype(x.dtype)
    if name == "relu":
        return np.maximum(x, 0)
    raise ValueError(name)


def _prepare_v1(name, implementation, case, inputs, env):
    import torch

    (x,) = inputs
    target = implementation.partition(":")[2]
    gpu = implementation in {"intent:triton", "intent:cutile"}
    device = env.device
    if device == "auto":
        device = "cuda:0" if gpu else "cpu"
    if gpu and not device.startswith("cuda"):
        raise EnvironmentUnavailable(f"{implementation} requires --device cuda:N")
    x_t = torch.from_numpy(x).to(device)
    intent_environment(env)
    if name == "softmax":
        from intent.examples.kernels.normalization.softmax import stable_softmax, stable_softmax_f16

        definition = stable_softmax if x_t.dtype == torch.float32 else stable_softmax_f16
    else:
        from intent.examples.kernels.activation.pointwise import relu_forward, relu_forward_f32

        definition = relu_forward_f32 if x_t.dtype == torch.float32 else relu_forward
    from ..implementations.intent import make_kernel
    from ..implementations.prepared import intent_call

    artifact = make_kernel(definition, env, target)
    return intent_call(artifact, (x_t,), device=device)


def register(suite):
    from ..exits import v2_implementation_names
    from ..implementations.mlu_rows import NAMES as MLU_ROWS

    v2_impls = v2_implementation_names()
    suite.register(
        name="softmax",
        family="reduction",
        factory="intent_bench.workloads.elementwise:build",
        argument="softmax",
        tags=("softmax",),
        implementations=[
            "intent:triton",
            "intent:cutile",
            "intent:mojo",
            "intent:weft",
            *MLU_ROWS,
            *v2_impls,
        ],
        oracle="intent_bench.workloads.elementwise:_numpy",
    )
    suite.register(
        name="relu",
        family="pointwise",
        factory="intent_bench.workloads.elementwise:build",
        argument="relu",
        tags=("relu",),
        implementations=["intent:triton", "intent:cutile", "intent:mojo"],
        oracle="intent_bench.workloads.elementwise:_numpy",
    )


def build(name="softmax"):
    cases = [
        Case(f"{m}x{n}-{dtype}", {"rows": m, "columns": n, "dtype": dtype})
        for m, n in ((1, 128), (64, 1024), (512, 4096))
        for dtype in ("float16", "float32")
    ]

    def inputs(case, seed):
        p = case.parameters
        return (np.random.default_rng(seed).normal(size=(p["rows"], p["columns"])).astype(p["dtype"]),)

    impls = provider_implementations(name)
    for impl in ("intent:triton", "intent:cutile", "intent:mojo"):
        impls[impl] = Implementation(impl, lambda case, args, env, impl=impl: _prepare_v1(name, impl, case, args, env))
    if name == "softmax":
        from ..implementations.cpu_rows import register as cpu_rows
        from ..implementations.intent_v2 import registrations as v2_registrations
        from ..implementations.mlu_rows import register as mlu_rows

        def _softmax_def(inp, env=None):
            from ..intent_examples import load_intent_examples

            ex = load_intent_examples(env)
            return ex.softmax_f32 if inp[0].dtype == np.float32 else ex.softmax

        impls.update(cpu_rows(name))
        impls.update(mlu_rows(name))
        impls.update(v2_registrations(_softmax_def, workload_tag=name))
    return Workload(
        name,
        cases,
        inputs,
        impls,
        oracle=lambda case, args: _numpy(name, *args),
        family="reduction" if name == "softmax" else "elementwise",
        work=lambda case: {
            "bytes": 2
            * case.parameters["rows"]
            * case.parameters["columns"]
            * np.dtype(case.parameters["dtype"]).itemsize
        },
    )
