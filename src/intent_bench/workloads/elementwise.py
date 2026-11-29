from __future__ import annotations

import numpy as np

from ..model import Case, Implementation, PreparedCall, Workload, ExpressionGap, EnvironmentUnavailable
from ..loading import intent_environment


def _numpy(name, x):
    if name == "softmax":
        value = x if x.dtype == np.float64 else x.astype(np.float32)
        exp = np.exp(value - value.max(axis=-1, keepdims=True))
        return (exp / exp.sum(axis=-1, keepdims=True)).astype(x.dtype)
    if name == "relu":
        return np.maximum(x, 0)
    raise ValueError(name)


def _prepare(name, implementation, case, inputs, env):
    x, = inputs
    if implementation == "numpy":
        state = {}
        def run():
            state["output"] = _numpy(name, x)
        return PreparedCall(run, lambda: state["output"],scopes=("prepared_call","host_call"))
    import torch
    target = implementation.partition(":")[2]
    gpu = implementation in {"triton", "cutile"} or implementation in {"intent:triton", "intent:cutile"}
    device = env.device
    if device == "auto":
        device = "cuda:0" if gpu or (implementation == "torch" and torch.cuda.is_available()) else "cpu"
    if gpu and not device.startswith("cuda"):
        raise EnvironmentUnavailable(f"{implementation} requires --device cuda:N")
    x = torch.from_numpy(x).to(device)
    if implementation == "torch":
        state = {}
        def run():
            state["output"] = torch.softmax(x, dim=-1) if name == "softmax" else torch.relu(x)
        return PreparedCall(run, lambda: state["output"], device=device,scopes=("prepared_call","host_call"))
    if implementation in {"triton", "cutile"}:
        from ..implementations.gpu import prepare
        return prepare(name, implementation, x)
    intent = intent_environment(env)
    if name == "softmax":
        from intent.examples.kernels.normalization.softmax import stable_softmax, stable_softmax_f16
        definition = stable_softmax if x.dtype == torch.float32 else stable_softmax_f16
    else:
        from intent.examples.kernels.activation.pointwise import relu_forward, relu_forward_f32
        definition = relu_forward_f32 if x.dtype == torch.float32 else relu_forward
    from ..implementations.intent import make_kernel
    from ..implementations.prepared import intent_call
    artifact = make_kernel(definition, env, target)
    return intent_call(artifact, (x,), device=device)


def register(suite):
    from ..exits import v2_implementation_names
    from ..implementations.mlu_rows import NAMES as MLU_ROWS
    from ..references.aten_rows import registrations as aten_rows

    v2_impls = v2_implementation_names()
    suite.register(
        name="softmax",
        family="reduction",
        factory="intent_bench.workloads.elementwise:build",
        argument="softmax",
        implementations=[
            "numpy",
            "torch",
            "triton",
            "cutile",
            "intent:triton",
            "intent:cutile",
            "intent:mojo",
            "intent:weft",
            "ggml",
            *aten_rows("softmax").keys(),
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
        implementations=["numpy", "torch", "triton", "cutile", "intent:triton", "intent:cutile", "intent:mojo"],
        oracle="intent_bench.workloads.elementwise:_numpy",
    )


def build(name="softmax"):
    cases = [Case(f"{m}x{n}-{dtype}", {"rows":m,"columns":n,"dtype":dtype})
             for m,n in ((1,128),(64,1024),(512,4096)) for dtype in ("float16", "float32")]
    def inputs(case, seed):
        p = case.parameters
        return (np.random.default_rng(seed).normal(size=(p["rows"],p["columns"])).astype(p["dtype"]),)
    impls = {}
    for impl in ("numpy", "torch", "triton", "cutile", "intent:triton", "intent:cutile", "intent:mojo"):
        impls[impl] = Implementation(impl, lambda case, args, env, impl=impl: _prepare(name, impl, case, args, env))
    if name == "softmax":
        from ..implementations.cpu_rows import register
        from ..references.aten_rows import registrations
        impls.update(registrations(name))
        impls.update(register(name))
        from ..implementations.mlu_rows import register as mlu_rows
        from ..implementations.intent_v2 import registrations as v2_registrations
        def _softmax_def(inp):
            from intentdsl.examples import softmax, softmax_f32
            return softmax_f32 if inp[0].dtype == np.float32 else softmax
        impls.update(mlu_rows(name))
        impls.update(v2_registrations(_softmax_def))
    return Workload(name, cases, inputs, impls, oracle=lambda case,args: _numpy(name,*args),
                    family="reduction" if name=="softmax" else "elementwise",
                    work=lambda case: {"bytes":2*case.parameters["rows"]*case.parameters["columns"]*np.dtype(case.parameters["dtype"]).itemsize})
