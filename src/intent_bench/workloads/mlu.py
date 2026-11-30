import numpy as np

from ..model import Case, Implementation, Workload
from ..providers import provider_implementations

NAMES = ("relu", "gelu", "softmax", "matmul", "layer_norm")


def register(suite):
    for name in NAMES:
        wname = "mlu/" + name
        suite.register(
            name=wname,
            family="mlu",
            factory="intent_bench.workloads.mlu:build",
            argument=name,
            tags=(wname,),
            implementations=["intent:bangc"],
            oracle=f"intent_bench.workloads.mlu:build({name}).oracle",
        )


def build(name):
    if name not in NAMES:
        raise KeyError(name)
    wname = "mlu/" + name

    def inputs(case, seed):
        rng = np.random.default_rng(seed)
        p = case.parameters
        a = rng.normal(size=(p["rows"], p["columns"])).astype("float16")
        return (
            (a, rng.normal(size=(p["columns"], p.get("output_columns", p["columns"]))).astype("float16"))
            if name == "matmul"
            else (a,)
        )

    def oracle(case, arrays):
        is_f64 = arrays[0].dtype == np.float64
        a = arrays[0] if is_f64 else arrays[0].astype("float32")
        out_dt = "float64" if is_f64 else "float16"
        if name == "relu":
            return np.maximum(a, 0).astype(out_dt)
        if name == "gelu":
            import torch
            from ..references.pytorch_cpu import gelu

            return gelu(torch.from_numpy(arrays[0])).numpy()
        if name == "softmax":
            exp = np.exp(a - a.max(-1, keepdims=True))
            return (exp / exp.sum(-1, keepdims=True)).astype(out_dt)
        if name == "layer_norm":
            centered = a - a.mean(-1, keepdims=True)
            return (centered / np.sqrt((centered**2).mean(-1, keepdims=True) + 1e-5)).astype(out_dt)
        b = arrays[1] if is_f64 else arrays[1].astype("float32")
        return (a @ b).astype(out_dt)

    def generated(case, arrays, env):
        from ..loading import intent_environment

        intent_environment(env)
        import torch
        from ..source_support import PACKAGE_ROOT as PROJECT_ROOT
        from ..implementations.bangc import prepare_program
        from ..implementations.context import Context

        context = Context(env.compiler, PROJECT_ROOT, None, "bangc", environment=env)
        x = torch.from_numpy(arrays[0])
        if name in ("relu", "gelu"):
            from intent.examples.kernels.activation.pointwise import gelu_tanh, relu_forward

            program = context.compile(gelu_tanh if name == "gelu" else relu_forward)
            arguments = (x,)
        elif name == "softmax":
            from intent.examples.kernels.normalization.softmax import stable_softmax_f16

            program = context.compile(stable_softmax_f16)
            arguments = (x,)
        elif name == "matmul":
            from intent.examples.kernels.contraction.gemm import Activation, gemm

            program = context.compile(gemm, constexprs={"ACTIVATION": Activation.NONE})
            arguments = (x, torch.from_numpy(arrays[1]))
        else:
            from intent.examples.kernels.normalization.layer_norm import layer_norm_f16

            program = context.compile(layer_norm_f16)
            arguments = (
                x,
                torch.ones(x.shape[-1], dtype=torch.float16),
                torch.zeros(x.shape[-1], dtype=torch.float16),
                1 / x.shape[-1],
                1e-5,
            )
        return prepare_program(context, program, arguments)

    cases = [Case("small", {"rows": 16, "columns": 128}), Case("large", {"rows": 256, "columns": 1024})]
    if name == "gelu":
        cases.append(Case("8192x4096-fp16-tanh", {"rows": 8192, "columns": 4096}))
    impls = provider_implementations(wname)
    impls["intent:bangc"] = Implementation("intent:bangc", generated)
    return Workload(wname, cases, inputs, impls, oracle=oracle, family="mlu/" + name)
