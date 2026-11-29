import numpy as np

from ..model import Case, Implementation, Workload
from ..providers import provider_implementations

NAMES = ("gemm", "q4_projection", "rms_norm", "q4_dot", "q8_quantize")


def q8_reference(case, inputs):
    from ..references.quantization import q8_records

    return q8_records(inputs[1]).ravel()


def register(suite):
    for name in NAMES:
        wname = "rvv/" + name
        suite.register(
            name=wname,
            family="rvv",
            factory="intent_bench.workloads.rvv:build",
            argument=name,
            tags=(wname,),
            implementations=["intent:weft"],
            oracle=(
                "intent_bench.workloads.rvv:q8_reference"
                if name == "q8_quantize"
                else f"intent_bench.workloads.rvv:build({name}).oracle"
            ),
        )


def build(name):
    if name not in NAMES:
        raise KeyError(name)
    wname = "rvv/" + name
    cases = [Case("decode", {"m": 1, "n": 128, "k": 1024}), Case("prefill", {"m": 128, "n": 128, "k": 1024})]
    if name == "rms_norm":
        cases = [Case("rows", {"m": 32, "n": 1024, "k": 1024})]
    if name in {"q4_dot", "q8_quantize"}:
        cases = [Case("vector", {"m": 1, "n": 1, "k": 4096})]

    def inputs(case, seed):
        rng = np.random.default_rng(seed)
        p = case.parameters
        return (
            rng.normal(size=(p["n"], p["k"])).astype("float32"),
            rng.normal(size=(p["m"], p["k"])).astype("float32"),
        )

    def prepare_oracle(case, data, env):
        from ..implementations.native_libraries import ggml

        operation = name + "_packed" if name in {"q4_dot", "q4_projection"} else name
        return ggml(operation, case, data, env, reference=True)

    if name == "q8_quantize":
        oracle = q8_reference
    elif name == "rms_norm":
        oracle = lambda case, x: x[1] / np.sqrt((x[1] ** 2).mean(-1, keepdims=True) + 1e-5)
    elif name == "gemm":
        oracle = lambda case, x: x[1] @ x[0].T
    else:
        oracle = Implementation("dequantized_scalar_oracle", prepare_oracle)

    def generated(case, data, env):
        from ..implementations.weft_intent import prepare

        if name == "gemm":
            weights, activations = data
            return prepare("intent.examples.kernels.contraction.gemm:linear_f32", (activations, weights), env)
        if name == "rms_norm":
            return prepare(
                "intent.examples.kernels.normalization.rms_norm:rms_norm_f32",
                (data[1], 1 / data[1].shape[-1], 1e-5),
                env,
            )
        prefix = "intent.examples.kernels.quantization.quantized_projection:"
        if name == "q8_quantize":
            call = prepare(prefix + name, (data[1].reshape(-1, 256),), env)
            result = call.result
            call.result = lambda: result().reshape(-1)
            return call
        weights, activation = data
        if name == "q4_projection":
            args = (weights, activation.reshape(activation.shape[0], -1, 256))
        else:
            args = (weights[0], activation.reshape(-1, 292))
        return prepare(prefix + name, args, env)

    def encode(case, data, env):
        from ..implementations.native_libraries import pack_q4

        return pack_q4(data, env, packed_activation=name == "q4_dot")

    impls = provider_implementations(wname)
    impls["intent:weft"] = Implementation("intent:weft", generated)
    return Workload(
        wname,
        cases,
        inputs,
        impls,
        oracle=oracle,
        family="rvv/" + name,
        prepare_inputs=encode if name in {"q4_dot", "q4_projection"} else None,
    )
