from functools import partial
import numpy as np
from ..model import Implementation, PreparedCall


def register(name):
    return {
        impl: Implementation(impl, partial(prepare, name, impl))
        for impl in (
            "ggml",
            "intent:weft",
            "intent:mojo",
            "intent-v2:weft",
            "intent-v2:mojo",
        )
    }


def prepare(name, impl, case, args, env):
    if env.device != "cpu":
        raise ValueError("row CPU implementation requires a CPU environment")
    if impl == "ggml":
        from .native_libraries import ggml

        return ggml(name, case, args, env)
    is_soft = name == "softmax"
    if impl.startswith("intent-v2:"):
        from intentdsl.examples import rms_norm, softmax, softmax_f32
        from .v2_program import bind_definition

        backend = impl.split(":")[1]
        target = env.options.get("compilerinfra", {})
        definition = (softmax_f32 if args[0].dtype == np.float32 else softmax) if is_soft else rms_norm
        return bind_definition(
            definition,
            backend,
            args,
            env,
            "cpu",
            extra_metadata={"candidate": target.get("candidate"), "operator_entry": "prepared_native_sequence"},
        )
    symbol = (
        (
            "normalization.softmax:"
            + (
                "stable_softmax"
                if args[0].dtype == np.float32
                else "stable_softmax_f16"
            )
        )
        if is_soft
        else "normalization.rms_norm:weighted_rms_norm"
    )
    ref = "intent.examples.kernels." + symbol
    if impl == "intent:weft":
        from .weft_intent import prepare as weft

        return weft(ref, args, env)
    import torch
    from ..loading import load
    from .intent import make_kernel
    from .prepared import intent_call

    return intent_call(
        make_kernel(load(ref), env, "mojo"),
        tuple(torch.from_numpy(x) if isinstance(x, np.ndarray) else x for x in args),
        device="cpu",
    )
