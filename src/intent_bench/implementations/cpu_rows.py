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
        )
    }


def prepare(name, impl, case, args, env):
    if env.device != "cpu":
        raise ValueError("row CPU implementation requires a CPU environment")
    if impl == "ggml":
        from .native_libraries import ggml

        return ggml(name, case, args, env)
    is_soft = name == "softmax"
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
