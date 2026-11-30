"""Weighted row normalization with an explicit inverse width and epsilon."""

import numpy as np

from ..implementations.intent import make_kernel
from ..implementations.prepared import intent_call
from ..model import Case, Implementation, Workload
from ..providers import provider_implementations


def inputs(case, seed):
    p = case.parameters
    rng = np.random.default_rng(seed)
    return (
        rng.standard_normal((p["rows"], p["columns"]), dtype=np.float32),
        rng.standard_normal(p["columns"], dtype=np.float32),
        1.0 / p["columns"],
        1e-6,
    )


def tensors(data, device):
    import torch

    return tuple(
        torch.from_numpy(x).to(device) if isinstance(x, np.ndarray) else x for x in data
    )


def reference(case, data):
    x, w, inv, eps = data
    return (x * np.reciprocal(np.sqrt((x * x).sum(-1, keepdims=True) * inv + eps))) * w


def register(suite):
    from ..exits import v2_implementation_names
    from ..implementations.mlu_rows import NAMES as MLU_ROWS

    suite.register(
        name="weighted_rms_norm",
        family="normalization",
        factory="intent_bench.workloads.weighted_rms:build",
        argument="weighted_rms_norm",
        tags=("weighted_rms_norm",),
        implementations=[
            "intent:triton",
            "intent:cutile",
            "intent:weft",
            "intent:mojo",
            *MLU_ROWS,
            *v2_implementation_names(),
        ],
        oracle="intent_bench.workloads.weighted_rms:reference",
    )


def build(name):
    def prepare_v1(impl, case, data, env):
        args = tensors(data, env.device)
        from intent.examples.kernels.normalization.rms_norm import weighted_rms_norm

        return intent_call(
            make_kernel(weighted_rms_norm, env, impl.partition(":")[2]), args, device=env.device
        )

    impls = provider_implementations(name)
    for k in ("intent:triton", "intent:cutile"):
        impls[k] = Implementation(k, lambda c, d, e, k=k: prepare_v1(k, c, d, e))
    from ..implementations.cpu_rows import register as cpu_rows
    from ..implementations.intent_v2 import registrations as v2_registrations
    from ..implementations.mlu_rows import register as mlu_rows

    def _rms_def(_inp, env=None):
        from ..intent_examples import load_intent_examples

        return load_intent_examples(env).rms_norm

    impls.update(cpu_rows(name))
    impls.update(mlu_rows(name))
    impls.update(v2_registrations(_rms_def))
    return Workload(
        name,
        [
            Case("8192x4096-f32", dict(rows=8192, columns=4096)),
            Case("32x1024-f32", dict(rows=32, columns=1024)),
        ],
        inputs,
        impls,
        oracle=reference,
        family="normalization",
    )
