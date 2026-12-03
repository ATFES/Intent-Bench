"""Weighted row normalization with an explicit inverse width and epsilon."""

import numpy as np

from ..model import Case, Workload
from ..providers import provider_implementations
from ._variant_inputs import cast_primary, row_shape


def inputs(case, seed):
    p = case.parameters
    rng = np.random.default_rng(seed)
    arguments = (
        rng.standard_normal(row_shape(p), dtype=np.float32),
        rng.standard_normal(p["columns"], dtype=np.float32),
        1.0 / p["columns"],
        1e-6,
    )
    return cast_primary(arguments, "float32", p.get("dtype", "float32"))


def reference(case, data):
    x, w, inv, eps = data
    acc = x if x.dtype == np.float64 else x.astype(np.float32)
    rms = np.reciprocal(np.sqrt((acc * acc).sum(-1, keepdims=True) * inv + eps))
    return (acc * rms * w).astype(x.dtype)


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
            *MLU_ROWS,
            *v2_implementation_names(),
        ],
        oracle="intent_bench.workloads.weighted_rms:reference",
    )


def build(name):
    impls = provider_implementations(name)
    from ..implementations.intent_v2 import registrations as v2_registrations
    from ..implementations.mlu_rows import register as mlu_rows

    def _rms_def(_inp, env=None):
        from ..intent_examples import load_intent_examples

        return load_intent_examples(env).rms_norm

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
