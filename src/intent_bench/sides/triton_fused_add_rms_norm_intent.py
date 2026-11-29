from __future__ import annotations
from intent_bench.implementations.prepared import checked_call
from intent.examples.kernels.normalization.fused_add_rms_norm import fused_add_rms_norm
from intent_bench.corpus._common.measurement import compile_single

def prepare(context):
    arguments = context.inputs
    (_, generated) = compile_single(context, fused_add_rms_norm, arguments)
    return checked_call(generated, None, cuda_graph=True, owners=locals())
