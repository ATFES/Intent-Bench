from __future__ import annotations
from intent_bench.implementations.prepared import checked_call
import torch
from intent.examples.kernels.layout.transpose import matrix_transpose
from intent_bench.corpus._common.measurement import compile_single

def prepare(context):
    x = torch.randn((4093, 8191), device='cuda', dtype=torch.float16)
    (_, generated) = compile_single(context, matrix_transpose, (x,))
    return checked_call(generated, None, cuda_graph=True, owners=locals())
