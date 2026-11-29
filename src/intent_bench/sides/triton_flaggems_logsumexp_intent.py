from __future__ import annotations
from intent_bench.implementations.prepared import checked_call
import torch
from intent.examples.kernels.normalization.logsumexp import row_logsumexp
from intent_bench.corpus._common.measurement import compile_single

def prepare(context):
    x = torch.randn((8192, 8192), device='cuda', dtype=torch.float32)
    (_, generated) = compile_single(context, row_logsumexp, (x,))
    return checked_call(generated, None, cuda_graph=True, owners=locals())
