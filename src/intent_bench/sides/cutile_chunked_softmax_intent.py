from __future__ import annotations
from intent_bench.implementations.prepared import checked_call
import torch
from intent.examples.kernels.normalization.softmax import chunked_softmax_bf16
from intent_bench.corpus._common.measurement import compile_single

def prepare(context):
    x = torch.randn((8192, 32768), device='cuda', dtype=torch.bfloat16)
    (_, generated) = compile_single(context, chunked_softmax_bf16, (x,))
    return checked_call(generated, None, cuda_graph=True, owners=locals())
