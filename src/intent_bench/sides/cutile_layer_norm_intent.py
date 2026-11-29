from __future__ import annotations
from intent_bench.implementations.prepared import checked_call
import torch
from intent.examples.kernels.normalization.layer_norm import layer_norm_bf16
from intent_bench.corpus._common.measurement import compile_single

def prepare(context):
    hidden = 4096
    x = torch.randn((8192, hidden), device='cuda', dtype=torch.bfloat16)
    weight = torch.randn((hidden,), device='cuda', dtype=torch.bfloat16)
    bias = torch.randn((hidden,), device='cuda', dtype=torch.bfloat16)
    (_, generated) = compile_single(context, layer_norm_bf16, (x, weight, bias, 1.0 / hidden, 1e-05))
    return checked_call(generated, None, cuda_graph=True, note='同算法；source 额外写 Mean/Rstd', owners=locals())
