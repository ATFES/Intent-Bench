from __future__ import annotations
from intent_bench.implementations.prepared import checked_call
import torch
from intent_bench.references.torch_ops import max_pool2d_with_indices
from intent_bench.corpus._common.measurement import functional_launch

def prepare(context):
    x = torch.randn((8, 32, 128, 128), device='cuda', dtype=torch.float16)
    source = functional_launch(lambda : max_pool2d_with_indices(*(x,)))
    return checked_call(source, (None, None), cuda_graph=True, owners=locals())
