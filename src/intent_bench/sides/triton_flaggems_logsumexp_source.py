from __future__ import annotations
from intent_bench.implementations.prepared import checked_call
import torch
from intent_bench.references.torch_ops import logsumexp
from intent_bench.corpus._common.measurement import functional_launch

def prepare(context):
    x = torch.randn((8192, 8192), device='cuda', dtype=torch.float32)
    source = functional_launch(lambda : logsumexp(*(x,)))
    return checked_call(source, None, cuda_graph=True, owners=locals())
